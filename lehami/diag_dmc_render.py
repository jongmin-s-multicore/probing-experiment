"""Scratch diagnostic: is the DMC start observation non-reproducible because of the physics state or the renderer?

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 python -m lehami.diag_dmc_render --experiment experiments/033_s1_cartpole_upgrade1 \
        --out /workspace/diag033_render [--init-seed 1000] [--builds 4] [--renders 5]

No model, no planning. Uses ``dmc_runner.make_env`` (the runner's env). Writes ``diag.json`` (+ a few PNGs of differing frames) under --out.
Checks, each as hashes and pixel statistics:
  physics_across_builds   fresh env, reset(seed): sha of qpos, qvel, qacc_warmstart, data.time, xpos, cam_xpos, cam_xmat, and of the
                          task.random state right after the reset. Equal across builds => (a) the start physics state is reproducible.
  physics_re_reset        reset(seed) again on one env instance: same hashes?
  render_same_state       ``--renders`` renders of the unchanged state of one env: identical pixels? (renderer on its own)
  render_across_builds    frame of each build (state reset by the seed).
  render_fixed_state      build k: env.set_state(qpos, qvel of build 0) then render: if these frames are identical across builds while
                          render_across_builds is not, the physics state differs; if still different, the renderer / GL context does.
Pixel statistics against the first frame: number of differing pixels, max abs difference, bounding box.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def h(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]


def pix(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1)
    ys, xs = np.nonzero(d)
    return {"differing_pixels": int(len(ys)), "max_abs_diff": int(d.max()),
            "bbox_yxyx": None if not len(ys) else [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]}


def physics_hashes(env) -> Dict[str, str]:
    d = env.physics.data
    return {"qpos": h(d.qpos), "qvel": h(d.qvel), "qacc_warmstart": h(d.qacc_warmstart), "time": h(np.array(d.time)),
            "xpos": h(d.xpos), "xmat": h(d.xmat), "cam_xpos": h(d.cam_xpos), "cam_xmat": h(d.cam_xmat),
            "task_random_state": h(np.asarray(env.env.task.random.get_state()[1]))}


def gl_info(env) -> Dict[str, Any]:
    out: Dict[str, Any] = {"MUJOCO_GL": os.environ.get("MUJOCO_GL"), "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM")}
    try:
        from OpenGL import GL

        with env.physics.contexts.gl.make_current():
            out["GL_RENDERER"] = GL.glGetString(GL.GL_RENDERER).decode()
            out["GL_VERSION"] = GL.glGetString(GL.GL_VERSION).decode()
    except Exception as err:  # informational only
        out["gl_query_error"] = repr(err)[:150]
    try:
        import dm_control
        import mujoco

        out.update(dm_control=getattr(dm_control, "__version__", None), mujoco=mujoco.__version__)
    except Exception:
        pass
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-seed", type=int, default=1000)
    ap.add_argument("--builds", type=int, default=4)
    ap.add_argument("--renders", type=int, default=5)
    a = ap.parse_args(argv)
    from . import dmc_runner as dr
    from .experiment import load_config

    cfg, _ = load_config(Path(a.experiment) / "config.yaml", False)
    try:
        manifest = dr.read_manifest(cfg)
    except FileNotFoundError:  # local dry run without the dataset: the env block of the 040 manifest (cartpole swingup, repeat 4, 224 px, camera 0)
        manifest = {"env": {"domain": "cartpole", "task": "swingup", "action_repeat": 4, "episode_env_steps": 1000, "image_size": 224, "camera_id": 0}}
        print("manifest not found: using the default cartpole env block (local dry run only)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: Dict[str, Any] = {"init_seed": a.init_seed}
    frames, phys, fixed = [], [], []
    ref_state = None
    for b in range(a.builds):
        env = dr.make_env(cfg, manifest)
        if b == 0:
            rep["gl"] = gl_info(env)
        env.reset(seed=a.init_seed)
        phys.append(physics_hashes(env))
        frames.append(env.render())
        if ref_state is None:
            ref_state = env.get_state()
            rep["same_state_renders"] = [h(env.render()) for _ in range(a.renders)]
            r0 = env.render()
            rep["same_state_render_pixel_stats_vs_first"] = [pix(r0, env.render()) for _ in range(a.renders)]
            env.reset(seed=a.init_seed)
            rep["physics_re_reset"] = {"equal_to_first_reset": physics_hashes(env) == phys[0], "frame_equal_to_first": h(env.render()) == h(frames[0])}
        env.set_state(*ref_state)
        fixed.append(env.render())
        del env
    keys = list(phys[0])
    rep["physics_across_builds"] = {k: {"distinct": len({p[k] for p in phys}), "values": [p[k] for p in phys]} for k in keys}
    rep["render_across_builds"] = {"hashes": [h(f) for f in frames], "distinct": len({h(f) for f in frames}),
                                   "pixel_stats_vs_build0": [pix(frames[0], f) for f in frames[1:]]}
    rep["render_fixed_state"] = {"hashes": [h(f) for f in fixed], "distinct": len({h(f) for f in fixed}),
                                 "pixel_stats_vs_build0": [pix(fixed[0], f) for f in fixed[1:]]}
    rep["verdict_hint"] = (
        "physics_across_builds all distinct==1 and render_across_builds distinct>1 -> the renderer / GL context (not the physics state)"
        if all(v["distinct"] == 1 for v in rep["physics_across_builds"].values()) and rep["render_across_builds"]["distinct"] > 1 else
        "some physics hash differs between builds -> (a) the start state; see which key"
        if any(v["distinct"] > 1 for v in rep["physics_across_builds"].values()) else "all equal: this env is reproducible here")
    try:
        from PIL import Image

        for b, f in enumerate(frames):
            Image.fromarray(f).save(out / f"frame_build{b}.png")
    except ImportError:
        pass
    (out / "diag.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("gl", "physics_re_reset", "render_across_builds", "render_fixed_state", "verdict_hint")}, indent=1)[:3500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
