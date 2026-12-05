"""Stage 0, path P0 (user decision 2026-11-18: no simulator generator exists): CoTracker pseudo ground truth on the existing mp4s and measurement of the tracker's
own error. Pure numpy metric functions (unit-tested in selftest) + IO (av / cv2 / torch hub, only importable in the stage-0 environment).
Nothing here interprets the numbers; they go to results/stage0_p0.json and results/STAGE0.md as facts.

Measurements (there is no ground-truth particle trajectory, so each is a proxy; the first is the only one with a known truth):
  synthetic : frame 0 warped by a KNOWN similarity transform sequence (scale ramp + shift), tracked, error vs the exact transformed anchor positions.
  static    : raw frames 0..3 (actions 0..2 are exactly zero in every episode checked): displacement of tracked points from frame 0 (jitter + any true motion).
  cycle     : forward track from frame 0, then a backward track from the last frame started at the forward end positions: |back(0) - query(0)|.
  mask      : fraction of tracked points inside the (dilated) cloth HSV mask at macro frames (visible points; and all points).
  vis       : visibility fraction per macro frame.
  edges     : kNN-edge length ratio d_ij(t)/d_ij(0) of the tracked points (2D projection; the physical-stretch assumption of spec 11 is NOT testable from 2D).
  flat      : mask area at raw frame 5 / raw frame 0 for ALL local episodes (justifies anchor.flat_max_raw_frame), first nonzero action index."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import anchor as A

# ---------------------------------------------------------------------------------------------------------- pure numpy metrics
def err_in_cloth_units(pos_a, pos_b, size):
    """pos (...,K,2) normalized; size = cloth size (sqrt(area)/224) -> per-point L2 error in cloth-size units."""
    return np.sqrt(((pos_a - pos_b) ** 2).sum(-1)) / size


def summarize(x):
    x = np.asarray(x, np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def similarity_sequence(p0, T, scale_end, shift_px, img=224):
    """Known transform sequence for the synthetic check. p0 (K,2) normalized. Frame t: scale s_t = 1 + (scale_end-1) t/(T-1) about the image center (0.5,0.5),
    shift (shift_px*t/(T-1)/img) in x. Returns (T,K,2) exact positions and the (T,2,3) affine matrices in normalized-pixel units of an img x img frame."""
    out, mats = [], []
    for t in range(T):
        f = t / (T - 1)
        s = 1.0 + (scale_end - 1.0) * f
        dx = shift_px * f / img
        q = (p0 - 0.5) * s + 0.5 + np.array([dx, 0.0])
        out.append(q)
        mats.append(np.array([[s, 0, (0.5 - 0.5 * s + dx) * img], [0, s, (0.5 - 0.5 * s) * img]]))
    return np.stack(out), np.stack(mats)


def static_displacement(pos, size, frames=(0, 3)):
    """pos (T,K,2); displacement of every point from frame frames[0] to each frame in [frames[0]..frames[1]] in cloth-size units."""
    a, b = frames
    return err_in_cloth_units(pos[a + 1: b + 1], pos[a][None], size)


def mask_containment(pos, vis, masks, thr=0.5):
    """pos (T,K,2) normalized, vis (T,K), masks (T,224,224) bool (dilated by caller). Returns (frac_visible_inside, frac_all_inside) per frame."""
    T, K, _ = pos.shape
    h = masks.shape[-1]
    xi = np.clip((pos[..., 0] * h).astype(int), 0, h - 1)
    yi = np.clip((pos[..., 1] * h).astype(int), 0, h - 1)
    inside = np.stack([masks[t][yi[t], xi[t]] for t in range(T)])
    v = vis >= thr
    fv = np.array([inside[t][v[t]].mean() if v[t].any() else np.nan for t in range(T)])
    return fv, inside.mean(1)


def edge_ratio(pos, edges):
    """pos (T,K,2) -> (T,E) d_ij(t)/d_ij(0) over directed kNN edges (graph from frame 0)."""
    d = np.sqrt(((pos[:, edges[:, 0]] - pos[:, edges[:, 1]]) ** 2).sum(-1))
    return d / np.maximum(d[0][None], 1e-9)


def first_nonzero_stats(actions_list):
    f = [A.first_nonzero_action(a) for a in actions_list]
    u, c = np.unique(f, return_counts=True)
    return {"values": [int(x) for x in u], "counts": [int(x) for x in c], "n": len(f)}


# ---------------------------------------------------------------------------------------------------------- IO (stage-0 environment: av, cv2, torch, hub)
def decode_video(path, max_frames=None):
    import av
    c = av.open(str(path))
    out = []
    for i, f in enumerate(c.decode(video=0)):
        out.append(f.to_ndarray(format="rgb24"))
        if max_frames and len(out) >= max_frames:
            break
    c.close()
    return np.stack(out)


def to224(frame):
    import cv2
    return cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)


def cloth_mask224(frame512_or_224, mcfg):
    import cv2
    from exp002.masks import cloth_mask
    f = frame512_or_224 if frame512_or_224.shape[0] == 224 else to224(frame512_or_224)
    return cloth_mask(f, mcfg)


def load_tracker(cfg, torch_home):
    import os
    import torch
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    t = cfg["tracks"]
    m = torch.hub.load("%s:%s" % (t["repo"], t["commit"]), t["tracker"], trust_repo=True)
    return m.eval()


def track(model, video_u8, queries_norm, size, backward=False, t_query=0, device="cpu"):
    """video_u8 (T,512,512,3), queries_norm (K,2) normalized [0,1] -> (pos (T,K,2) normalized, vis (T,K) float). Video resized to size x size."""
    import cv2
    import torch
    vv = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in video_u8])
    x = torch.from_numpy(vv).permute(0, 3, 1, 2)[None].float().to(device)
    q = torch.zeros(1, len(queries_norm), 3)
    q[0, :, 0] = float(t_query)
    q[0, :, 1:] = torch.from_numpy(np.asarray(queries_norm, np.float32)) * size
    with torch.no_grad():
        tr, vis = model(x, queries=q.to(device), backward_tracking=bool(backward))
    return (tr[0].float().cpu().numpy() / size), vis[0].float().cpu().numpy()


def warp_video(frame0_u8, mats, size=512):
    import cv2
    sc = size / 224.0
    out = []
    for M in mats:
        Mp = M.copy()
        Mp[:, 2] *= sc
        out.append(cv2.warpAffine(frame0_u8, Mp, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)


# ---------------------------------------------------------------------------------------------------------- stage driver
def _levels_dirs(cfg2, data_root, part):
    return [(l, Path(data_root) / ("%s_%s" % (l, part))) for l in cfg2["data"]["levels"]]


def run_p0(cfg, cfg2, paths, dry_run=False, log=print):
    import torch
    cs = cfg["stage0"]["cpu_sample"]
    size = int(cs["video_size"])
    K = int(cfg["anchor"]["K"])
    mcfg = cfg2["mask"]
    chk = cfg["stage0"]["checks"]
    res_dir = paths["results_dir"]
    cache = paths["cache017"] / "stage0"
    cache.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    plan = [(l, d) for l, d in _levels_dirs(cfg2, paths["data_root"], cs["part"])]
    log("stage0 P0 plan: %d levels x %d episode(s), size %d, K %d, cycle on first %d, synthetic %d" % (len(plan), cs["episodes_per_level"], size, K, cs["cycle_episodes"], cs["synthetic_episodes"]))
    if dry_run:
        return None
    t_all = time.time()
    model = load_tracker(cfg, paths["cache017"] / "torch_home")
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    meta_cache = {}
    per_ep = []
    for li, (lvl, d) in enumerate(plan):
        meta = torch.load(d / "metadata.pt", map_location="cpu", weights_only=True)
        for r in range(int(cs["episodes_per_level"])):
            e = meta[r]
            name = Path(e["video_path"]).name
            cf = cache / ("ep_%s_%s.npz" % (lvl, name.replace(".mp4", "")))
            if cf.exists():
                z = np.load(cf, allow_pickle=True)
                per_ep.append({k: z[k] for k in z.files})
                log("cached %s" % cf.name)
                continue
            t0 = time.time()
            v = decode_video(d / name)
            fr224 = np.stack([to224(f) for f in v])
            masks = np.stack([cloth_mask224(f, mcfg) for f in fr224])
            p0 = A.fps_from_mask(masks[0], K)
            area0 = float(masks[0].sum())
            size_c = A.cloth_size(area0)
            pos, vis = track(model, v, p0, size)
            do_cycle = li < int(cs["cycle_episodes"]) and chk["cycle"]
            back0 = None
            if do_cycle:
                pb, vb = track(model, v, pos[-1], size, backward=True, t_query=len(v) - 1)
                back0 = pb[0]
            rec = {"level": lvl, "name": name, "pos": pos.astype(np.float32), "vis": vis.astype(np.float32), "p0": p0, "area0": area0, "size_c": size_c,
                   "mask_area224": masks.reshape(len(masks), -1).sum(1), "back0": back0 if back0 is not None else np.zeros((0, 2)), "seconds": time.time() - t0,
                   "mask_in": np.stack(mask_containment(pos, vis, np.stack([_dilate(m) for m in masks]), cfg["tracks"]["visibility_threshold"]))}
            np.savez(cf, **rec)
            per_ep.append(rec)
            log("%s %s done in %.0fs (cycle=%s)" % (lvl, name, time.time() - t0, do_cycle))
    # synthetic known-transform checks on the first synthetic_episodes sampled episodes
    syn = []
    for i in range(int(cs["synthetic_episodes"])):
        lvl, d = plan[(0, 8)[i % 2]] if len(plan) >= 9 else plan[i]
        sf = cache / ("syn_%s_%d.npz" % (lvl, i))
        if sf.exists():
            z = np.load(sf, allow_pickle=True)
            syn.append({k: z[k] for k in z.files})
            continue
        meta = torch.load(d / "metadata.pt", map_location="cpu", weights_only=True)
        name = Path(meta[0]["video_path"]).name
        v0 = decode_video(d / name, max_frames=1)[0]
        v0_224 = to224(v0)
        m0 = cloth_mask224(v0_224, mcfg)
        p0 = A.fps_from_mask(m0, K)
        scale = float(chk["synthetic_affine"]["scales"][i % len(chk["synthetic_affine"]["scales"])])
        gt, mats = similarity_sequence(p0, 65, scale, float(chk["synthetic_affine"]["shift_px"]))
        vid = warp_video(v0, mats)
        pos, vis = track(model, vid, p0, size)
        size_c = A.cloth_size(float(m0.sum()))
        rec = {"level": lvl, "scale_end": scale, "err_cloth_units": err_in_cloth_units(pos, gt, size_c), "vis": vis.astype(np.float32), "seconds": 0.0}
        np.savez(sf, **rec)
        syn.append(rec)
        log("synthetic %s scale_end %.2f done" % (lvl, scale))
    out = aggregate_p0(cfg, cfg2, per_ep, syn)
    out["flat_check"] = flat_check(cfg, cfg2, paths, log)
    out["wall_seconds_this_invocation"] = time.time() - t_all          # NOT the total when episodes were read from the cache (earlier bug: reported as the total)
    out["episode_seconds_sum_from_cache_files"] = float(sum(float(r["seconds"]) for r in per_ep))     # tracker time of the sampled episodes (forward + cycle), summed over all cached episodes
    out["tracker"] = {"name": cfg["tracks"]["tracker"], "repo": cfg["tracks"]["repo"], "commit": cfg["tracks"]["commit"], "weights": "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",
                      "video_size": size, "K": K, "torch": torch.__version__, "device": "cpu"}
    (res_dir / "stage0_p0.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    write_stage0_md(cfg, out, res_dir / "STAGE0.md")
    return out


def _dilate(m, k=5):
    import cv2
    return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def aggregate_p0(cfg, cfg2, per_ep, syn):
    n_s = int(cfg["anchor"]["n_spring"])
    macro = list(range(0, 65, 5))
    out = {"n_episodes": len(per_ep), "per_level": {}, "synthetic": [], "seconds_per_episode": summarize([float(r["seconds"]) for r in per_ep])}
    stat_all, cyc_all, vis_all, ratio_all = [], [], [], []
    for r in per_ep:
        pos, vis, size_c = r["pos"], r["vis"], float(r["size_c"])
        edges = A.knn_edges(r["p0"], n_s)
        st = static_displacement(pos, size_c, tuple(cfg["stage0"]["checks"]["static_frames_raw"]))
        er = edge_ratio(pos[macro], edges)
        mi = r["mask_in"]
        cyc = err_in_cloth_units(r["back0"], pos[0], size_c) if len(r["back0"]) else np.array([])
        d_ = np.sqrt(((pos[macro][:, edges[:, 0]] - pos[macro][:, edges[:, 1]]) ** 2).sum(-1))
        l_ = A.rest_lengths(r["p0"], edges)
        hinge = (np.maximum(0.0, d_ - l_) / size_c) ** 2
        rec = {"spring_hinge_on_tracker_trajectory_cloth_units2_mean_macro1to12": float(hinge[1:].mean()), "spring_hinge_on_tracker_trajectory_by_macro_frame": [float(hinge[k].mean()) for k in range(len(macro))],
               "cloth_size_norm": size_c, "mask_area224_frame0": float(r["area0"]), "static_disp_cloth_units": summarize(st),
               "static_disp_px224": summarize(st * size_c * 224), "cycle_err_cloth_units": summarize(cyc), "cycle_err_px224": summarize(cyc * size_c * 224),
               "visible_frac_by_macro_frame": [float((vis[t] >= cfg["tracks"]["visibility_threshold"]).mean()) for t in macro],
               "inside_mask_visible_by_macro_frame": [None if not np.isfinite(mi[0][t]) else float(mi[0][t]) for t in macro],
               "inside_mask_all_by_macro_frame": [float(mi[1][t]) for t in macro],
               "edge_ratio": {"by_macro_frame_median": [float(np.median(er[k])) for k in range(len(macro))], "by_macro_frame_p95": [float(np.percentile(er[k], 95)) for k in range(len(macro))],
                              "by_macro_frame_p05": [float(np.percentile(er[k], 5)) for k in range(len(macro))], "frac_gt_1p05_all_frames": float((er[1:] > 1.05).mean())},
               "seconds": float(r["seconds"])}
        out["per_level"][str(r["level"]) + "/" + str(r["name"])] = rec
        stat_all.append(st.reshape(-1) * size_c * 224)
        if len(cyc):
            cyc_all.append(cyc * size_c * 224)
        vis_all.append(vis[macro])
        ratio_all.append(er[1:].reshape(-1))
    if vis_all:
        out["visible_frac_by_macro_frame_mean_over_episodes"] = [float(np.mean([(v[k] >= cfg["tracks"]["visibility_threshold"]).mean() for v in vis_all])) for k in range(len(macro))]
        out["visibility_values_boolean"] = bool(all(set(np.unique(v)) <= {0.0, 1.0} for v in vis_all))
    out["inside_mask_all_points_by_macro_frame_mean_over_episodes"] = [float(np.mean([r_["mask_in"][1][macro][k] for r_ in per_ep])) for k in range(len(macro))] if per_ep else None
    out["spring_hinge_on_tracker_trajectory_cloth_units2"] = summarize([out["per_level"][k]["spring_hinge_on_tracker_trajectory_cloth_units2_mean_macro1to12"] for k in out["per_level"]])
    out["static_disp_px224_all"] = summarize(np.concatenate(stat_all)) if stat_all else {}
    out["cycle_err_px224_all"] = summarize(np.concatenate(cyc_all)) if cyc_all else {}
    out["visible_frac_all_macro"] = float((np.concatenate(vis_all) >= cfg["tracks"]["visibility_threshold"]).mean()) if vis_all else None
    out["edge_ratio_all"] = summarize(np.concatenate(ratio_all)) if ratio_all else {}
    for s in syn:
        e = s["err_cloth_units"]
        out["synthetic"].append({"level": str(s["level"]), "scale_end": float(s["scale_end"]), "err_cloth_units_all": summarize(e), "err_cloth_units_last_frame": summarize(e[-1]),
                                 "visible_frac_mean": float(np.mean(s["vis"] >= cfg["tracks"]["visibility_threshold"]))})
    return out


def flat_check(cfg, cfg2, paths, log=print):
    """Mask area ratio (raw frame 5 and 10 vs frame 0) over ALL local episodes of the 9 test levels and the 3 train levels (first 300 each), plus first nonzero action index."""
    import torch
    tol = float(cfg["stage0"]["checks"]["flat_area_ratio_tol"])
    mcfg = cfg2["mask"]
    rows = []
    for part, levels, n in (("train", cfg2["data"]["train_levels_b"], 300), ("test", cfg2["data"]["levels"], 100)):
        for lvl in levels:
            d = Path(paths["data_root"]) / ("%s_%s" % (lvl, part))
            if not (d / "metadata.pt").exists():
                continue
            meta = torch.load(d / "metadata.pt", map_location="cpu", weights_only=True)[:n]
            for e in meta:
                a = e["actions"][:, cfg2["data_impl"]["action_dims"]].float().numpy()
                v = decode_video(d / Path(e["video_path"]).name, max_frames=11)
                ar = [float(cloth_mask224(to224(v[t]), mcfg).sum()) for t in (0, 3, 5, 10)]
                rows.append((lvl, part, A.first_nonzero_action(a), ar))
    r5 = np.array([r[3][2] / max(r[3][0], 1) for r in rows])
    r3 = np.array([r[3][1] / max(r[3][0], 1) for r in rows])
    r10 = np.array([r[3][3] / max(r[3][0], 1) for r in rows])
    f = np.array([r[2] for r in rows])
    u, c = np.unique(f, return_counts=True)
    return {"n_episodes": len(rows), "first_nonzero_action_index": {"values": [int(x) for x in u], "counts": [int(x) for x in c]},
            "tol": tol, "area_ratio_raw3_vs_raw0": summarize(r3), "area_ratio_raw5_vs_raw0": summarize(r5), "area_ratio_raw10_vs_raw0": summarize(r10),
            "frac_raw3_within_tol": float((np.abs(r3 - 1) <= tol).mean()), "frac_raw5_within_tol": float((np.abs(r5 - 1) <= tol).mean()), "frac_raw10_within_tol": float((np.abs(r10 - 1) <= tol).mean()),
            "note": "mask proxy: 512->224 via cv2 INTER_AREA (not the branch transform); HSV rule of config 002 mask"}


def write_stage0_md(cfg, o, path):
    L = []
    a = L.append
    a("# Stage 0 (P0): CoTracker pseudo ground truth, tracker error measurement")
    a("")
    a("Facts only (experimenter). No interpretation. Source: results/stage0_p0.json (written by `python run.py stage0`, CPU).")
    a("")
    a("## Setup")
    t = o["tracker"]
    a("- Path P0 only (no simulator generator exists, user 2026-11-18). metadata.pt has no per-frame particle positions or camera parameters (keys: video_path, actions, length, seed, cloth_dimx, cloth_dimy, x0, n_attempts; verified by loading local metadata, 2026-11-18).")
    a("- Tracker: %s, repo %s @ %s, weights %s (확인 필요: version choice and non-commercial license terms of the CoTracker3 weights)." % (t["name"], t["repo"], t["commit"], t["weights"]))
    a("- Queries: K=%d anchors = farthest point sampling on the frame-0 cloth HSV mask (224 px, cv2 INTER_AREA proxy here), tracked over all 65 frames at %d x %d on CPU (torch %s)." % (t["K"], t["video_size"], t["video_size"], t["torch"]))
    a("- Episodes: %d (first test episode of each of the 9 levels). Seconds per episode: %s. Sum of per-episode tracker seconds (from the cache files): %.0f. Wall seconds of the invocation that wrote this file: %.0f (a re-run reads cached episodes, so this is smaller than the sum)." % (o["n_episodes"], json.dumps(o["seconds_per_episode"]), o["episode_seconds_sum_from_cache_files"], o["wall_seconds_this_invocation"]))
    a("")
    a("## Measured numbers (units: px at 224 unless stated; cloth units = divided by sqrt(frame-0 mask area))")
    a("- Synthetic known-transform tracking error (cloth units): " + json.dumps(o["synthetic"]))
    a("- Static frames (raw 0..3) displacement from frame 0, px224, all episodes: " + json.dumps(o["static_disp_px224_all"]))
    a("- Cycle (forward then backward) error at frame 0, px224: " + json.dumps(o["cycle_err_px224_all"]))
    a("- Visible fraction (vis >= %.1f), all macro frames, all anchors: %s. By macro frame 0..12 (mean over episodes): %s. Tracker visibility values are boolean: %s" % (cfg["tracks"]["visibility_threshold"], o["visible_frac_all_macro"], [round(x, 3) for x in o["visible_frac_by_macro_frame_mean_over_episodes"]], o["visibility_values_boolean"]))
    a("- Fraction of ALL tracked points (visible or not) inside the 5x5-dilated cloth mask, by macro frame 0..12 (mean over episodes): %s" % [round(x, 3) for x in o["inside_mask_all_points_by_macro_frame_mean_over_episodes"]])
    a("- Spring hinge evaluated on the tracker's OWN trajectories (kNN n_s, rest = frame-0 distances, units: cloth size^2, mean over edges and macro frames 1..12), over the 9 episodes: %s" % json.dumps(o["spring_hinge_on_tracker_trajectory_cloth_units2"]))
    a("- 2D kNN-edge length ratio d(t)/d(0), macro frames 1..12, all edges: " + json.dumps(o["edge_ratio_all"]))
    a("- Initial-flat check over all local episodes: " + json.dumps(o["flat_check"]))
    a("")
    a("## Per episode")
    for k, v in o["per_level"].items():
        a("- %s: cloth size (norm) %.4f, mask area frame0 %.0f px; static disp px224 %s; cycle px224 %s; visible frac by macro frame %s; inside-mask (visible pts) by macro frame %s; edge ratio median by macro frame %s; frac edge ratio > 1.05: %.3f" % (
            k, v["cloth_size_norm"], v["mask_area224_frame0"], json.dumps(v["static_disp_px224"]), json.dumps(v["cycle_err_px224"]), [round(x, 2) for x in v["visible_frac_by_macro_frame"]],
            [None if x is None else round(x, 2) for x in v["inside_mask_visible_by_macro_frame"]], [round(x, 3) for x in v["edge_ratio"]["by_macro_frame_median"]], v["edge_ratio"]["frac_gt_1p05_all_frames"]))
    a("")
    a("## Not done / limits (facts)")
    a("- No ground-truth particle trajectories exist, so only the synthetic transform has a known truth; static / cycle / mask / edge numbers are proxies.")
    a("- Sample is 1 episode per level at CPU speed. Tracks for all 900 training + 900 test episodes (needed for M2/M3 training) are a GPU stage (`tracks`), not run here.")
    a("- The cloth moves in 3D and is seen in 2D projection; 2D neighbour distances can shrink when the cloth tilts or folds, and stretch is not separable from perspective.")
    Path(path).write_text("\n".join(L) + "\n")
