"""Matched fine-tune loop of 023 (own loop, not hydra train.py). Loss = VWorldModel.forward z_loss (visual + proprio dims, concat_dim 1, num_hist 1, teacher forced, target detached);
decoder unused; encoder frozen (tokens from the cache). arm N-ft: no query module (proprio input 0). Q / Q-obj: delta = query.out(z_phys(frame-0 tokens)) ADDED to the proprio
embedding of both frames. Checkpoints with resume (atomic write)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import evalcore as EC


def trainable_parts(model):
    return {"predictor": model.predictor, "action_encoder": model.action_encoder, "proprio_encoder": model.proprio_encoder}


def make_optimizer(model, query, t):
    parts = trainable_parts(model)
    groups = [{"params": list(parts["predictor"].parameters()), "lr": t["lr_predictor"]},
              {"params": list(parts["action_encoder"].parameters()), "lr": t["lr_action_encoder"]},
              {"params": list(parts["proprio_encoder"].parameters()), "lr": t["lr_proprio_encoder"]}]
    if query is not None:
        groups.append({"params": list(query.parameters()), "lr": t["lr_query"], "weight_decay": t["wd_query"]})
    return torch.optim.AdamW(groups)


def z_loss_terms(model, z_pred, z_tgt):
    """Same terms as VWorldModel.forward for concat_dim 1."""
    ad, pd = model.action_dim, model.proprio_dim
    mse = torch.nn.functional.mse_loss
    z_loss = mse(z_pred[..., :-ad], z_tgt[..., :-ad].detach())
    z_vis = mse(z_pred[..., :-(pd + ad)], z_tgt[..., :-(pd + ad)].detach())
    z_pro = mse(z_pred[..., -(pd + ad):-ad], z_tgt[..., -(pd + ad):-ad].detach())
    return z_loss, z_vis, z_pro


def forward_loss(model, query, batch, device, use_mask):
    """batch: numpy dict from TrainCache.batch. Returns (z_loss, z_visual_loss, z_proprio_loss)."""
    vis = torch.as_tensor(batch["vis"], device=device)
    acts = torch.as_tensor(batch["acts"], device=device)
    add = None
    if query is not None:
        keep = torch.as_tensor(batch["keep"], device=device) if use_mask else None
        add = query(torch.as_tensor(batch["vis0"], device=device), keep)                    # (B,10)
    z = EC.build_z(model, vis, acts, add)                                                    # (B,2,P,D)
    z_pred = model.predict(z[:, :1])                                                         # num_hist 1
    return z_loss_terms(model, z_pred, z[:, 1:])


def rng_state():
    st = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_ckpt(path, step, model, query, opt, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"step": int(step), "meta": meta, "opt": opt.state_dict(), "rng": rng_state(),
               "parts": {k: v.state_dict() for k, v in trainable_parts(model).items()}, "query": None if query is None else query.state_dict()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, query, opt, device):
    p = torch.load(path, map_location="cpu", weights_only=False)
    for k, v in trainable_parts(model).items():
        v.load_state_dict(p["parts"][k])
    if query is not None:
        query.load_state_dict(p["query"])
    opt.load_state_dict(p["opt"])
    set_rng_state(p["rng"])
    return int(p["step"]), p["meta"]


def run_finetune(model, query, get_batch, steps, t, ckpt_path, device, use_mask=False, log_path=None, resume=True, meta=None, stop_after=None, log=print):
    """get_batch(step) -> numpy batch dict (includes 'keep' when use_mask). Trains from the latest checkpoint if present. `stop_after` (selftest): stop after this absolute step.
    Returns the list of logged records."""
    for p in model.parameters():
        p.requires_grad_(False)
    for part in trainable_parts(model).values():
        for p in part.parameters():
            p.requires_grad_(True)
    model.encoder.eval()
    opt = make_optimizer(model, query, t)
    step = 0
    if resume and ckpt_path is not None and Path(ckpt_path).exists():
        step, _ = load_ckpt(ckpt_path, model, query, opt, device)
        log("resumed from %s at step %d" % (ckpt_path, step))
    recs = []
    t0 = time.time()
    end = steps if stop_after is None else min(steps, stop_after)
    for part in trainable_parts(model).values():
        part.train()
    if query is not None:
        query.train()
    while step < end:
        batch = get_batch(step)
        z_loss, z_vis, z_pro = forward_loss(model, query, batch, device, use_mask)
        opt.zero_grad(set_to_none=True)
        z_loss.backward()
        opt.step()
        step += 1
        if step % int(t["log_every"]) == 0 or step == steps:
            rec = {"step": step, "z_loss": z_loss.detach().item(), "z_visual_loss": z_vis.detach().item(), "z_proprio_loss": z_pro.detach().item(), "seconds": time.time() - t0}
            recs.append(rec)
            if log_path is not None:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            log("step %d/%d z_loss %.5f z_vis %.5f z_pro %.5f" % (step, steps, rec["z_loss"], rec["z_visual_loss"], rec["z_proprio_loss"]))
        if ckpt_path is not None and (step % int(t["ckpt_every"]) == 0 or step == steps):
            save_ckpt(ckpt_path, step, model, query, opt, meta or {})
    return recs, step
