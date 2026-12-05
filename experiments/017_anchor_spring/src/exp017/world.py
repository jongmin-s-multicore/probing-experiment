"""Branch-dependent model construction and checkpoint I/O (GPU stages; needs the ACWM-Phys checkout on sys.path, hydra/omegaconf, einops).
UNVERIFIED on a real run (no checkpoint, no GPU, no hydra on the authoring machine): the construction mirrors branch train.py init_models for env acwm_cloth_move with
num_hist 1, num_pred 1, concat_dim 1, action_emb_dim 10, proprio_emb_dim 10 (read from conf/*.yaml via OmegaConf, not hard-coded) and is checked by Stage 1 on the GPU."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from . import amodel as M
from .base import VARIANT_SPEC


def add_branch(paths):
    p = str(paths["acwm_src"])
    if p not in sys.path:
        sys.path.insert(0, p)


def build_world(cfg, paths, device, seed_random_predictor=None):
    """Returns (model VWorldModel, extra dict). seed_random_predictor: int -> the predictor is re-initialized with that torch seed (random-init control, same rule as 005: 1234 + train seed)."""
    import hydra
    from omegaconf import OmegaConf
    add_branch(paths)
    conf = Path(paths["acwm_src"]) / "conf"
    tc = cfg["train"]
    b = cfg["base"]
    L = lambda rel: OmegaConf.load(conf / rel)
    encoder = hydra.utils.instantiate(L("encoder/dino.yaml"))
    for p in encoder.parameters():
        p.requires_grad = False
    proprio_dim_in, action_dim_in = 1, len(tc["action_dims"]) * b["frameskip"]
    proprio_enc = hydra.utils.instantiate(L("proprio_encoder/proprio.yaml"), in_chans=proprio_dim_in, emb_dim=tc["proprio_emb_dim"])
    action_enc = hydra.utils.instantiate(L("action_encoder/proprio.yaml"), in_chans=action_dim_in, emb_dim=tc["action_emb_dim"])
    dim = encoder.emb_dim + (proprio_enc.emb_dim * tc["num_proprio_repeat"] + action_enc.emb_dim * tc["num_action_repeat"]) * tc["concat_dim"]
    n_side = tc["img_size"] // 16
    if seed_random_predictor is not None:
        torch.manual_seed(int(seed_random_predictor))
    predictor = hydra.utils.instantiate(L("predictor/vit.yaml"), num_patches=n_side ** 2, num_frames=b["num_hist"], dim=dim)
    decoder = hydra.utils.instantiate(L("decoder/vqvae.yaml"), emb_dim=encoder.emb_dim)
    from models.visual_world_model import VWorldModel
    model = VWorldModel(image_size=tc["img_size"], num_hist=b["num_hist"], num_pred=b["num_pred"], encoder=encoder, proprio_encoder=proprio_enc, action_encoder=action_enc,
                        decoder=decoder, predictor=predictor, proprio_dim=tc["proprio_emb_dim"], action_dim=tc["action_emb_dim"], concat_dim=tc["concat_dim"],
                        num_action_repeat=tc["num_action_repeat"], num_proprio_repeat=tc["num_proprio_repeat"], train_encoder=False, train_predictor=True, train_decoder=True)
    return model.to(device), {"dim": dim}


def build_anchor(cfg, model, variant, device):
    """AnchorPredictor around the model's predictor (shared weights) or None."""
    if VARIANT_SPEC[variant]["anchor"] is None:
        return None
    ac = cfg["anchor"]
    mod = M.AnchorModule(dim=model.predictor.pos_embedding.shape[-1], n_freq=int(ac["fourier_freqs"]), type_embedding=bool(ac["type_embedding"]))
    return M.AnchorPredictor(model.predictor, mod, grid=int(ac["grid"])).to(device)


def run_dir(paths, tag):
    return Path(paths["cache017"]) / "runs" / tag


def save_checkpoint(path, model, ap, variant, seed, epoch, extra=None, optim=None):
    """Branch-compatible keys (predictor, decoder, proprio_encoder, action_encoder, epoch; encoder is frozen and not saved, as in the branch) + anchor_module + metadata."""
    ck = {"epoch": int(epoch), "predictor": model.predictor, "decoder": model.decoder, "proprio_encoder": model.proprio_encoder, "action_encoder": model.action_encoder,
          "anchor_module": (ap.module if ap is not None else None), "variant": variant, "seed": int(seed)}
    if extra:
        ck.update(extra)
    if optim:
        ck["optim"] = optim
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    torch.save(ck, tmp)
    Path(tmp).replace(path)


def load_checkpoint(path, cfg, paths, device):
    """-> (model, ap, variant, seed, epoch). The frozen encoder is rebuilt from the hub (same weights; fingerprint is checked by the caller)."""
    add_branch(paths)
    ck = torch.load(path, map_location=device, weights_only=False)      # trusted: our own checkpoints
    model, _ = build_world(cfg, paths, device)
    model.predictor = ck["predictor"].to(device)
    model.decoder = ck["decoder"].to(device)
    model.proprio_encoder = ck["proprio_encoder"].to(device)
    model.action_encoder = ck["action_encoder"].to(device)
    variant = ck["variant"]
    ap = None
    if ck.get("anchor_module") is not None:
        ap = M.AnchorPredictor(model.predictor, ck["anchor_module"].to(device), grid=int(cfg["anchor"]["grid"])).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ap, variant, int(ck["seed"]), int(ck["epoch"]), ck
