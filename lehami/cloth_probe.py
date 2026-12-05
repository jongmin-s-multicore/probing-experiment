"""Linear size read-out of experiment 026 (the 002 / 006 / 022 protocol, numpy only).

Per cell (model, rollout step k) a ridge probe is refitted on the pooled features of the probe-training rows
(one sample per episode, label = log nominal area ratio of the episode's size, the 002 primary target), with alpha chosen
by episode-grouped 3-fold CV inside those rows only (``exp002.directions.ridge_fit``, alphas of 002), for the 5 probe
seeds 0..4 (the seed fixes the CV folds, as in 006). The probe is applied to the test rows (9 sizes x 100 episodes) and
R2 = 1 - SSE / SST is taken on the role masks ``unseen`` (untrained sizes), ``trained`` and ``all`` (as ``cell_numbers``
of 022); the number reported for a cell is the mean over the probe seeds. A permutation control refits the same probe with
the training labels permuted across training rows (``np.random.RandomState(permute_seed_base + probe_seed)``,
002's ``shuffle_episode_labels``), applied to the same test rows.

``exp002`` (experiments/002_single_size_sweep/src) is imported, not copied, so the ridge, folds and alphas are the ones of
002; ``check_against_002`` compares this experiment's probe settings with 002's config.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC002 = REPO_ROOT / "experiments" / "002_single_size_sweep" / "src"
CONFIG002 = REPO_ROOT / "experiments" / "002_single_size_sweep" / "config.yaml"
ROLES = ("unseen", "trained", "all")


def _exp002():
    if str(SRC002) not in sys.path:
        sys.path.insert(0, str(SRC002))
    from exp002 import directions

    return directions


def check_against_002(probe_cfg: Dict[str, Any], data_cfg: Dict[str, Any]) -> List[str]:
    """Differences between this config and experiments/002 config.yaml (probe alphas / folds / seeds, area ratios, levels)."""
    import yaml

    if not CONFIG002.is_file():
        return [f"{CONFIG002} not found"]
    c2 = yaml.safe_load(CONFIG002.read_text())
    out = []
    if [float(a) for a in c2["probe_impl"]["ridge_alphas"]] != [float(a) for a in probe_cfg["ridge_alphas"]]:
        out.append("ridge_alphas differ from 002")
    if int(c2["probe_impl"]["inner_folds"]) != int(probe_cfg["inner_folds"]):
        out.append("inner_folds differ from 002")
    if c2["data_impl"]["area_ratio"] != data_cfg["area_ratio"]:
        out.append("area_ratio differs from 002")
    if list(c2["data"]["levels"]) != list(data_cfg["levels"]):
        out.append("levels differ from 002")
    return out


def role_masks(rows_test: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    roles = np.array([r["role"] for r in rows_test])
    return {"unseen": (roles == "interp") | (roles == "extrap"), "trained": roles == "trained", "all": np.ones(len(roles), bool)}


def r2_of(y: np.ndarray, h: np.ndarray) -> float:
    sst = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - ((y - h) ** 2).sum() / sst) if sst > 1e-12 else float("nan")


def fit_predict(Xtr, ytr, Xte, probe_cfg: Dict[str, Any], seed: int):
    D = _exp002()
    m = D.ridge_fit(np.asarray(Xtr, np.float32), np.asarray(ytr, float), np.arange(len(ytr)),
                    probe_cfg["ridge_alphas"], probe_cfg["inner_folds"], seed)
    return D.ridge_predict(m, np.asarray(Xte, np.float32)), float(m["alpha"])


def cell(Xtr, ytr, Xte, yte, masks, probe_cfg, var_all: float) -> Dict[str, Any]:
    """One (model, step) cell: real-label probe and permutation control, over the probe seeds."""
    seeds = [int(s) for s in probe_cfg["seeds"]]
    out: Dict[str, Any] = {}
    real_h, perm_h, alphas = [], [], []
    for s in seeds:
        h, a = fit_predict(Xtr, ytr, Xte, probe_cfg, s)
        real_h.append(h)
        alphas.append(a)
        yperm = np.asarray(ytr)[np.random.RandomState(int(probe_cfg["permute_seed_base"]) + s).permutation(len(ytr))]
        perm_h.append(fit_predict(Xtr, yperm, Xte, probe_cfg, s)[0])
    for tag, H in (("", real_h), ("perm_", perm_h)):
        for role in ROLES:
            m = masks[role]
            per_seed = [r2_of(yte[m], h[m]) for h in H]
            out[f"{tag}r2_{role}_probe_seeds"] = per_seed
            out[f"{tag}r2_{role}"] = float(np.nanmean(per_seed)) if np.isfinite(per_seed).any() else float("nan")
    for role in ROLES:
        m = masks[role]
        out[f"mae_{role}"] = float(np.mean([np.abs(yte[m] - h[m]).mean() for h in real_h]))
        out[f"r2c_{role}"] = float(np.mean([1.0 - ((yte[m] - h[m]) ** 2).mean() / var_all for h in real_h]))
    out["alpha_probe_seeds"] = alphas
    out["level_mean_pred"] = np.mean(real_h, axis=0).tolist()  # per test row, mean over probe seeds (reduced by the caller)
    return out


def level_means(pred_rows: Sequence[float], levels: Sequence[str], order: Sequence[str]) -> Dict[str, float]:
    lv = np.array(levels)
    p = np.asarray(pred_rows, float)
    return {l: float(p[lv == l].mean()) for l in order if (lv == l).any()}


def probe_model(feats: np.ndarray, rows: Sequence[Dict[str, Any]], n_train: int, probe_cfg: Dict[str, Any],
                level_order: Sequence[str], steps: Sequence[int]) -> Dict[str, Any]:
    """``feats`` ``(E, K + 1, d)``: rows (probe-training first) x rollout steps 0..K x pooled feature. Returns per-step cells."""
    ytr = np.array([r["nominal_log_area"] for r in rows[:n_train]])
    yte = np.array([r["nominal_log_area"] for r in rows[n_train:]])
    masks = role_masks(rows[n_train:])
    var_all = float(np.var(yte))
    levels = [r["level"] for r in rows[n_train:]]
    out: Dict[str, Any] = {"steps": {}}
    for k in steps:
        c = cell(feats[:n_train, k], ytr, feats[n_train:, k], yte, masks, probe_cfg, var_all)
        c["level_mean_pred"] = level_means(c["level_mean_pred"], levels, level_order)
        out["steps"][str(k)] = c
    return out
