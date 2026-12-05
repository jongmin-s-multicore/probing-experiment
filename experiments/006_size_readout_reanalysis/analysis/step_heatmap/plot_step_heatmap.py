"""Heatmaps of cloth size readout per rollout step. Descriptive plots of STORED results only (no new measurement, no verdict).
Inputs: 006 results.json (F; block-6 output, seed mean of 3), 004 depth_r2.csv (condition (b), real-latent input, mean over train/probe seeds).
Run: ~/miniconda3/envs/lab07/bin/python plot_step_heatmap.py"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#9ec5f4", "#f0efec", "#f2aeae", "#e34948", "#9c2625"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CONDS = [("single_ind", "(a) trained on 1 size"), ("multi_60_ind_160", "(b) trained on 3 sizes")]


def heat(ax, M, cmap, norm, fmt, xt, yt, fs=7.5, text_vals=None):
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(xt)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(yt)), minor=True)
    ax.grid(which="minor", color=SURF, lw=1.5)
    ax.tick_params(which="minor", length=0)
    V = M if text_vals is None else text_vals
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]) or not np.isfinite(V[i, j]):
                continue
            r, g, b, _ = im.cmap(im.norm(M[i, j]))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            ax.text(j, i, fmt % V[i, j], ha="center", va="center", fontsize=fs, color="white" if lum < 0.45 else INK)
    return im


def main() -> None:
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "axes.edgecolor": SURF, "savefig.facecolor": SURF})
    with open(EXP / "006_size_readout_reanalysis" / "results.json", encoding="utf-8") as f:
        d = json.load(f)
    F = d["F"]
    steps = F["steps"]
    levels = F["levels"]

    def true_levels(kind):
        t = np.array(F["encoder_reference"][kind]["q"]["per_level_true"], float)
        return t if t.ndim == 1 else t[0]

    dump = {"levels": levels, "steps": steps}
    for kind, note in (("transfer", "fixed ruler: probe fitted on real encoder tokens"), ("retrained", "probe refitted at every step")):
        true = np.exp(true_levels(kind))
        order = np.argsort(-true)
        yt = ["%s (true %.2f)" % (levels[i], true[i]) for i in order]
        enc = np.exp(np.array(F["encoder_reference"][kind]["q"]["per_level_mean_pred"]))
        fig, ax = plt.subplots(2, 3, figsize=(17, 8.2), sharey=True, layout="constrained")
        norm = TwoSlopeNorm(0, np.log(0.26), np.log(2.5))
        for r, (c, cl) in enumerate(CONDS):
            S = F["seed_summary"][c]
            g_fn = lambda m: np.exp(np.array(S["%s|%s|per_level_mean_pred" % (kind, m)]["mean"]))
            for k, (A, t) in enumerate(((enc, "Real frames (encoder; model not used)"), (g_fn("teacher_forced"), cl + ": 1-step from real frame"), (g_fn("open_loop"), cl + ": open-loop rollout"))):
                a = ax[r, k]
                M = A.T[order]
                im = heat(a, np.log(M), DIV, norm, "%.2f", steps, yt, text_vals=M)
                a.set_title(t, fontsize=10, loc="left", color=INK)
                if r == 1:
                    a.set_xlabel("step k")
                dump["%s|%s|%s" % (kind, c, ["encoder", "teacher_forced", "open_loop"][k])] = A.T.tolist()
        cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
        tk = [0.26, 0.4, 0.6, 1, 1.6, 2.5]
        cb.set_ticks(np.log(tk))
        cb.set_ticklabels([str(x) for x in tk])
        cb.outline.set_visible(False)
        cb.set_label("read-out area ratio (1 = ind)")
        fig.suptitle("Read-out cloth size by true level and step, block-6 output (%s). Mean of 3 training seeds; exp of mean log-prediction." % note, fontsize=11, x=0.01, ha="left")
        fig.savefig(HERE / ("fig_size_level_x_step_%s.png" % kind), dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15, 3.6), sharey=True, layout="constrained")
    for a, kind in zip(ax, ("transfer", "retrained")):
        rows, names = [np.array(F["encoder_reference"][kind]["r2"]["unseen"])], ["real frames (encoder)"]
        for c, cl in CONDS:
            for m, ml in (("teacher_forced", "1-step"), ("open_loop", "rollout")):
                rows.append(np.array(F["seed_summary"][c]["%s|%s|r2|unseen" % (kind, m)]["mean"]))
                names.append("%s %s" % (cl[:3], ml))
        M = np.array(rows)
        dump["r2_unseen|" + kind] = dict(zip(names, M.tolist()))
        im = heat(a, M, SEQ, plt.Normalize(0, 1), "%.2f", steps, names)
        a.set_title("R2, unseen sizes - " + ("fixed probe" if kind == "transfer" else "probe refitted per step"), fontsize=10, loc="left")
        a.set_xlabel("step k")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("R2")
    fig.savefig(HERE / "fig_r2_arm_x_step.png", dpi=130)
    plt.close(fig)

    g = collections.defaultdict(list)
    with open(EXP / "004_depth_truncation" / "results" / "depth_r2.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["module"] == "predictor" and r["level"] == "ALL" and r["probe"] == "linear" and r["fit"] == "new" and r["control"] in ("real", "random_init"):
                g[r["control"], r["split"], r["timepoint"], int(r["depth"])].append(float(r["r2"]))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True, layout="constrained")
    yt = [(c, t) for c in ("real", "random_init") for t in ("early", "late")]
    for a, sp in zip(ax, ("train", "interp", "extrap")):
        M = np.array([[np.mean(g[c, sp, t, m]) for m in range(7)] for c, t in yt])
        im = heat(a, M, SEQ, plt.Normalize(0, 1), "%.2f", ["in"] + list(range(1, 7)), ["%s, %s frames" % ("trained" if c == "real" else "random-init", t) for c, t in yt])
        a.set_title("%s sizes" % sp, fontsize=10, loc="left")
        a.set_xlabel("predictor block output")
        dump["004|" + sp] = M.tolist()
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("R2")
    fig.suptitle("Block axis, real-frame input only (no rollout), condition (b), probe refitted per block (experiment 004)", fontsize=11, x=0.01, ha="left")
    fig.savefig(HERE / "fig_r2_block_real_input.png", dpi=130)
    plt.close(fig)
    with open(HERE / "plotted_values.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, indent=1)
    print("per_level_true", true_levels("transfer"))
    for k, _ in (("transfer", 2), ("retrained", 2)):
        for c, _ in CONDS:
            A = np.array(dump["%s|%s|open_loop" % (k, c)])
            print(k, c, "k=1", A[:, 0].round(2), "k=4", A[:, 3].round(2), "k=12", A[:, 11].round(2))


if __name__ == "__main__":
    main()
