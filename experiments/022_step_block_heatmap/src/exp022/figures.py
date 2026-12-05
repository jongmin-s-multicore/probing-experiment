"""Figures of 022. Reads ONLY results.json (plus the small stored real-frame images for the patch-map figure). Descriptive; no thresholds, no verdict text. English labels.
Colors and number printing follow experiments/006_size_readout_reanalysis/analysis/step_heatmap/plot_step_heatmap.py. Also writes plotted_values_022.json (cell values only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
CONDS = [("single_ind", "(a) trained on 1 size"), ("multi_60_ind_160", "(b) trained on 3 sizes")]
MODE_LABEL = {"open_loop": "open-loop", "teacher_forced": "teacher-forced", "open_loop_proprio_reset": "open-loop + proprio reset"}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "font.size": 9, "axes.edgecolor": SURF, "savefig.facecolor": SURF})
    div = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#9ec5f4", "#f0efec", "#f2aeae", "#e34948", "#9c2625"])
    seq = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    return plt, div, seq, TwoSlopeNorm, Normalize


def heat(ax, M, cmap, norm, fmt, xt, yt, fs=7.0, text_vals=None):
    M = np.asarray(M, float)
    V = M if text_vals is None else np.asarray(text_vals, float)
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt)
    ax.set_yticks(range(len(yt)))
    ax.set_yticklabels(yt)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(xt)), minor=True)
    ax.set_yticks(np.arange(-.5, len(yt)), minor=True)
    ax.grid(which="minor", color=SURF, lw=1.5)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]) or not np.isfinite(V[i, j]):
                continue
            r, g, b, _ = im.cmap(im.norm(M[i, j]))
            lum = .2126 * r + .7152 * g + .0722 * b
            ax.text(j, i, fmt % V[i, j], ha="center", va="center", fontsize=fs, color="white" if lum < .45 else INK)
    return im


def _S(res, kind, cond, metric):
    return np.asarray(res["seed_summary"][kind][cond][metric]["mean"], float)         # (modes, 12, nodes)


def build(res, out_dir, frames_dirs=None):
    plt, DIV, SEQ, TwoSlopeNorm, Normalize = _mpl()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ax_ = res["axes"]
    modes, steps, nodes, levels = ax_["modes"], ax_["steps"], ax_["nodes"], ax_["levels"]
    conds = [(c, l) for c, l in CONDS if c in res["seed_summary"]["retrained"]]
    dump = {"description": "cell values only, seed mean over training seeds (3 per condition); rows = node, columns = step", "steps": steps, "nodes": nodes, "levels": levels, "modes": modes, "entries": {}}
    files = []
    nseed = {c: len(res["seed_summary"]["train_runs_used"][c]) for c, _ in conds}

    # (1) R2 heatmaps per condition, modes in columns; unseen and trained separately
    for role in ("unseen", "trained"):
        fig, ax = plt.subplots(len(conds), 3, figsize=(15.5, 3.4 * len(conds)), squeeze=False, layout="constrained")
        for r, (c, cl) in enumerate(conds):
            A = _S(res, "retrained", c, "r2_" + role)
            for m, mode in enumerate(modes):
                M = A[m].T                                                                 # (nodes, steps)
                im = heat(ax[r, m], M, SEQ, Normalize(0, 1), "%.2f", steps, nodes)
                ax[r, m].set_title("%s: %s" % (cl, MODE_LABEL[mode]), fontsize=9.5, loc="left")
                if r == len(conds) - 1:
                    ax[r, m].set_xlabel("rollout step k")
                dump["entries"]["fig1_r2_%s|%s|%s" % (role, c, mode)] = M.tolist()
        cb = fig.colorbar(im, ax=ax, shrink=.8, pad=.01)
        cb.outline.set_visible(False)
        cb.set_label("R2 (%s sizes)" % role)
        fig.suptitle("Linear size readout (R2, %s sizes), probe refitted per cell. y = predictor node (h0 = after position embedding, h1-h6 = block outputs, out = after final norm)" % role, fontsize=10.5, x=.01, ha="left")
        f = out / ("fig1_r2_step_x_node_%s.png" % role)
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f.name)

    # (2) mode differences
    for role in ("unseen", "trained"):
        pairs = [("open_loop_minus_teacher_forced", "open-loop minus teacher-forced"), ("proprio_reset_minus_teacher_forced", "open-loop + proprio reset minus teacher-forced"), ("open_loop_minus_proprio_reset", "open-loop minus open-loop + proprio reset")]
        fig, ax = plt.subplots(len(conds), 3, figsize=(15.5, 3.4 * len(conds)), squeeze=False, layout="constrained")
        allv = []
        for c, _ in conds:
            for pn, _ in pairs:
                allv.append(np.nanmax(np.abs(np.asarray(res["seed_summary"]["mode_diff"]["retrained"][c][pn]["r2_" + role]["mean"], float))))
        lim = max(float(np.nanmax(allv)), 0.05)
        for r, (c, cl) in enumerate(conds):
            for j, (pn, pl) in enumerate(pairs):
                M = np.asarray(res["seed_summary"]["mode_diff"]["retrained"][c][pn]["r2_" + role]["mean"], float).T
                im = heat(ax[r, j], M, DIV, TwoSlopeNorm(0, -lim, lim), "%+.2f", steps, nodes)
                ax[r, j].set_title("%s: %s" % (cl, pl), fontsize=9, loc="left")
                if r == len(conds) - 1:
                    ax[r, j].set_xlabel("rollout step k")
                dump["entries"]["fig2_%s|%s|%s" % (role, c, pn)] = M.tolist()
        cb = fig.colorbar(im, ax=ax, shrink=.8, pad=.01)
        cb.outline.set_visible(False)
        cb.set_label("difference of R2 (%s sizes)" % role)
        fig.suptitle("Mode differences of the linear size readout (R2, %s sizes), probe refitted per cell" % role, fontsize=10.5, x=.01, ha="left")
        f = out / ("fig2_mode_differences_%s.png" % role)
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f.name)

    # (3) 12 x nodes unrolled into one line; per-node change
    colors = {"open_loop": "#e34948", "teacher_forced": "#2a78d6", "open_loop_proprio_reset": "#4a9d5b"}
    nN = len(nodes)
    fig, ax = plt.subplots(2 * len(conds), 1, figsize=(16, 3.3 * 2 * len(conds)), squeeze=False, layout="constrained", sharex=True)
    xs = np.arange(12 * nN)
    for r, (c, cl) in enumerate(conds):
        a1, a2 = ax[2 * r, 0], ax[2 * r + 1, 0]
        for m, mode in enumerate(modes):
            A = _S(res, "retrained", c, "r2_unseen")[m]                                    # (12, nodes)
            D = np.asarray(res["seed_summary"]["node_diff"]["retrained"][c]["r2_unseen"]["mean"], float)[m]          # (modes, 12, nodes-1) -> (12, nodes-1)
            a1.plot(xs, A.reshape(-1), color=colors[mode], lw=1.3, marker="o", ms=2.5, label=MODE_LABEL[mode])
            dl = np.concatenate([np.full((12, 1), np.nan), D], axis=1).reshape(-1)
            a2.bar(xs + (m - 1) * 0.27, np.nan_to_num(dl), width=0.27, color=colors[mode])
            dump["entries"]["fig3_line_r2_unseen|%s|%s" % (c, mode)] = A.reshape(-1).tolist()
            dump["entries"]["fig3_delta_r2_unseen|%s|%s" % (c, mode)] = dl.tolist()
        for k in range(12):
            for a in (a1, a2):
                a.axvline(k * nN - .5, color="#d9d8d4", lw=.8)
            a1.text(k * nN + nN / 2 - .5, 1.02, "k=%d" % (k + 1), ha="center", fontsize=7.5, color=INK2)
        a1.set_ylabel("R2 (unseen sizes)")
        a1.set_title("%s: node sequence per step (h0, h1..h6, out), probe refitted per cell" % cl, fontsize=9.5, loc="left", pad=14)
        a1.set_ylim(min(-0.1, float(np.nanmin(_S(res, "retrained", c, "r2_unseen"))) - .05), 1.05)
        a2.set_ylabel("change of R2 from the previous node")
        a2.axhline(0, color=INK2, lw=.6)
        a1.legend(fontsize=8, loc="lower right", frameon=False)
    ax[-1, 0].set_xticks(xs)
    ax[-1, 0].set_xticklabels(list(nodes) * 12, fontsize=6, rotation=90)
    f = out / "fig3_unrolled_node_line.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    files.append(f.name)

    # (4) patch maps over the cloth image
    sm = res.get("spatial_maps") or {}
    for run, d in sm.items():
        fd = (frames_dirs or {}).get(run)
        if fd is None or not Path(fd).exists():
            continue
        fr = np.load(fd)["frames"]                                                         # (n,13,px,px,3)
        norm = TwoSlopeNorm(0, np.log(.26), np.log(2.5))
        n = len(d["episodes"])
        for ei in range(n):
            ep = d["episodes"][ei]
            fig, ax = plt.subplots(4, 12, figsize=(17, 6.3), squeeze=False, layout="constrained")
            rowsrc = [("real frame", None), ("encoder_real", "encoder_real"), ("teacher_forced", "teacher_forced"), ("open_loop", "open_loop")]
            for ri, (lab, src) in enumerate(rowsrc):
                for k in range(12):
                    a = ax[ri, k]
                    a.set_xticks([])
                    a.set_yticks([])
                    for s in a.spines.values():
                        s.set_visible(False)
                    img = fr[ei, k + 1]
                    a.imshow(img)
                    if src is not None:
                        mp = np.asarray(d["sources"][src][ei][k], float)
                        px = img.shape[0]
                        im = a.imshow(mp, cmap=DIV, norm=norm, alpha=.62, extent=(0, px, px, 0), interpolation="nearest")
                    if ri == 0:
                        a.set_title("k=%d" % (k + 1), fontsize=8)
                    if k == 0:
                        a.set_ylabel(lab, fontsize=8)
            cb = fig.colorbar(im, ax=ax, shrink=.6, pad=.01)
            tk = [.26, .4, .6, 1, 1.6, 2.5]
            cb.set_ticks(np.log(tk))
            cb.set_ticklabels([str(x) for x in tk])
            cb.outline.set_visible(False)
            cb.set_label("patch readout, area ratio (1 = ind)")
            fig.suptitle("%s, level %s (true area ratio %.2f), episode rank %d: out-node patch maps (fixed probe fitted on real encoder tokens). Real frame at step k on top." % (run, ep["level"], np.exp(ep["nominal_log_area"]), ep["rank_in_level"]), fontsize=9.5, x=.01, ha="left")
            f = out / ("fig4_patchmap_%s_%s_r%d.png" % (run.replace("exp002_", ""), ep["level"], ep["rank_in_level"]))
            fig.savefig(f, dpi=110)
            plt.close(fig)
            files.append(f.name)
            dump["entries"]["fig4_patch_mean|%s|%s|r%d" % (run, ep["level"], ep["rank_in_level"])] = {s: np.asarray(d["sources"][s][ei], float).mean((-1, -2)).tolist() for s in d["sources"]}

    # (5) level x step heatmaps (006 figure format), out node, mean over training seeds
    true = np.exp(np.asarray(ax_["level_true_log_area"], float))
    order = np.argsort(-true)
    yt = ["%s (true %.2f)" % (levels[i], true[i]) for i in order]
    on = nodes.index("out")
    for kind, note in (("transfer", "fixed ruler: probe fitted on real encoder tokens"), ("retrained", "probe refitted at every step")):
        fig, ax = plt.subplots(len(conds), 3, figsize=(16, 4.1 * len(conds)), squeeze=False, layout="constrained", sharey=True)
        norm = TwoSlopeNorm(0, np.log(.26), np.log(2.5))
        for r, (c, cl) in enumerate(conds):
            L = np.asarray(res["seed_summary"][kind][c]["level_mean_pred"]["mean"], float)   # (modes, 12, nodes, 9)
            node_i = 0 if kind == "transfer" else on
            for m, mode in enumerate(["teacher_forced", "open_loop", "open_loop_proprio_reset"]):
                mi = modes.index(mode)
                A = np.exp(L[mi, :, node_i, :])                                           # (12, 9) area ratio
                M = A.T[order]
                im = heat(ax[r, m], np.log(M), DIV, norm, "%.2f", steps, yt, text_vals=M)
                ax[r, m].set_title("%s: %s" % (cl, MODE_LABEL[mode]), fontsize=9.5, loc="left")
                if r == len(conds) - 1:
                    ax[r, m].set_xlabel("step k")
                dump["entries"]["fig5_level_x_step_%s|%s|%s" % (kind, c, mode)] = M.tolist()
        cb = fig.colorbar(im, ax=ax, shrink=.7, pad=.01)
        tk = [.26, .4, .6, 1, 1.6, 2.5]
        cb.set_ticks(np.log(tk))
        cb.set_ticklabels([str(x) for x in tk])
        cb.outline.set_visible(False)
        cb.set_label("read-out area ratio (1 = ind)")
        fig.suptitle("Read-out cloth size by true level and step, out node (%s). Mean over training seeds; exp of mean log-prediction." % note, fontsize=10.5, x=.01, ha="left")
        f = out / ("fig5_size_level_x_step_%s.png" % kind)
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f.name)
    with open(out / "plotted_values_022.json", "w", encoding="utf-8") as f_out:
        json.dump(dump, f_out)
    return files
