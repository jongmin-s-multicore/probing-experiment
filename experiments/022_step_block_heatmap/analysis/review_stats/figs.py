from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, NODES, arr


def main() -> None:
    OL, TF = 0, 1
    T = 4.302653
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for ci, cond in enumerate(CONDS):
        a = arr("retrained", cond, "r2_unseen")
        for j, (mi, mn) in enumerate(((OL, "OL"), (TF, "TF"))):
            m = a[:, mi].mean(0)
            im = ax[ci, j].imshow(m, aspect="auto", vmin=0, vmax=1, cmap="viridis", origin="lower")
            ax[ci, j].set_title(f"{cond} {mn} retrained unseen R2 (seed mean)")
            ax[ci, j].set_xticks(range(8))
            ax[ci, j].set_xticklabels(NODES)
            ax[ci, j].set_yticks(range(12))
            ax[ci, j].set_yticklabels(range(1, 13))
            plt.colorbar(im, ax=ax[ci, j])
            for k in range(12):
                for n in range(8):
                    ax[ci, j].text(n, k, f"{m[k, n]:.2f}"[1:] if m[k, n] < 1 else "1", ha="center", va="center", fontsize=5, color="w")
        for j, (mi, mn) in enumerate(((OL, "OL"), (TF, "TF"))):
            s = a[:, mi].std(0, ddof=1)
            im = ax[ci, 2 + j].imshow(s, aspect="auto", cmap="magma", origin="lower", vmin=0, vmax=0.09)
            ax[ci, 2 + j].set_title(f"{cond} {mn} train-seed SD (n=3)")
            ax[ci, 2 + j].set_xticks(range(8))
            ax[ci, 2 + j].set_xticklabels(NODES)
            ax[ci, 2 + j].set_yticks(range(12))
            ax[ci, 2 + j].set_yticklabels(range(1, 13))
            plt.colorbar(im, ax=ax[ci, 2 + j])
    fig.tight_layout()
    fig.savefig(HERE / "fig1_heat_mean_sd.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for ci, cond in enumerate(CONDS):
        a = arr("retrained", cond, "r2_unseen")[:, OL]
        for s in range(3):
            x, y = [], []
            for k in range(12):
                for n in range(7):
                    x.append(6 * k + n)
                    y.append(a[s, k, n])
            ax[ci].plot(x, y, lw=0.8, label=f"seed {s}")
        ax[ci].set_title(f"{cond} OL retrained unseen R2 vs 6(k-1)+n (h0..h6)", fontsize=9)
        ax[ci].set_xlabel("cumulative blocks")
        ax[ci].legend()
    fig.tight_layout()
    fig.savefig(HERE / "fig2_ol_cumulative_depth.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for ci, cond in enumerate(CONDS):
        for j, (mi, mn) in enumerate(((OL, "OL"), (TF, "TF"))):
            for probe, col in (("retrained", "C0"), ("fixed_ruler", "C1"), ("transfer", "C2")):
                a = arr(probe, cond, "r2_unseen")
                ni = 0 if probe == "transfer" else 7
                v = a[:, mi, :, ni]
                ax[ci, j].plot(range(1, 13), v.mean(0), color=col, label=probe)
                ax[ci, j].fill_between(range(1, 13), v.min(0), v.max(0), color=col, alpha=0.2)
            ax[ci, j].set_title(f"{cond} {mn} out node unseen R2 (band=min-max of 3 seeds)")
            ax[ci, j].set_ylim(-0.05, 1)
            ax[ci, j].legend()
            ax[ci, j].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_probe_kinds_out.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for ci, cond in enumerate(CONDS):
        for j, probe in enumerate(("retrained", "fixed_ruler", "transfer")):
            ni = 0 if probe == "transfer" else 7
            for role, col in (("unseen", "C0"), ("trained", "C3")):
                a = arr(probe, cond, "r2_" + role)
                d = a[:, OL, :, ni] - a[:, TF, :, ni]
                m = d.mean(0)
                h = T * d.std(0, ddof=1) / np.sqrt(3)
                ax[ci, j].errorbar(np.arange(1, 13) + (0.1 if role == "trained" else 0), m, yerr=h, color=col, capsize=2, label=role)
                for s in range(3):
                    ax[ci, j].plot(np.arange(1, 13), d[s], ".", color=col, alpha=0.35, ms=4)
            ax[ci, j].axhline(0, c="k", lw=0.5)
            ax[ci, j].set_title(f"{cond} {probe}: OL-TF at out (mean, t95 df=2, dots=seeds)", fontsize=9)
            ax[ci, j].legend()
    fig.tight_layout()
    fig.savefig(HERE / "fig4_ol_minus_tf.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    names, vals = [], []
    for cond in CONDS:
        a = arr("retrained", cond, "r2_unseen")
        for mi, mn in ((TF, "TF"), (OL, "OL")):
            sd = np.median(a[:, mi].std(0, ddof=1))
            w = np.abs((a[:, mi, :, 7] - a[:, mi, :, 0]).mean(0)).mean()
            b = np.abs(a[:, mi, 11, 7] - a[:, mi, 0, 7]).mean()
            names.append(f"{cond[:6]} {mn}")
            vals.append((sd, w, b))
    v = np.array(vals)
    x = np.arange(len(names))
    for i, lab in enumerate(("median train-seed SD", "mean|out-h0| over steps", "|step12-step1| at out")):
        ax.bar(x + (i - 1) * 0.27, v[:, i], 0.27, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("retrained unseen R2: noise vs within-step vs across-step scales")
    fig.tight_layout()
    fig.savefig(HERE / "fig5_scales.png", dpi=110)
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
