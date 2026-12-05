from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from load import CONDS, EXP_ROOT, R, arr


def main() -> None:
    np.set_printoptions(precision=4, suppress=True, linewidth=220)
    OL, TF, RS = 0, 1, 2
    print("== S6 proprio reset: RST-OL")
    for probe in ("retrained", "fixed_ruler", "transfer"):
        for cond in CONDS:
            for key in ("r2_unseen", "r2_trained", "mae_unseen"):
                a = arr(probe, cond, key)
                d = a[:, RS] - a[:, OL]
                sdseed = a[:, OL].std(0, ddof=1)
                print(probe, cond, key, "max|d| %.4f  mean|d| %.5f  max|d|/seedSD(OL cell) %.2f ; median|d| %.5f ; d>0 frac %.2f; max in step %s" % (
                    np.abs(d).max(), np.abs(d).mean(), (np.abs(d).mean(0) / (sdseed + 1e-9)).max(), np.median(np.abs(d)), (d > 0).mean(), np.unravel_index(np.abs(d).argmax(), d.shape)))
    md = R["seed_summary"]["mode_diff"]["retrained"]["single_ind"]
    print(list(md.keys()))
    mine = (arr("retrained", "single_ind", "r2_unseen")[:, OL] - arr("retrained", "single_ind", "r2_unseen")[:, TF]).mean(0)
    rep = np.array(md["open_loop_minus_teacher_forced"]["r2_unseen"]["mean"], float)
    print("mode_diff recompute max abs diff", np.abs(mine - rep).max())
    print("== S7 check 4")
    with open(EXP_ROOT / "006_size_readout_reanalysis" / "results.json", encoding="utf-8") as f:
        r6 = json.load(f)
    mx = 0.0
    rows = []
    for cond in CONDS:
        for s in range(3):
            run = f"exp002_{cond}_s{s}"
            F = r6["F"]["runs"][run]
            for probe in ("transfer", "retrained"):
                for mn, mi in (("open_loop", OL), ("teacher_forced", TF)):
                    for role in ("unseen", "trained", "all"):
                        a006 = np.array(F[probe][mn]["r2"][role], float)
                        ni = 0 if probe == "transfer" else 7
                        a022 = np.array(R["cells"][probe][run]["r2_" + role], float)[mi, :, ni]
                        d = np.abs(a006 - a022).max()
                        rows.append((cond, s, probe, mn, role, d))
                        if role == "unseen":
                            mx = max(mx, float(d))
    print("max |022-006| unseen (check4 scope)", mx, "; all roles max", max(r[-1] for r in rows), "; n unseen comps", sum(1 for r in rows if r[4] == "unseen"))
    print("reported", R["check4_reproduce_006"]["max_abs_diff"], R["check4_reproduce_006"]["n_comparisons"])
    m = 0.0
    for cond in CONDS:
        for s in range(3):
            run = f"exp002_{cond}_s{s}"
            F = r6["F"]["runs"][run]
            for probe in ("transfer", "retrained"):
                for mn, mi in (("open_loop", OL), ("teacher_forced", TF)):
                    a006 = np.array(F[probe][mn]["mae"]["unseen"], float)
                    ni = 0 if probe == "transfer" else 7
                    m = max(m, float(np.abs(a006 - np.array(R["cells"][probe][run]["mae_unseen"], float)[mi, :, ni]).max()))
    print("mae unseen max diff", m)
    with open(EXP_ROOT / "004_depth_truncation" / "results.json", encoding="utf-8") as f:
        s4 = json.load(f)
    print(json.dumps(s4["summary"])[:1500])


if __name__ == "__main__":
    main()
