"""CPU selftest of experiment 035 (U2: U1 + N_V 16 + v self-attention): no thread0, no real data, no GPU. Run: run.py --selftest"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

EXPECTED = {"action_injection": "adaln_zero", "num_v_tokens": 16, "num_k_tokens": 8, "v_self_attention_layers": 1,
            "damping": False, "proprio": False}


def main() -> int:
    from lehami.pusht_selftest import upgrade_selftest

    return upgrade_selftest(HERE, EXPECTED)


if __name__ == "__main__":
    raise SystemExit(main())
