"""Convenience entry point to reproduce all GraphINR-IDS paper experiments in Colab or locally.

Examples:
  python -m scripts.reproduce.run_all --exp 1 5 6 10
  python -m scripts.reproduce.run_all --quick --exp 1 2 10 11
  python -m scripts.reproduce.run_all
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", type=int, default=list(range(1, 13)), help="experiment numbers (1..12)")
    ap.add_argument("--quick", action="store_true", help="reduced seeds (1 seed) and 20 epochs for fast verification")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    os.environ["GRAPHINR_DEVICE"] = args.device
    if args.quick:
        os.environ.setdefault("GRAPHINR_EPOCHS", "20")
        for var in (
            "GRAPHINR_EXP1_SEEDS",
            "GRAPHINR_EXP2_SEEDS",
            "GRAPHINR_EXP4_SEEDS",
            "GRAPHINR_EXP5_SEEDS",
            "GRAPHINR_EXP6_SEEDS",
            "GRAPHINR_EXP7_SEEDS",
            "GRAPHINR_EXP8_SEEDS",
            "GRAPHINR_EXP10_SEEDS",
            "GRAPHINR_EXP11_SEEDS",
            "GRAPHINR_EXP3_P2_SEEDS",
        ):
            os.environ.setdefault(var, "0")
        os.environ.setdefault("GRAPHINR_MAX_SCALE_NODES", "100000")

    from scripts.reproduce import (
        aggregate,
        exp1_main,
        exp2_baselines,
        exp3_generalisation,
        exp4_continuity,
        exp5_identity,
        exp6_topology,
        exp7_robustness,
        exp8_scoring,
        exp9_complexity,
        exp10_encryption,
        exp11_recalibration,
        exp12_bootstrap,
        figures,
    )

    runners = {
        1: exp1_main.main,
        2: exp2_baselines.main,
        3: exp3_generalisation.main,
        4: exp4_continuity.main,
        5: exp5_identity.main,
        6: exp6_topology.main,
        7: exp7_robustness.main,
        8: exp8_scoring.main,
        9: exp9_complexity.main,
        10: exp10_encryption.main,
        11: exp11_recalibration.main,
        12: exp12_bootstrap.main,
    }
    for num in args.exp:
        print(f"\n==================== EXP {num} ====================")
        runners[num]()

    aggregate.main()
    if not args.skip_figures:
        figures.main()


if __name__ == "__main__":
    main()
