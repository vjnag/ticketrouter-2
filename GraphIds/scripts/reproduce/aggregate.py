"""Consolidate GraphINR-IDS experiment outputs into results/summary_tables.{json,md}."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from scripts.reproduce import common as rc

R = rc.RESULTS_DIR
PCT = ["accuracy", "precision", "recall", "f1", "auroc", "auprc", "fpr"]


def load(name: str):
    p = R / name
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def agg(runs: List[Dict], keys=PCT) -> Dict:
    o = {}
    for k in keys:
        v = np.array([r[k] for r in runs if k in r and r[k] is not None], dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        o[k] = {
            "mean": float(v.mean() * 100),
            "sd": float(v.std(ddof=1) * 100) if len(v) > 1 else 0.0,
            "n": int(len(v)),
        }
    return o


def fmt(a: Dict, k: str, dp: int = 2) -> str:
    if k not in a:
        return "--"
    m, s = a[k]["mean"], a[k]["sd"]
    return f"{m:.{dp}f} ± {s:.{dp}f}" if a[k]["n"] > 1 else f"{m:.{dp}f}"


def paired_test(a: List[float], b: List[float]) -> Dict:
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    d = a_arr - b_arr
    out = {
        "n_pairs": int(len(d)),
        "mean_diff_pp": float(d.mean() * 100),
        "sd_diff_pp": float(d.std(ddof=1) * 100) if len(d) > 1 else 0.0,
    }
    if len(d) > 1 and d.std(ddof=1) > 0:
        from scipy import stats

        out["cohens_dz"] = float(d.mean() / d.std(ddof=1))
        t, p = stats.ttest_rel(a_arr, b_arr)
        out["paired_t"] = float(t)
        out["p_value_t"] = float(p)
        if len(d) >= 5:
            try:
                _, pw = stats.wilcoxon(a_arr, b_arr)
                out["wilcoxon_p"] = float(pw)
            except Exception:
                pass
    return out


def main() -> None:
    md = [
        "# GraphINR-IDS Reproduction Summary",
        "",
        "All metrics are percentages (`mean ± SD` across independent seeds).",
        "",
    ]
    S: Dict = {}

    cfgs = {}
    for p in sorted(glob.glob(str(R / "exp1_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        cfgs[d["config"]] = d["runs"]
    if cfgs:
        S["exp1"] = {k: agg(v) for k, v in cfgs.items()}
        md += [
            "## Protocol I: UNSW-NB15 Ablation",
            "",
            "| Configuration | Acc. | Prec. | Recall | F1 | AUROC | AUPRC | FPR | Runs |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k, a in S["exp1"].items():
            n = a.get("f1", {}).get("n", 0)
            md.append(f"| {k} | " + " | ".join(fmt(a, m) for m in PCT) + f" | {n} |")
        md.append("")

        if "full" in cfgs:
            S["exp1_paired_vs_full"] = {}
            base = {r["seed"]: r for r in cfgs["full"]}
            for k, v in cfgs.items():
                if k == "full":
                    continue
                other = {r["seed"]: r for r in v}
                shared = sorted(set(base) & set(other))
                if len(shared) < 2:
                    continue
                S["exp1_paired_vs_full"][k] = {
                    m: paired_test([base[s][m] for s in shared], [other[s][m] for s in shared])
                    for m in ("f1", "recall", "auroc", "auprc")
                }

            fam: Dict[str, List[float]] = {}
            tot: Dict[str, int] = {}
            for r in cfgs["full"]:
                for f, v in r.get("per_family", {}).items():
                    fam.setdefault(f, []).append(v["tpr"])
                    tot[f] = v["total"]
            S["exp1_per_family"] = {
                f: {
                    "tpr_mean": float(np.mean(v) * 100),
                    "tpr_sd": float(np.std(v, ddof=1) * 100) if len(v) > 1 else 0.0,
                    "n_flows_last_seed": tot[f],
                }
                for f, v in fam.items()
            }
            md += ["### Per-family detection rate (full model)", "", "| Attack family | Flows | TPR |", "|---|---|---|"]
            for f, v in sorted(S["exp1_per_family"].items(), key=lambda kv: -kv[1]["tpr_mean"]):
                md.append(f"| {f} | {v['n_flows_last_seed']} | {v['tpr_mean']:.2f} ± {v['tpr_sd']:.2f} |")
            md.append("")

    d = load("exp2_baselines.json")
    if d:
        S["exp2"] = {k: agg(v) for k, v in d["runs"].items()}
        md += [
            "## Protocol I: 11 One-Class Baselines",
            "",
            "| Method | Acc. | Prec. | Recall | F1 | AUROC | AUPRC | FPR | Runs |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k, a in sorted(S["exp2"].items(), key=lambda kv: kv[1].get("f1", {}).get("mean", 0)):
            n = a.get("f1", {}).get("n", 0)
            md.append(f"| {k} | " + " | ".join(fmt(a, m) for m in PCT) + f" | {n} |")
        md.append("")

    for tag, title in (
        ("unsw_chrono", "Protocol II: UNSW-NB15 cross-session (+26 days)"),
        ("cic_chrono", "Protocol III: CIC-IDS2017 cross-day (Monday -> Tue-Fri)"),
    ):
        d = load(f"exp3_{tag}.json")
        if not d:
            continue
        S[f"exp3_{tag}"] = {
            "split": d.get("split", {}),
            "GraphINR-IDS": agg(d["graphinr"]),
            **{k: agg(v) for k, v in d.get("baselines", {}).items()},
        }
        md += [
            f"## {title}",
            "",
            "| Method | Acc. | Prec. | Recall | F1 | AUROC | AUPRC | FPR |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, a in S[f"exp3_{tag}"].items():
            if k != "split":
                md.append(f"| {k} | " + " | ".join(fmt(a, m) for m in PCT) + " |")
        md.append("")

    d = load("exp10_encryption.json")
    if d:
        S["exp10"] = {
            "tier_sizes": d["tier_sizes"],
            "graphinr": {k: agg(v) for k, v in d["graphinr"].items()},
        }
        md += [
            "## Encryption Observability Tiers",
            "",
            "| Tier | Features | Acc. | Prec. | Recall | F1 | AUROC | FPR |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, a in S["exp10"]["graphinr"].items():
            md.append(
                f"| {k} | {d['tier_sizes'][k]} | "
                + " | ".join(fmt(a, m) for m in ("accuracy", "precision", "recall", "f1", "auroc", "fpr"))
                + " |"
            )
        md.append("")

    d = load("exp11_recalibration.json")
    if d:
        S["exp11"] = {k: agg(v, keys=["recall", "f1", "auroc", "fpr"]) for k, v in d["graphinr"].items()}
        md += [
            "## Protocol II Drift & Label-Free Recalibration",
            "",
            "| Policy | Recall | F1 | AUROC | FPR |",
            "|---|---|---|---|---|",
        ]
        for k, a in S["exp11"].items():
            md.append(f"| {k} | " + " | ".join(fmt(a, m) for m in ("recall", "f1", "auroc", "fpr")) + " |")
        md.append("")

    d = load("exp5_identity.json")
    if d:
        runs = d["runs"]
        S["exp5"] = {
            "attack_over_benign_residual_ratio": [r["I1"]["attack_over_benign_ratio"] for r in runs],
            "mean_abs_jacobian_diag": [r["I2"]["mean_abs_diag"] for r in runs],
            "mean_abs_jacobian_offdiag_row_sum": [r["I2"]["mean_abs_offdiag_row_sum"] for r in runs],
            "coord_swap_error_multiplier": [r["I3"]["relative_increase"] for r in runs],
            "masked_recovery_improvement_over_identity": [r["I4"]["0.5"]["improvement_over_identity"] for r in runs],
            "median_per_feature_R2": [r["I5"]["median_per_feature_R2"] for r in runs],
        }
        md += ["## Identity-Mapping Diagnostics", "", "| Quantity | Measured | Identity Map |", "|---|---|---|"]
        refs = {
            "attack_over_benign_residual_ratio": "1.0",
            "mean_abs_jacobian_diag": "1.0",
            "mean_abs_jacobian_offdiag_row_sum": "0.0",
            "coord_swap_error_multiplier": "1.0",
            "masked_recovery_improvement_over_identity": "0.0",
            "median_per_feature_R2": "1.0",
        }
        for k, v in S["exp5"].items():
            md.append(f"| {k} | {np.mean(v):.4f} | {refs.get(k, '--')} |")
        md.append("")

    rc.save_json(S, R / "summary_tables.json")
    out_md = Path(R / "summary_tables.md")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[SAVE] {out_md}")


if __name__ == "__main__":
    main()
