"""Generate publication-style figures in figures/ from results/*.json."""
from __future__ import annotations

import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.reproduce import common as rc

OUT = rc.FIGURES_DIR
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
BLUE, ORANGE, GREY, GREEN = "#2b6cb0", "#dd6b20", "#718096", "#2f855a"


def load(name: str):
    p = rc.RESULTS_DIR / name
    return json.load(p.open(encoding="utf-8")) if p.exists() else None


def ms(runs, key: str):
    v = np.array([r[key] for r in runs if np.isfinite(r.get(key, np.nan))]) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def axis_break(ax) -> None:
    kw = dict(transform=ax.transAxes, clip_on=False, color="black", lw=0.9, zorder=10)
    dx, dy = 0.008, 0.014
    ax.plot((-dx, +dx), (-dy, +dy), **kw)
    ax.plot((-dx, +dx), (-dy + 0.022, +dy + 0.022), **kw)


def fig_baselines() -> None:
    d = load("exp2_baselines.json")
    if not d:
        return
    prop = None
    for p in glob.glob(str(rc.RESULTS_DIR / "exp1_full.json")):
        prop = json.load(open(p, encoding="utf-8"))["runs"]
    names, f1m, f1s, apm, aps = [], [], [], [], []
    for k, v in d["runs"].items():
        names.append(k)
        m, s = ms(v, "f1")
        f1m.append(m)
        f1s.append(s)
        m, s = ms(v, "auprc")
        apm.append(m)
        aps.append(s)
    if prop:
        names.append("GraphINR-IDS")
        m, s = ms(prop, "f1")
        f1m.append(m)
        f1s.append(s)
        m, s = ms(prop, "auprc")
        apm.append(m)
        aps.append(s)

    order = np.argsort(f1m)
    names = [names[i] for i in order]
    f1m, f1s = np.array(f1m)[order], np.array(f1s)[order]
    apm, aps = np.array(apm)[order], np.array(aps)[order]
    colors = [BLUE if n == "GraphINR-IDS" else GREY for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    y = np.arange(len(names))
    for a, mean, sd, lab in ((ax[0], f1m, f1s, "F1-score"), (ax[1], apm, aps, "AUPRC")):
        a.barh(y, mean, xerr=sd, color=colors, height=0.7, error_kw=dict(lw=0.8))
        lo = max(0.0, float(np.min(mean - sd)) - 2.0)
        a.set_xlim(lo, 100.6)
        a.set_xlabel(f"{lab} (%)")
        a.set_title(f"{lab} (axis starts at {lo:.0f}%)")
    ax[0].set_yticks(y, names)
    fig.suptitle("One-class detectors on UNSW-NB15, identical split and calibration", y=1.01)
    fig.savefig(OUT / "rev_fig1_baselines.png")
    plt.close(fig)
    print("wrote rev_fig1_baselines.png")


def fig_ablation() -> None:
    cfgs = {}
    for p in sorted(glob.glob(str(rc.RESULTS_DIR / "exp1_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        cfgs[d["config"]] = d["runs"]
    if "full" not in cfgs:
        return
    label = {"full": "Full", "no_gcm": "w/o GCM", "no_hfd": "w/o HFD", "no_gcm_no_hfd": "backbone only"}
    metrics = ["f1", "recall", "auroc", "auprc"]
    names = [k for k in ("full", "no_gcm", "no_hfd", "no_gcm_no_hfd") if k in cfgs]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.2
    x = np.arange(len(metrics))
    for i, k in enumerate(names):
        m = [ms(cfgs[k], mm)[0] for mm in metrics]
        s = [ms(cfgs[k], mm)[1] for mm in metrics]
        ax.bar(x + (i - (len(names) - 1) / 2) * w, m, w, yerr=s, label=label.get(k, k), error_kw=dict(lw=0.8))
    ax.set_xticks(x, ["F1", "Recall", "AUROC", "AUPRC"])
    ax.set_ylabel("%")
    lo = min(min(ms(cfgs[k], mm)[0] for mm in metrics) for k in names)
    ax.set_ylim(max(0, lo - 4), 100.4)
    ax.legend(ncol=len(names), frameon=False, loc="lower center")
    ax.set_title("Component ablation (bars: mean, whiskers: SD)")
    fig.savefig(OUT / "rev_fig2_ablation.png")
    plt.close(fig)
    print("wrote rev_fig2_ablation.png")


def fig_per_family() -> None:
    d = load("exp1_full.json")
    if not d:
        return
    runs = d["runs"]
    fams = sorted(runs[0]["per_family"], key=lambda f: -np.mean([r["per_family"][f]["tpr"] for r in runs]))
    m = [np.mean([r["per_family"][f]["tpr"] for r in runs]) * 100 for f in fams]
    s = [np.std([r["per_family"][f]["tpr"] for r in runs], ddof=1) * 100 if len(runs) > 1 else 0.0 for f in fams]
    n = [int(np.mean([r["per_family"][f]["total"] for r in runs])) for f in fams]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(fams))
    ax.bar(x, m, yerr=s, color=BLUE, error_kw=dict(lw=0.8))
    ax.set_xticks(x, [f"{f}\nn≈{c}" for f, c in zip(fams, n)], fontsize=7)
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(0, 104)
    agg_rec = np.mean([r["recall"] for r in runs]) * 100
    ax.axhline(agg_rec, ls="--", color=ORANGE, lw=1, label=f"aggregate recall {agg_rec:.1f}%")
    ax.legend(frameon=False)
    ax.set_title("Per-family detection; every family is unseen during training")
    fig.savefig(OUT / "rev_fig3_per_family.png")
    plt.close(fig)
    print("wrote rev_fig3_per_family.png")


def fig_continuity() -> None:
    d = load("exp4_continuity.json")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6))

    c1 = d.get("C1_window_sensitivity")
    if c1:
        L = sorted(c1, key=int)
        m = [np.mean([r["f1"] for r in c1[k]]) * 100 for k in L]
        s = [np.std([r["f1"] for r in c1[k]], ddof=1) * 100 if len(c1[k]) > 1 else 0.0 for k in L]
        ax[0].errorbar(range(len(L)), m, yerr=s, marker="o", color=ORANGE, capsize=3, label="windowed detector")
        full = load("exp1_full.json")
        if full:
            gm, gs = ms(full["runs"], "f1")
            ax[0].axhline(gm, color=BLUE, lw=1.4, label="GraphINR-IDS (no window)")
            ax[0].fill_between([-0.3, len(L) - 0.7], gm - gs, gm + gs, color=BLUE, alpha=0.15)
        ax[0].set_xticks(range(len(L)), L)
        ax[0].set_xlabel("window length (flows)")
        ax[0].set_ylabel("F1-score (%)")
        ax[0].set_title("Sensitivity to the window hyperparameter")
        ax[0].legend(frameon=False, loc="lower right")

    c2 = d.get("C2_sampling_rate")
    if c2:
        rates = sorted(c2["graphinr"], key=float, reverse=True)
        for k, col, lab in (("graphinr", BLUE, "GraphINR-IDS"), ("windowed", ORANGE, "windowed detector")):
            m = [np.mean([r["f1"] for r in c2[k][x]]) * 100 for x in rates]
            s = [np.std([r["f1"] for r in c2[k][x]], ddof=1) * 100 if len(c2[k][x]) > 1 else 0.0 for x in rates]
            ax[1].errorbar(range(len(rates)), m, yerr=s, marker="o", color=col, capsize=3, label=lab)
        ax[1].set_xticks(range(len(rates)), [f"{float(x)*100:.0f}%" for x in rates])
        ax[1].set_xlabel("fraction of the test stream retained")
        ax[1].set_ylabel("F1-score (%)")
        ax[1].set_title("Sensitivity to test-time sampling rate")
        ax[1].legend(frameon=False, loc="lower left")

    for a in ax:
        axis_break(a)
    fig.tight_layout()
    fig.savefig(OUT / "rev_fig4_continuity.png")
    plt.close(fig)
    print("wrote rev_fig4_continuity.png")


def fig_timestamp() -> None:
    d = load("exp4_continuity.json")
    if not d or "C3_timestamp_degradation" not in d:
        return
    c3 = d["C3_timestamp_degradation"]
    order = [
        k for k in (
            "exact", "jitter_1s", "jitter_10s", "jitter_60s",
            "quantised_1s", "quantised_60s", "quantised_600s", "missing_midpoint", "shuffled",
        ) if k in c3
    ]
    pretty = {
        "exact": "exact", "jitter_1s": "jitter 1 s", "jitter_10s": "jitter 10 s", "jitter_60s": "jitter 60 s",
        "quantised_1s": "quantised 1 s", "quantised_60s": "quantised 60 s", "quantised_600s": "quantised 600 s",
        "missing_midpoint": "timestamp missing", "shuffled": "timestamps shuffled",
    }
    m = [np.mean([r["f1"] for r in c3[k]]) * 100 for k in order]
    s = [np.std([r["f1"] for r in c3[k]], ddof=1) * 100 if len(c3[k]) > 1 else 0.0 for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(range(len(order)), m, yerr=s, color=[BLUE] + [GREY] * (len(order) - 1), error_kw=dict(lw=0.8))
    ax.set_xticks(range(len(order)), [pretty[k] for k in order], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("F1-score (%)")
    ax.set_ylim(min(m) - 4, 100.5)
    axis_break(ax)
    ax.set_title("Detection under a degraded time coordinate (same trained model)")
    fig.savefig(OUT / "rev_fig5_timestamp.png")
    plt.close(fig)
    print("wrote rev_fig5_timestamp.png")


def fig_robustness() -> None:
    d = load("exp7_robustness.json")
    if not d:
        return
    runs, grid = d["runs"], d["grid"]
    conds = list(grid)
    M = np.zeros((len(conds), 4))
    for i, c in enumerate(conds):
        for j in range(4):
            M[i, j] = np.mean([r["conditions"][c][j]["fpr_benign_perturbed"] for r in runs]) * 100
    base = np.mean([r["baseline"]["fpr"] for r in runs]) * 100

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    im = ax.imshow(M, cmap="OrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(4), ["level 1", "level 2", "level 3", "level 4"])
    ax.set_yticks(range(len(conds)), [c.replace("_", " ") for c in conds])
    for i in range(len(conds)):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="black" if M[i, j] < M.max() * 0.6 else "white")
    fig.colorbar(im, ax=ax, label="false-positive rate (%)")
    ax.set_title(f"False alarms under perturbed conditions (unperturbed: {base:.2f}%)")
    fig.savefig(OUT / "rev_fig6_robustness.png")
    plt.close(fig)
    print("wrote rev_fig6_robustness.png")


def fig_encryption() -> None:
    d = load("exp10_encryption.json")
    if not d:
        return
    tiers = [t for t in ("A_ip_and_timing_only", "AB_tls_over_tcp", "ABC_published_set") if t in d["graphinr"]]
    lab = {
        "A_ip_and_timing_only": "Tier A\n24 feat.\n(QUIC / tunnelled)",
        "AB_tls_over_tcp": "Tier A+B\n31 feat.\n(TLS over TCP)",
        "ABC_published_set": "Tier A+B+C\n36 feat.\n(benchmark set)",
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(tiers))
    for off, key, col, name in (
        (-0.2, "f1", BLUE, "F1"),
        (0.0, "auroc", GREEN, "AUROC"),
        (0.2, "recall", ORANGE, "Recall"),
    ):
        m = [ms(d["graphinr"][t], key)[0] for t in tiers]
        s = [ms(d["graphinr"][t], key)[1] for t in tiers]
        ax.bar(x + off, m, 0.2, yerr=s, color=col, label=name, error_kw=dict(lw=0.8))
    ax.set_xticks(x, [lab[t] for t in tiers], fontsize=8)
    ax.set_ylabel("%")
    ax.set_ylim(min(min(ms(d["graphinr"][t], "recall")[0] for t in tiers) - 6, 90), 100.4)
    ax.legend(frameon=False, ncol=3, loc="lower center")
    ax.set_title("Detection when only encryption-observable features are available")
    axis_break(ax)
    fig.savefig(OUT / "rev_fig7_encryption.png")
    plt.close(fig)
    print("wrote rev_fig7_encryption.png")


def main(which: list[str] | None = None) -> None:
    targets = which or ["all"]
    todo = {
        "baselines": fig_baselines,
        "ablation": fig_ablation,
        "family": fig_per_family,
        "continuity": fig_continuity,
        "timestamp": fig_timestamp,
        "robustness": fig_robustness,
        "encryption": fig_encryption,
    }
    for k, fn in todo.items():
        if "all" in targets or k in targets:
            try:
                fn()
            except Exception as exc:
                print(f"[skip] {k}: {exc}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
