"""Experiment 5: identity-mapping diagnostics (Table 12)."""
from __future__ import annotations

import os

import numpy as np
import torch

from scripts.reproduce import common as rc

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP5_SEEDS", "0,1,2").split(",")]


def _forward(model, X, s, d, t, device: torch.device, bs: int = 4096) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = {
                "features": torch.from_numpy(X[i : i + bs]).float().to(device),
                "src_idx": torch.from_numpy(s[i : i + bs]).long().to(device),
                "dst_idx": torch.from_numpy(d[i : i + bs]).long().to(device),
                "timestamp": torch.from_numpy(t[i : i + bs]).float().to(device),
            }
            outs.append(model(b)["prediction"].cpu().numpy())
    return np.concatenate(outs)


def i2_jacobian(model, X, s, d, t, device: torch.device, n: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(X), min(n, len(X)), replace=False)
    D = X.shape[1]
    diag, off = np.zeros(D), np.zeros(D)
    model.eval()
    for i in sel:
        x = torch.from_numpy(X[i : i + 1]).float().to(device).requires_grad_(True)
        b = {
            "features": x,
            "src_idx": torch.from_numpy(s[i : i + 1]).long().to(device),
            "dst_idx": torch.from_numpy(d[i : i + 1]).long().to(device),
            "timestamp": torch.from_numpy(t[i : i + 1]).float().to(device),
        }
        pred = model(b)["prediction"]
        J = torch.zeros(D, D)
        for k in range(D):
            g = torch.autograd.grad(pred[0, k], x, retain_graph=(k < D - 1))[0]
            J[k] = g[0].detach().cpu()
        Jn = J.numpy()
        diag += np.abs(np.diag(Jn))
        off += np.abs(Jn).sum(1) - np.abs(np.diag(Jn))
    return {
        "mean_abs_diag": float((diag / len(sel)).mean()),
        "mean_abs_offdiag_row_sum": float((off / len(sel)).mean()),
        "identity_reference": {"mean_abs_diag": 1.0, "mean_abs_offdiag_row_sum": 0.0},
    }


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {"seeds": SEEDS, "runs": []}

    for seed in SEEDS:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model = pack["model"]
        X, s, d, t = pack["X"], pack["s_idx"], pack["d_idx"], pack["t"]
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        Xte, ste, dte, tte = X[te], s[te], d[te], t[te]
        pred = _forward(model, Xte, ste, dte, tte, dev)

        r = {"seed": seed}
        err = ((pred - Xte) ** 2).mean(1)
        mu_train = X[split.train].mean(0)
        err_mean_pred = ((mu_train[None, :] - Xte) ** 2).mean(1)
        r["I1"] = {
            "mse_benign": float(err[y == 0].mean()),
            "mse_attack": float(err[y == 1].mean()),
            "attack_over_benign_ratio": float(err[y == 1].mean() / max(err[y == 0].mean(), 1e-12)),
            "identity_reference_ratio": 1.0,
            "mse_mean_predictor_benign": float(err_mean_pred[y == 0].mean()),
            "mse_model_over_mean_predictor_benign": float(
                err[y == 0].mean() / max(err_mean_pred[y == 0].mean(), 1e-12)
            ),
        }
        r["I2"] = i2_jacobian(model, Xte, ste, dte, tte, dev, n=200, seed=seed)

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(te))
        pred_swap = _forward(model, Xte, ste[perm], dte[perm], tte[perm], dev)
        err_swap = ((pred_swap - Xte) ** 2).mean(1)
        r["I3"] = {
            "mse_benign_true_coords": float(err[y == 0].mean()),
            "mse_benign_swapped_coords": float(err_swap[y == 0].mean()),
            "relative_increase": float(err_swap[y == 0].mean() / max(err[y == 0].mean(), 1e-12)),
        }

        r["I4"] = {}
        for frac in (0.25, 0.5, 1.0):
            Xm = Xte.copy()
            k = int(round(frac * Xte.shape[1]))
            cols = rng.choice(Xte.shape[1], k, replace=False)
            Xm[:, cols] = 0.0
            pm = _forward(model, Xm, ste, dte, tte, dev)
            e_masked = ((pm[:, cols] - Xte[:, cols]) ** 2).mean(1)
            e_id = (Xte[:, cols] ** 2).mean(1)
            r["I4"][str(frac)] = {
                "mse_on_masked_features": float(e_masked[y == 0].mean()),
                "mse_identity_would_give": float(e_id[y == 0].mean()),
                "improvement_over_identity": float(1.0 - e_masked[y == 0].mean() / max(e_id[y == 0].mean(), 1e-12)),
            }

        benign, pb = Xte[y == 0], pred[y == 0]
        ss_res = ((pb - benign) ** 2).sum(0)
        ss_tot = ((benign - benign.mean(0)) ** 2).sum(0)
        r["I5"] = {
            "median_per_feature_R2": float(np.median(1 - ss_res / np.maximum(ss_tot, 1e-12))),
            "n_features_R2_above_0.99": int((1 - ss_res / np.maximum(ss_tot, 1e-12) > 0.99).sum()),
            "n_features": int(benign.shape[1]),
        }
        out["runs"].append(r)
        print(
            f"[seed {seed}] attack/benign ratio={r['I1']['attack_over_benign_ratio']:.1f}x, "
            f"|dm_hat/dm| diag={r['I2']['mean_abs_diag']:.3f}, swap x{r['I3']['relative_increase']:.2f}",
            flush=True,
        )
        rc.save_json(out, rc.RESULTS_DIR / "exp5_identity.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp5_identity.json")
    print("\nDONE exp5")


if __name__ == "__main__":
    main()
