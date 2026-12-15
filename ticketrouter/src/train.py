"""Stage 3: train GraphINR-IDS on benign flows, calibrate Scorer, export PyTorch + NumPy artifacts."""
from __future__ import annotations

import inspect
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml

from src.features import MinMax, RevGraph, TimeNormaliser
from src.mlflow_model import GraphINRIDSModel
from src.model import Flows, GraphINRIDS, GraphINRLoss, build_graphinr_config, resolve_device
from src.scoring import Scorer, window_aggregate
from src.tracking import setup_mlflow

MODEL_DIR = Path("models")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _sq_errors(model: GraphINRIDS, loader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        o = model(b)
        out.append(((o["prediction"] - o["target"]) ** 2).cpu().numpy())
    return np.concatenate(out, axis=0)


def _log_pyfunc_model(model_dir: Path) -> str:
    sig = inspect.signature(mlflow.pyfunc.log_model).parameters
    kwargs = {
        "python_model": GraphINRIDSModel(),
        "artifacts": {"model_dir": str(model_dir)},
        "code_paths": ["src"],
        "pip_requirements": ["numpy", "pandas", "scipy"],
    }
    if "name" in sig:
        info = mlflow.pyfunc.log_model(name="model", **kwargs)
    else:
        info = mlflow.pyfunc.log_model(artifact_path="model", **kwargs)
    return info.model_uri


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    fp, mp, tp, sp = params["features"], params["model"], params["train"], params["scoring"]
    meta = json.load(open("data/prepared/meta.json", encoding="utf-8"))
    feat_cols = meta["feature_names"]
    n_features = len(feat_cols)

    seed = int(tp["seed"])
    _set_seed(seed)
    device = resolve_device(str(tp.get("device", "auto")))

    train_df = pd.read_parquet("data/prepared/train.parquet")
    val_df = pd.read_parquet("data/prepared/val.parquet")
    cal_df = pd.read_parquet("data/prepared/cal.parquet")

    X_tr_raw = train_df[feat_cols].to_numpy(dtype=np.float32)
    X_val_raw = val_df[feat_cols].to_numpy(dtype=np.float32)
    X_cal_raw = cal_df[feat_cols].to_numpy(dtype=np.float32)

    scaler = MinMax().fit(X_tr_raw)
    X_tr = scaler(X_tr_raw)
    X_val = scaler(X_val_raw)
    X_cal = scaler(X_cal_raw)

    graph = RevGraph(spectral_k=int(fp["spectral_k"]), max_nodes=int(fp["max_nodes"])).fit(
        train_df["srcip"].to_numpy(), train_df["dstip"].to_numpy()
    )
    tn = TimeNormaliser.fit(train_df["Stime"].to_numpy(), clip=bool(fp.get("clip_time", False)))

    def make_loader(X_norm: np.ndarray, df: pd.DataFrame, shuffle: bool = False):
        ds = Flows(
            X_norm,
            graph.index(df["srcip"].to_numpy()),
            graph.index(df["dstip"].to_numpy()),
            tn(df["Stime"].to_numpy()),
            df["is_normal"].to_numpy(),
        )
        bs = min(int(tp["batch_size"]), max(2, len(ds)))
        return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle and len(ds) >= bs)

    cfg = build_graphinr_config(
        n_features=n_features,
        spectral_k=int(fp["spectral_k"]),
        num_frequencies=int(fp["num_frequencies"]),
        freq_min=float(fp["freq_min"]),
        freq_max=float(fp["freq_max"]),
        hidden_dim=int(mp["hidden_dim"]),
        hidden_layers=int(mp["hidden_layers"]),
        omega_0=float(mp["omega_0"]),
        gcm=bool(mp["gcm"]),
        gnn_layers=int(mp["gnn_layers"]),
        gnn_hidden_dim=int(mp["gnn_hidden_dim"]),
        hfd=bool(mp["hfd"]),
        low_omega=float(mp["low_omega"]),
        high_omega=float(mp["high_omega"]),
        attention_dim=int(mp["attention_dim"]),
        epochs=int(tp["epochs"]),
        batch_size=int(tp["batch_size"]),
        lr=float(tp["lr"]),
        beta1=float(tp["beta1"]),
        beta2=float(tp["beta2"]),
        weight_decay=float(tp["weight_decay"]),
        huber_delta=float(tp["huber_delta"]),
        lipschitz_reg=float(tp["lipschitz_reg"]),
        compactness_weight=float(tp["compactness_weight"]),
        grad_clip=float(tp.get("grad_clip", 1.0)),
        seed=seed,
    )

    model = GraphINRIDS(cfg, num_nodes=graph.num_nodes).to(device)
    model.set_graph_data(eigenvectors=graph.eigenvectors, edge_index=graph.edge_index)
    n_params = int(sum(p.numel() for p in model.parameters()))

    crit = GraphINRLoss(
        huber_delta=float(tp["huber_delta"]),
        lipschitz_weight=float(tp["lipschitz_reg"]),
        compactness_weight=float(tp["compactness_weight"]),
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tp["lr"]),
        betas=(float(tp["beta1"]), float(tp["beta2"])),
        weight_decay=float(tp["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=int(tp["epochs"]), T_mult=2
    )

    kappa = int(sp["kappa"]) if sp.get("kappa") is not None else max(1, (n_features + 3) // 4)
    standardise = str(sp.get("standardise", "sd"))
    alpha = float(sp.get("alpha", 0.05))
    use_agg = bool(sp.get("rolling_window_agg", False))

    setup_mlflow()
    run_name = f"graphinr-{meta['source']}-{meta['protocol']}-tier{meta['tier']}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "data_source": meta["source"],
            "protocol": meta["protocol"],
            "tier": meta["tier"],
            "n_features": n_features,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_cal": len(cal_df),
            "n_params": n_params,
            "graph_nodes": graph.num_nodes - 1,
            "graph_edges": int(graph.edge_index.shape[1]),
            "kappa": kappa,
            "standardise": standardise,
            "alpha": alpha,
            "device": str(device),
            **{f"feat_{k}": v for k, v in fp.items()},
            **{f"model_{k}": v for k, v in mp.items()},
            **{f"train_{k}": v for k, v in tp.items()},
        })

        train_loader = make_loader(X_tr, train_df, shuffle=True)
        val_loader = make_loader(X_val, val_df, shuffle=False)
        cal_loader = make_loader(X_cal, cal_df, shuffle=False)

        t0 = time.time()
        epochs = int(tp["epochs"])
        for ep in range(epochs):
            model.train()
            tot_loss, tot_recon, n_seen = 0.0, 0.0, 0
            for batch in train_loader:
                b = {k: v.to(device) for k, v in batch.items()}
                out = model(b)
                losses = crit(out, model)
                opt.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tp.get("grad_clip", 1.0)))
                opt.step()
                bs_n = b["features"].size(0)
                tot_loss += float(losses["total"].detach()) * bs_n
                tot_recon += float(losses["reconstruction"].detach()) * bs_n
                n_seen += bs_n
            sched.step()
            mlflow.log_metrics(
                {"train_loss": tot_loss / max(1, n_seen), "train_recon": tot_recon / max(1, n_seen)},
                step=ep,
            )
            if (ep + 1) % 10 == 0 or ep + 1 == epochs:
                avg_loss = tot_loss / max(1, n_seen)
                avg_recon = tot_recon / max(1, n_seen)
                print(f"epoch {ep + 1}/{epochs}: loss={avg_loss:.6f} recon={avg_recon:.6f}")

        train_seconds = time.time() - t0
        val_sq = _sq_errors(model, val_loader, device)
        scorer = Scorer(kappa=kappa, standardise=standardise).fit(val_sq)

        cal_sq = _sq_errors(model, cal_loader, device)
        cal_scores = scorer.score(cal_sq)
        if use_agg:
            cal_scores = window_aggregate(cal_scores, tn(cal_df["Stime"].to_numpy()), cal_df["srcip"].to_numpy())
        tau = scorer.calibrate(cal_scores, alpha=alpha)

        mlflow.log_metrics({
            "train_seconds": train_seconds,
            "val_mse_benign": float(val_sq.mean()),
            "threshold_tau": tau,
        })

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), MODEL_DIR / "model.pt")
        np.savez(MODEL_DIR / "weights.npz", **model.export_numpy_weights())

        artifacts = {
            "graph": graph.to_dict(),
            "time_normaliser": tn.to_dict(),
            "scaler": scaler.to_dict(),
            "scorer": scorer.to_dict(),
        }
        json.dump(artifacts, open(MODEL_DIR / "artifacts.json", "w", encoding="utf-8"), indent=2)

        config = {
            "feature_names": feat_cols,
            "n_features": n_features,
            "tier": meta["tier"],
            "data_source": meta["source"],
            "protocol": meta["protocol"],
            "num_nodes": graph.num_nodes,
            "n_params": n_params,
            "rolling_window_agg": use_agg,
            "model": {
                "spectral_k": int(fp["spectral_k"]),
                "num_frequencies": int(fp["num_frequencies"]),
                "freq_min": float(fp["freq_min"]),
                "freq_max": float(fp["freq_max"]),
                "hidden_dim": int(mp["hidden_dim"]),
                "hidden_layers": int(mp["hidden_layers"]),
                "omega_0": float(mp["omega_0"]),
                "gcm": bool(mp["gcm"]),
                "gnn_layers": int(mp["gnn_layers"]),
                "gnn_hidden_dim": int(mp["gnn_hidden_dim"]),
                "hfd": bool(mp["hfd"]),
                "low_omega": float(mp["low_omega"]),
                "high_omega": float(mp["high_omega"]),
                "attention_dim": int(mp["attention_dim"]),
                "eta": 0.1,
            },
            "cfg": cfg,
            "mlflow_run_id": run.info.run_id,
        }
        json.dump(config, open(MODEL_DIR / "config.json", "w", encoding="utf-8"), indent=2)
        model_uri = _log_pyfunc_model(MODEL_DIR)
        config["mlflow_model_uri"] = model_uri
        json.dump(config, open(MODEL_DIR / "config.json", "w", encoding="utf-8"), indent=2)
        print(
            f"saved to {MODEL_DIR}/ ({n_params:,} params, tau={tau:.4f}, "
            f"MLflow run {run.info.run_id}, model {model_uri})"
        )


if __name__ == "__main__":
    main()
