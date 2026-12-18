"""Eleven one-class baseline detectors evaluated under identical conditions (Section 5.4).

Every detector fits on the same benign training partition and thresholds at the
(1 - alpha) quantile of the same benign calibration partition. Classical baselines
(Isolation Forest, LOF, One-Class SVM) require only scikit-learn; deep baselines
use PyTorch with automatic CPU/CUDA selection.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from src.scoring import metrics_from_scores, per_family


def iso_forest(Xtr: np.ndarray, seed: int, device: str = "cpu") -> Callable:
    from sklearn.ensemble import IsolationForest

    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
    return lambda X: -m.score_samples(X)


def lof(Xtr: np.ndarray, seed: int, n_fit: int = 20000, device: str = "cpu") -> Callable:
    from sklearn.neighbors import LocalOutlierFactor

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xtr), min(n_fit, len(Xtr)), replace=False)
    m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(Xtr[sub])
    return lambda X: -m.score_samples(X)


def ocsvm(Xtr: np.ndarray, seed: int, n_fit: int = 5000, device: str = "cpu") -> Callable:
    from sklearn.svm import OneClassSVM

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xtr), min(n_fit, len(Xtr)), replace=False)
    Z = Xtr[sub]
    idx = rng.choice(len(Z), min(1000, len(Z)), replace=False)
    d = np.linalg.norm(Z[idx][:, None, :] - Z[idx][None, :, :], axis=-1)
    med = np.median(d[d > 0]) if (d > 0).any() else 1.0
    m = OneClassSVM(kernel="rbf", gamma=1.0 / (2 * med**2), nu=0.05).fit(Z)
    return lambda X: -m.decision_function(X)


def _resolve_torch_device(device: str):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _loader(X: np.ndarray, bs: int = 1024, shuffle: bool = False):
    import torch

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X).float())
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle and len(X) >= bs)


def _train_torch(model, X, epochs, lr, step_fn, dev, wd=1e-5, bs=1024):
    import torch

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    dl = _loader(X, bs=bs, shuffle=True)
    for _ in range(epochs):
        model.train()
        for (xb,) in dl:
            xb = xb.to(dev)
            loss = step_fn(model, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    return model


def _apply_torch(model, X, fn, dev, bs=4096) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for (xb,) in _loader(X, bs=bs):
            out.append(fn(model, xb.to(dev)).cpu().numpy())
    return np.concatenate(out)


def dense_ae(Xtr: np.ndarray, seed: int, epochs: int = 50, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DenseAE(nn.Module):
        def __init__(self, d: int, h=(64, 32)):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d, h[0]), nn.ReLU(), nn.Linear(h[0], h[1]))
            self.dec = nn.Sequential(nn.Linear(h[1], h[0]), nn.ReLU(), nn.Linear(h[0], d))

        def forward(self, x):
            return self.dec(self.enc(x))

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = DenseAE(Xtr.shape[1]).to(dev)
    _train_torch(m, Xtr, epochs, 1e-3, lambda mo, xb: F.mse_loss(mo(xb), xb), dev)
    return lambda X: _apply_torch(m, X, lambda mo, xb: ((mo(xb) - xb) ** 2).mean(1), dev)


def lstm_ae(Xtr: np.ndarray, seed: int, epochs: int = 30, L: int = 16, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LSTMAE(nn.Module):
        def __init__(self, d: int, h: int = 64):
            super().__init__()
            self.enc = nn.LSTM(d, h, num_layers=2, batch_first=True)
            self.dec = nn.LSTM(h, h, num_layers=2, batch_first=True)
            self.out = nn.Linear(h, d)

        def forward(self, x):
            _, (hn, _) = self.enc(x)
            z = hn[-1].unsqueeze(1).repeat(1, x.size(1), 1)
            y, _ = self.dec(z)
            return self.out(y)

    def windows(X):
        n = len(X)
        if n < L:
            X = np.pad(X, ((0, L - n), (0, 0)), mode="edge")
        s = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
        return np.ascontiguousarray(s.transpose(0, 2, 1))

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = LSTMAE(Xtr.shape[1]).to(dev)
    Wtr = windows(Xtr)
    sel = np.random.default_rng(seed).choice(len(Wtr), min(len(Wtr), 40000), replace=False)
    _train_torch(m, Wtr[sel], epochs, 1e-3, lambda mo, xb: F.mse_loss(mo(xb), xb), dev, bs=256)

    def score(X):
        W = windows(X)
        err = _apply_torch(m, W, lambda mo, xb: ((mo(xb) - xb) ** 2).mean(2), dev, bs=512)
        n = len(X)
        acc = np.zeros(max(n, L))
        cnt = np.zeros(max(n, L))
        for j in range(err.shape[1]):
            acc[j : j + err.shape[0]] += err[:, j]
            cnt[j : j + err.shape[0]] += 1
        return (acc / np.maximum(cnt, 1))[:n]

    return score


def deep_svdd(Xtr: np.ndarray, seed: int, epochs: int = 50, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn

    class DeepSVDD(nn.Module):
        def __init__(self, d: int, h=(64, 32)):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, h[0], bias=False), nn.ReLU(), nn.Linear(h[0], h[1], bias=False))

        def forward(self, x):
            return self.net(x)

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = DeepSVDD(Xtr.shape[1]).to(dev)
    c_np = _apply_torch(m, Xtr, lambda mo, xb: mo(xb), dev).mean(0)
    c = torch.from_numpy(c_np).float().to(dev)
    c[c.abs() < 1e-6] = 1e-6
    _train_torch(m, Xtr, epochs, 1e-3, lambda mo, xb: ((mo(xb) - c) ** 2).sum(1).mean(), dev, wd=1e-6)
    return lambda X: _apply_torch(m, X, lambda mo, xb: ((mo(xb) - c) ** 2).sum(1), dev)


def dagmm(Xtr: np.ndarray, seed: int, epochs: int = 50, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DAGMM(nn.Module):
        def __init__(self, d: int, zc: int = 2, K: int = 4):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(d, 60), nn.Tanh(), nn.Linear(60, 30), nn.Tanh(), nn.Linear(30, zc)
            )
            self.dec = nn.Sequential(
                nn.Linear(zc, 30), nn.Tanh(), nn.Linear(30, 60), nn.Tanh(), nn.Linear(60, d)
            )
            self.est = nn.Sequential(
                nn.Linear(zc + 2, 10), nn.Tanh(), nn.Dropout(0.5), nn.Linear(10, K), nn.Softmax(dim=1)
            )

        def latent(self, x):
            zc = self.enc(x)
            xr = self.dec(zc)
            eu = (x - xr).norm(2, dim=1, keepdim=True) / (x.norm(2, dim=1, keepdim=True) + 1e-8)
            cs = F.cosine_similarity(x, xr, dim=1).unsqueeze(1)
            return torch.cat([zc, eu, cs], dim=1), xr

        def forward(self, x):
            z, xr = self.latent(x)
            return z, xr, self.est(z)

    def params(z, gamma):
        N = gamma.size(0)
        phi = gamma.sum(0) / N
        mu = (gamma.unsqueeze(-1) * z.unsqueeze(1)).sum(0) / (gamma.sum(0).unsqueeze(-1) + 1e-8)
        dz = z.unsqueeze(1) - mu.unsqueeze(0)
        cov = (gamma.unsqueeze(-1).unsqueeze(-1) * dz.unsqueeze(-1) * dz.unsqueeze(-2)).sum(0) / (
            gamma.sum(0).unsqueeze(-1).unsqueeze(-1) + 1e-8
        )
        return phi, mu, cov

    def energy(z, phi, mu, cov):
        _, D = mu.shape
        cov = cov + torch.eye(D, device=mu.device).unsqueeze(0) * 1e-4
        dz = z.unsqueeze(1) - mu.unsqueeze(0)
        inv = torch.linalg.inv(cov)
        m = torch.einsum("nkd,kde,nke->nk", dz, inv, dz)
        det = torch.linalg.det(cov).clamp(min=1e-12)
        logp = -0.5 * m - 0.5 * torch.log(det).unsqueeze(0) - 0.5 * D * np.log(2 * np.pi)
        return -torch.logsumexp(logp + torch.log(phi.clamp(min=1e-8)).unsqueeze(0), dim=1)

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = DAGMM(Xtr.shape[1]).to(dev)

    def step(mo, xb):
        z, xr, g = mo(xb)
        phi, mu, cov = params(z, g)
        e = energy(z, phi, mu, cov)
        pen = torch.diagonal(cov, dim1=1, dim2=2).clamp(min=1e-12).reciprocal().sum()
        return F.mse_loss(xr, xb) + 0.1 * e.mean() + 0.005 * pen

    _train_torch(m, Xtr, epochs, 1e-4, step, dev)
    with torch.no_grad():
        zs, gs = [], []
        for (xb,) in _loader(Xtr, bs=4096):
            z, _, g = m(xb.to(dev))
            zs.append(z)
            gs.append(g)
        phi, mu, cov = params(torch.cat(zs), torch.cat(gs))
    return lambda X: _apply_torch(m, X, lambda mo, xb: energy(mo.latent(xb)[0], phi, mu, cov), dev)


def memae(Xtr: np.ndarray, seed: int, epochs: int = 50, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MemAE(nn.Module):
        def __init__(self, d: int, h: int = 32, N: int = 100, shrink: float = 0.0025):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, h))
            self.dec = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, d))
            self.mem = nn.Parameter(torch.randn(N, h) * 0.05)
            self.shrink = shrink

        def forward(self, x):
            z = self.enc(x)
            att = F.softmax(F.normalize(z, dim=1) @ F.normalize(self.mem, dim=1).t(), dim=1)
            att = F.relu(att - self.shrink) * att / (torch.abs(att - self.shrink) + 1e-12)
            att = att / (att.sum(1, keepdim=True) + 1e-12)
            return self.dec(att @ self.mem), att

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = MemAE(Xtr.shape[1]).to(dev)

    def step(mo, xb):
        xr, att = mo(xb)
        ent = (-att * torch.log(att + 1e-12)).sum(1).mean()
        return F.mse_loss(xr, xb) + 0.0002 * ent

    _train_torch(m, Xtr, epochs, 1e-3, step, dev)
    return lambda X: _apply_torch(m, X, lambda mo, xb: ((mo(xb)[0] - xb) ** 2).mean(1), dev)


def usad(Xtr: np.ndarray, seed: int, epochs: int = 50, alpha: float = 0.5, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class USAD(nn.Module):
        def __init__(self, d: int, h: int = 32):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, h), nn.ReLU())
            self.d1 = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, d), nn.Sigmoid())
            self.d2 = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, d), nn.Sigmoid())

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = USAD(Xtr.shape[1]).to(dev)
    o1 = torch.optim.AdamW(list(m.enc.parameters()) + list(m.d1.parameters()), lr=1e-3)
    o2 = torch.optim.AdamW(list(m.enc.parameters()) + list(m.d2.parameters()), lr=1e-3)
    dl = _loader(Xtr, bs=1024, shuffle=True)
    for ep in range(1, epochs + 1):
        m.train()
        for (xb,) in dl:
            xb = xb.to(dev)
            w1 = m.d1(m.enc(xb))
            w3 = m.d2(m.enc(w1))
            l1 = (1 / ep) * F.mse_loss(w1, xb) + (1 - 1 / ep) * F.mse_loss(w3, xb)
            o1.zero_grad(set_to_none=True)
            l1.backward()
            o1.step()

            w1 = m.d1(m.enc(xb))
            w2 = m.d2(m.enc(xb))
            w3 = m.d2(m.enc(w1))
            l2 = (1 / ep) * F.mse_loss(w2, xb) - (1 - 1 / ep) * F.mse_loss(w3, xb)
            o2.zero_grad(set_to_none=True)
            l2.backward()
            o2.step()

    def sc(mo, xb):
        w1 = mo.d1(mo.enc(xb))
        w3 = mo.d2(mo.enc(w1))
        return alpha * ((w1 - xb) ** 2).mean(1) + (1 - alpha) * ((w3 - xb) ** 2).mean(1)

    return lambda X: _apply_torch(m, X, sc, dev)


def transformer_ae(Xtr: np.ndarray, seed: int, epochs: int = 40, device: str = "cpu") -> Callable:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TransformerAE(nn.Module):
        def __init__(self, d: int, dm: int = 32, heads: int = 4, layers: int = 2):
            super().__init__()
            self.proj = nn.Linear(1, dm)
            self.pos = nn.Parameter(torch.randn(1, d, dm) * 0.02)
            enc = nn.TransformerEncoderLayer(dm, heads, dm * 4, dropout=0.0, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(enc, layers)
            self.out = nn.Linear(dm, 1)

        def forward(self, x):
            h = self.proj(x.unsqueeze(-1)) + self.pos
            return self.out(self.tf(h)).squeeze(-1)

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = TransformerAE(Xtr.shape[1]).to(dev)
    _train_torch(m, Xtr, epochs, 5e-4, lambda mo, xb: F.mse_loss(mo(xb), xb), dev, bs=512)
    return lambda X: _apply_torch(m, X, lambda mo, xb: ((mo(xb) - xb) ** 2).mean(1), dev)


def diffusion_ad(Xtr: np.ndarray, seed: int, epochs: int = 50, T: int = 100, eval_t: int = 20, device: str = "cpu"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DDPM(nn.Module):
        def __init__(self, d: int, h: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d)
            )

        def forward(self, x, t):
            return self.net(torch.cat([x, t], dim=1))

    torch.manual_seed(seed)
    dev = _resolve_torch_device(device)
    m = DDPM(Xtr.shape[1]).to(dev)
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    ab = torch.cumprod(1.0 - betas, dim=0)

    def step(mo, xb):
        ti = torch.randint(0, T, (len(xb),), device=dev)
        a = ab[ti].unsqueeze(1)
        eps = torch.randn_like(xb)
        xt = a.sqrt() * xb + (1 - a).sqrt() * eps
        return F.mse_loss(mo(xt, ti.float().unsqueeze(1) / T), eps)

    _train_torch(m, Xtr, epochs, 1e-3, step, dev)

    @torch.no_grad()
    def sc(mo, xb):
        a = ab[eval_t]
        tot = 0.0
        g = torch.Generator(device=dev).manual_seed(seed)
        for _ in range(4):
            eps = torch.randn(xb.shape, generator=g, device=dev)
            xt = a.sqrt() * xb + (1 - a).sqrt() * eps
            tt = torch.full((len(xb), 1), eval_t / T, device=dev)
            tot = tot + ((mo(xt, tt) - eps) ** 2).mean(1)
        return tot / 4

    return lambda X: _apply_torch(m, X, sc, dev)


BASELINES: Dict[str, Callable] = {
    "Isolation Forest": iso_forest,
    "Local Outlier Factor": lof,
    "One-Class SVM": ocsvm,
    "Dense Autoencoder": dense_ae,
    "LSTM Autoencoder": lstm_ae,
    "Deep SVDD": deep_svdd,
    "DAGMM": dagmm,
    "MemAE": memae,
    "USAD": usad,
    "Transformer Autoencoder": transformer_ae,
    "Diffusion (DDPM) detector": diffusion_ad,
}


def run_baseline(
    name: str,
    Xtr: np.ndarray,
    Xcal: np.ndarray,
    Xtest: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    alpha: float = 0.05,
    labels_str: Optional[np.ndarray] = None,
    device: str = "auto",
) -> Tuple[Dict, np.ndarray]:
    """Fit on benign training flows, threshold on benign calibration flows."""
    t0 = time.time()
    score_fn = BASELINES[name](Xtr, seed, device=device)
    cal = score_fn(Xcal)
    tau = float(np.percentile(cal, (1.0 - alpha) * 100.0))
    ts = score_fn(Xtest)
    res = metrics_from_scores(ts, y_test, tau)
    if labels_str is not None:
        res["per_family"] = per_family(ts, labels_str, y_test.astype(bool), tau)
    res["wall_clock_s"] = time.time() - t0
    res["method"] = name
    res["seed"] = seed
    return res, ts
