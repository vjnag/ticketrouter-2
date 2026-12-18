"""Experiment 9: computational cost and scalability up to 10^6 nodes (Table 21)."""
from __future__ import annotations

import os
import time
import tracemalloc

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import eigsh

from scripts.reproduce import common as rc
from src.model import Flows


def synth_graph(n: int, mean_degree: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    m = max(1, int(n * mean_degree / 2))
    w = rng.pareto(1.5, n) + 1.0
    p = w / w.sum()
    src = rng.choice(n, m, p=p)
    dst = rng.choice(n, m, p=p)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    A = A + A.T
    A.data[:] = 1.0
    return A


def laplacian(A):
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    dis = sp.diags(1.0 / np.sqrt(deg))
    return sp.identity(A.shape[0], format="csr") - dis @ A @ dis


def s1_spectral_scaling(sizes=(100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000), K=32, mean_degree=9.1):
    out = []
    for n in sizes:
        A = synth_graph(n, mean_degree)
        L = laplacian(A).tocsr()
        tracemalloc.start()
        t0 = time.perf_counter()
        ok, err = True, ""
        try:
            eigsh(L, k=K + 1, which="SM", tol=1e-3, maxiter=5000)
        except Exception as exc:
            ok, err = False, str(exc)[:120]
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rec = {
            "n_nodes": n,
            "n_edges": int(A.nnz // 2),
            "K": K,
            "seconds": dt,
            "peak_mib": peak / 2**20,
            "converged": ok,
            "nnz_L": int(L.nnz),
        }
        if not ok:
            rec["error"] = err
        out.append(rec)
        print(f"  [S1] n={n:>7,} edges={rec['n_edges']:>9,} t={dt:7.2f}s peak={rec['peak_mib']:7.1f} MiB", flush=True)
    return out


def s2_inference_cost(corpus):
    dev = torch.device("cpu")
    out = []
    split = rc.make_random_split(corpus, seed=0)
    for gcm, hfd, name in (
        (True, True, "full"),
        (False, True, "w/o GCM"),
        (True, False, "w/o HFD"),
        (False, False, "backbone only"),
    ):
        cfg = rc.base_config(gcm=gcm, hfd=hfd, epochs=1, seed=0)
        graph = rc.RevGraph(32).fit(corpus["src_ips"][split.train], corpus["dst_ips"][split.train], verbose=False)
        model = rc.build_model(cfg, graph, dev)
        model.eval()
        n = 20480
        ds = Flows(
            np.random.rand(n, 36).astype(np.float32),
            np.random.randint(0, graph.num_nodes, n),
            np.random.randint(0, graph.num_nodes, n),
            np.random.rand(n).astype(np.float32),
            np.ones(n, dtype=bool),
        )
        dl = torch.utils.data.DataLoader(ds, batch_size=1024)
        with torch.no_grad():
            for b in dl:
                model(b)
                break
            t0 = time.perf_counter()
            seen = 0
            for b in dl:
                model(b)
                seen += len(b["features"])
            dt = time.perf_counter() - t0
        out.append({
            "config": name,
            "params": int(sum(p.numel() for p in model.parameters())),
            "flows_per_second_cpu": seen / dt,
            "us_per_flow": dt / seen * 1e6,
        })
        print(
            f"  [S2] {name:<14} params={out[-1]['params']:>9,} "
            f"{out[-1]['flows_per_second_cpu']:>9,.0f} flows/s",
            flush=True,
        )
    return out


def main() -> None:
    corpus = rc.load_corpus_for_exp()
    tr = rc.make_random_split(corpus, seed=0).train
    g = rc.RevGraph(32).fit(corpus["src_ips"][tr], corpus["dst_ips"][tr], verbose=False)
    deg = 2 * g.edge_index.shape[1] / max(1, g.num_nodes - 1)
    max_n = int(os.environ.get("GRAPHINR_MAX_SCALE_NODES", "1000000"))
    sizes = [s for s in (100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000) if s <= max_n]

    out = {
        "measured_graph": {
            "nodes": g.num_nodes - 1,
            "directed_edges": int(g.edge_index.shape[1]),
            "mean_degree": float(deg),
        },
        "S1_spectral_scaling": s1_spectral_scaling(sizes=sizes, mean_degree=float(deg)),
        "S2_inference": s2_inference_cost(corpus),
    }
    rc.save_json(out, rc.RESULTS_DIR / "exp9_complexity.json")
    print("\nDONE exp9")


if __name__ == "__main__":
    main()
