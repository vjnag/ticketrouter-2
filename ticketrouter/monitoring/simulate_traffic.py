"""Send network flows to a running GraphINR-IDS API to simulate live traffic and drift.

  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 200
  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 200 --drift

--drift applies chronological shift (+26 days), routing TTL shifts, MTU fragmentation,
and 25% out-of-vocabulary endpoints, reproducing the failure modes in Sections 6.3.2 & 6.5.2.
"""
from __future__ import annotations

import argparse
import json

import httpx
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta = json.load(open("data/prepared/meta.json", encoding="utf-8"))
    feat_cols = meta["feature_names"]
    df = pd.read_parquet("data/prepared/test.parquet")
    benign = df[df["is_normal"]].reset_index(drop=True)
    source_df = benign if len(benign) >= 20 else df

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(source_df), size=args.n, replace=len(source_df) < args.n)

    with httpx.Client(base_url=args.url, timeout=15) as client:
        for step, row_idx in enumerate(idx):
            row = source_df.iloc[int(row_idx)]
            srcip = str(row["srcip"])
            dstip = str(row["dstip"])
            stime = float(row["Stime"])
            feats = {c: float(row[c]) for c in feat_cols}

            if args.drift:
                stime += 2_268_000.0  # +26 days chronological shift
                if "sttl" in feats:
                    feats["sttl"] = max(0.0, feats["sttl"] + float(rng.integers(5, 11)))
                if "Spkts" in feats and "smeansz" in feats:
                    feats["Spkts"] *= 2.0
                    feats["smeansz"] /= 2.0
                if step % 4 == 0:
                    srcip = f"203.0.113.{int(rng.integers(10, 200))}"  # unseen OOV endpoint

            r = client.post("/predict", json={"srcip": srcip, "dstip": dstip, "stime": stime, "features": feats})
            r.raise_for_status()

    print(f"sent {args.n} {'drifted ' if args.drift else ''}flows to {args.url}")


if __name__ == "__main__":
    main()
