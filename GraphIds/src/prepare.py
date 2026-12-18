"""Stage 1: prepare benign train/val/cal and test partitions in data/prepared/.

Every fitting partition (train, val, cal) contains benign flows exclusively.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.data_loader import describe_split, load_corpus, make_split
from src.features import get_feature_names

OUT = Path("data/prepared")


def _slice_df(corpus: dict, idx, feat_names: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(corpus["features"][idx], columns=feat_names)
    df.insert(0, "Stime", corpus["stime"][idx])
    df.insert(0, "dstip", corpus["dst_ips"][idx].astype(str))
    df.insert(0, "srcip", corpus["src_ips"][idx].astype(str))
    df["attack_cat"] = corpus["labels"][idx].astype(str)
    df["is_normal"] = corpus["is_normal"][idx].astype(bool)
    return df


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    dp = params["data"]
    tier = params["features"]["tier"]
    source = dp["source"]
    protocol = dp.get("protocol", "random")

    corpus = load_corpus(source, rows_per_file=int(dp.get("rows_per_file", 150000)))
    all_feats = get_feature_names("ABC", source="cic_ids2017" if source == "cic_ids2017" else "unsw")
    tier_feats = get_feature_names(tier, source="cic_ids2017" if source == "cic_ids2017" else "unsw")

    if len(tier_feats) != len(all_feats):
        cols = [all_feats.index(f) for f in tier_feats]
        corpus = dict(corpus)
        corpus["features"] = corpus["features"][:, cols]

    split = make_split(corpus, source=source, protocol=protocol, p=dp)
    census = describe_split(corpus, split)

    OUT.mkdir(parents=True, exist_ok=True)
    _slice_df(corpus, split.train, tier_feats).to_parquet(OUT / "train.parquet", index=False)
    _slice_df(corpus, split.val, tier_feats).to_parquet(OUT / "val.parquet", index=False)
    _slice_df(corpus, split.cal, tier_feats).to_parquet(OUT / "cal.parquet", index=False)
    _slice_df(corpus, split.test, tier_feats).to_parquet(OUT / "test.parquet", index=False)

    meta = {
        "source": source,
        "protocol": protocol,
        "tier": tier,
        "feature_names": tier_feats,
        "n_features": len(tier_feats),
        "census": census,
    }
    json.dump(meta, open(OUT / "meta.json", "w", encoding="utf-8"), indent=2)

    print(
        f"source={source} protocol={protocol} tier={tier} ({len(tier_feats)} feats) | "
        f"train={len(split.train)} val={len(split.val)} cal={len(split.cal)} "
        f"test={len(split.test)} (benign={len(split.test_normal)}, attack={len(split.test_attack)})"
    )
    print(f"unseen test nodes={census['unseen_test_nodes']}, unseen test edges={census['unseen_test_edges']}")


if __name__ == "__main__":
    main()
