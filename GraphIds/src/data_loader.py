"""Dataset downloading, caching, and protocol splitting for GraphINR-IDS.

Supports:
  - sample: offline synthetic flows in data/sample_flows.csv (for CI & smoke tests)
  - unsw_nb15: raw UNSW-NB15_1..4.csv (local -> Kagglehub mrwellplease/unsw-nb15 -> HF Mouwiya/UNSW-NB15)
  - unsw_nb15_hf: direct Hugging Face Mouwiya/UNSW-NB15 (retains srcip, dstip, Stime)
  - cic_ids2017: 8 capture-day CSVs (local -> HF c01dsnap/CIC-IDS2017)
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.features import (
    CIC_FEATURES,
    CIC_FILES_ORDER,
    UNSW_FEATURES,
    UNSW_RAW_COLS,
    canon_unsw_label,
)

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")


@dataclass
class Split:
    """Mutually disjoint benign train/val/cal and test partitions."""

    name: str
    train: np.ndarray
    val: np.ndarray
    cal: np.ndarray
    test_normal: np.ndarray
    test_attack: np.ndarray
    protocol: str = "random"
    meta: Dict = field(default_factory=dict)

    @property
    def test(self) -> np.ndarray:
        return np.concatenate([self.test_normal, self.test_attack])


def _extract_unsw_from_df(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    df = df.copy()
    df["srcip"] = df["srcip"].astype(str).str.strip().str.lstrip("\ufeff")
    df["dstip"] = df["dstip"].astype(str).str.strip()
    m = np.zeros((len(df), len(UNSW_FEATURES)), dtype=np.float32)
    for j, c in enumerate(UNSW_FEATURES):
        m[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    features = np.nan_to_num(m, nan=0.0, posinf=1e10, neginf=-1e10)
    labels = np.array([canon_unsw_label(v) for v in df["attack_cat"].to_numpy()], dtype=object)
    stime = pd.to_numeric(df["Stime"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    return {
        "features": features,
        "labels": labels,
        "src_ips": df["srcip"].to_numpy().astype(object),
        "dst_ips": df["dstip"].to_numpy().astype(object),
        "stime": stime,
        "is_normal": (labels == "Normal"),
    }


def _try_download_unsw_kaggle(target_dir: Path) -> bool:
    """Try fetching raw UNSW-NB15_1..4.csv anonymously via kagglehub."""
    try:
        import kagglehub
    except ImportError:
        return False
    try:
        dl_path = Path(kagglehub.dataset_download("mrwellplease/unsw-nb15"))
    except Exception as exc:
        print(f"[DATA] kagglehub download unavailable ({exc}); will check Hugging Face fallback.")
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    for i in range(1, 5):
        fname = f"UNSW-NB15_{i}.csv"
        candidates = list(dl_path.rglob(fname))
        if candidates:
            dst = target_dir / fname
            if not dst.exists():
                shutil.copy2(candidates[0], dst)
            found += 1
    return found == 4


def load_unsw_hf_corpus(max_rows: int = 600000, verbose: bool = True) -> Dict:
    """Load UNSW-NB15 from Hugging Face Mouwiya/UNSW-NB15 (retains srcip, dstip, Stime)."""
    cache = CACHE_DIR / f"unsw_hf_{max_rows}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if verbose:
            print(f"[DATA] UNSW-HF corpus from cache: {d['features'].shape[0]:,} flows")
        return {k: d[k] for k in d.files}

    from datasets import load_dataset

    if verbose:
        print("[DATA] Downloading Mouwiya/UNSW-NB15 from Hugging Face...")
    ds = load_dataset("Mouwiya/UNSW-NB15", split="train")
    df = ds.to_pandas()
    if max_rows and len(df) > max_rows:
        # Preserve representation across both capture campaigns when subsampling
        # by taking balanced head slices across ordered timestamps if unsorted.
        df = df.sort_values("Stime", kind="stable").reset_index(drop=True)
        # Keep up to max_rows evenly spanning both campaigns
        step = max(1, len(df) // max_rows)
        df = df.iloc[::step].head(max_rows).reset_index(drop=True)
    out = _extract_unsw_from_df(df)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    if verbose:
        n_flows = out["features"].shape[0]
        n_norm = int(out["is_normal"].sum())
        print(f"[DATA] UNSW-HF corpus built: {n_flows:,} flows, {n_norm:,} benign")
    return out


def load_unsw_corpus(rows_per_file: int = 150000, verbose: bool = True, allow_download: bool = True) -> Dict:
    """Load UNSW-NB15 raw CSVs (matching the paper's 4 x 150k = 600k row corpus)."""
    cache = CACHE_DIR / f"unsw_corpus_{rows_per_file}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if verbose:
            print(f"[DATA] UNSW corpus from cache: {d['features'].shape[0]:,} flows")
        return {k: d[k] for k in d.files}

    unsw_dir = Path(os.getenv("UNSW_DIR", DATA_DIR / "UNSW_NB15"))
    raw_files = [unsw_dir / f"UNSW-NB15_{i}.csv" for i in range(1, 5)]
    if not all(p.exists() for p in raw_files):
        if allow_download and _try_download_unsw_kaggle(unsw_dir):
            pass
        elif allow_download:
            return load_unsw_hf_corpus(max_rows=rows_per_file * 4, verbose=verbose)
        else:
            missing = [str(p) for p in raw_files if not p.exists()]
            raise FileNotFoundError(f"Missing UNSW-NB15 raw CSV files: {missing}")

    feats, labels, srcs, dsts, stimes = [], [], [], [], []
    for i, path in enumerate(raw_files, start=1):
        df = pd.read_csv(
            path,
            header=None,
            names=UNSW_RAW_COLS,
            encoding="latin-1",
            low_memory=False,
            nrows=rows_per_file,
        )
        if str(df.iloc[0]["srcip"]).strip() == "srcip":
            df = df.iloc[1:].reset_index(drop=True)
        part = _extract_unsw_from_df(df)
        feats.append(part["features"])
        labels.append(part["labels"])
        srcs.append(part["src_ips"])
        dsts.append(part["dst_ips"])
        stimes.append(part["stime"])
        if verbose:
            print(f"  loaded UNSW-NB15_{i}.csv: {len(df):,} rows")

    out = {
        "features": np.concatenate(feats, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "src_ips": np.concatenate(srcs, axis=0),
        "dst_ips": np.concatenate(dsts, axis=0),
        "stime": np.concatenate(stimes, axis=0),
    }
    out["is_normal"] = (out["labels"] == "Normal")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    if verbose:
        print(f"[DATA] UNSW corpus built: {out['features'].shape[0]:,} flows, {int(out['is_normal'].sum()):,} benign")
    return out


def _try_download_cic_hf(target_dir: Path) -> bool:
    """Download CIC-IDS2017 MachineLearningCSV files from Hugging Face c01dsnap/CIC-IDS2017."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in CIC_FILES_ORDER:
        dst = target_dir / fname
        if not dst.exists():
            print(f"[DATA] Downloading {fname} from c01dsnap/CIC-IDS2017...")
            cached = hf_hub_download(repo_id="c01dsnap/CIC-IDS2017", filename=fname, repo_type="dataset")
            shutil.copy2(cached, dst)
    return all((target_dir / f).exists() for f in CIC_FILES_ORDER)


def load_cic_corpus(verbose: bool = True, allow_download: bool = True) -> Dict:
    """Load CIC-IDS2017 in capture-day order (graph & time coordinates inert)."""
    cache = CACHE_DIR / "cic_corpus.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if verbose:
            print(f"[DATA] CIC-IDS2017 corpus from cache: {d['features'].shape[0]:,} flows")
        return {k: d[k] for k in d.files}

    cic_dir = Path(os.getenv("CIC_DIR", DATA_DIR / "CIC-IDS2017"))
    if not all((cic_dir / f).exists() for f in CIC_FILES_ORDER):
        if not (allow_download and _try_download_cic_hf(cic_dir)):
            raise FileNotFoundError(f"Missing CIC-IDS2017 CSVs in {cic_dir}")

    feats, labels, day = [], [], []
    for day_idx, fname in enumerate(CIC_FILES_ORDER):
        path = cic_dir / fname
        df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        missing = [c for c in CIC_FEATURES if c not in df.columns]
        if missing:
            raise RuntimeError(f"{fname}: missing feature columns {missing}")

        m = np.zeros((len(df), len(CIC_FEATURES)), dtype=np.float32)
        for j, c in enumerate(CIC_FEATURES):
            m[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        feats.append(np.nan_to_num(m, nan=0.0, posinf=1e10, neginf=-1e10))

        lab = df["Label"].astype(str).str.strip().to_numpy()
        lab = np.where(np.isin(lab, ["BENIGN", "Benign"]), "Normal", lab).astype(object)
        labels.append(lab)
        day.append(np.full(len(df), day_idx, dtype=np.int16))
        if verbose:
            print(f"  loaded {fname}: {len(df):,} rows")

    n_total = sum(len(x) for x in feats)
    const = np.array(["endpoint"] * n_total, dtype=object)
    out = {
        "features": np.concatenate(feats, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "src_ips": const,
        "dst_ips": const.copy(),
        "stime": np.zeros(n_total, dtype=np.float64),
        "day": np.concatenate(day, axis=0),
    }
    out["is_normal"] = (out["labels"] == "Normal")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    if verbose:
        print(
            f"[DATA] CIC corpus built: {out['features'].shape[0]:,} flows, "
            f"{int(out['is_normal'].sum()):,} benign"
        )
    return out


def load_sample_corpus(path: Path = DATA_DIR / "sample_flows.csv") -> Dict:
    """Load the synthetic UNSW-schema flow sample for offline tests & CI."""
    df = pd.read_csv(path, keep_default_na=False)
    return _extract_unsw_from_df(df)


def load_corpus(source: str, rows_per_file: int = 150000, verbose: bool = True) -> Dict:
    if source == "sample":
        return load_sample_corpus()
    if source == "unsw_nb15":
        return load_unsw_corpus(rows_per_file=rows_per_file, verbose=verbose)
    if source == "unsw_nb15_hf":
        return load_unsw_hf_corpus(max_rows=rows_per_file * 4, verbose=verbose)
    if source == "cic_ids2017":
        return load_cic_corpus(verbose=verbose)
    raise ValueError(f"Unknown data.source={source!r}")


def make_random_split(
    corpus: Dict,
    seed: int,
    n_train: int = 64000,
    n_val: int = 5000,
    n_cal: int = 5000,
    n_test_normal: int = 6000,
    n_attack: int = 25000,
) -> Split:
    """Protocol I: random benign-only train/val/cal; all sampled attacks go to test."""
    rng = np.random.default_rng(seed)
    normal_idx = np.where(corpus["is_normal"])[0]
    attack_idx = np.where(~corpus["is_normal"])[0]
    rng.shuffle(normal_idx)
    rng.shuffle(attack_idx)

    need = n_train + n_val + n_cal + n_test_normal
    if len(normal_idx) < need:
        # Scale down proportionally for smaller corpora (e.g. sample_flows)
        total = len(normal_idx)
        n_train = max(1, int(total * 0.72))
        n_val = max(1, int(total * 0.08))
        n_cal = max(1, int(total * 0.08))
        n_test_normal = max(1, total - n_train - n_val - n_cal)
        need = n_train + n_val + n_cal + n_test_normal

    a, b, c = n_train, n_train + n_val, n_train + n_val + n_cal
    return Split(
        name=f"random_s{seed}",
        train=normal_idx[:a],
        val=normal_idx[a:b],
        cal=normal_idx[b:c],
        test_normal=normal_idx[c:need],
        test_attack=attack_idx[: min(n_attack, len(attack_idx))],
        protocol="random",
        meta={"seed": seed},
    )


def make_chronological_split(
    corpus: Dict,
    seed: int = 0,
    n_test_normal: int = 20000,
    n_test_attack: int = 40000,
    n_train: int = 64000,
    n_val: int = 5000,
    n_cal: int = 5000,
) -> Split:
    """Protocol II: UNSW-NB15 cross-session chronological split at largest time gap."""
    rng = np.random.default_rng(seed)
    t = corpus["stime"]
    is_norm = corpus["is_normal"]

    order = np.sort(np.unique(t))
    gaps = np.diff(order)
    cut = float(order[int(np.argmax(gaps))])

    early = np.where((t <= cut) & is_norm)[0]
    early = early[np.argsort(t[early], kind="stable")]
    n = len(early)
    n_tr = min(n_train, int(n * 0.75))
    n_va = min(n_val, int(n * 0.12))
    n_ca = min(n_cal, n - n_tr - n_va)
    train = early[:n_tr]
    val = early[n_tr : n_tr + n_va]
    cal = early[n_tr + n_va : n_tr + n_va + n_ca]

    late_n = np.where((t > cut) & is_norm)[0]
    late_a = np.where((t > cut) & (~is_norm))[0]
    rng.shuffle(late_n)
    rng.shuffle(late_a)

    return Split(
        name="chronological",
        train=train,
        val=val,
        cal=cal,
        test_normal=late_n[: min(n_test_normal, len(late_n))],
        test_attack=late_a[: min(n_test_attack, len(late_a))],
        protocol="chronological (session 1 -> session 2)",
        meta={"session_cut_epoch": cut, "seed": seed},
    )


def make_cic_chronological_split(
    corpus: Dict,
    seed: int = 0,
    max_train: int = 64000,
    max_val: int = 5000,
    max_cal: int = 5000,
    max_test_normal: int = 20000,
    max_test_attack: int = 40000,
) -> Split:
    """Protocol III: CIC-IDS2017 Monday benign -> Tue-Fri test split."""
    rng = np.random.default_rng(seed)
    day = corpus["day"]
    is_norm = corpus["is_normal"]

    mon = np.sort(np.where((day == 0) & is_norm)[0])
    n = len(mon)
    n_tr = min(max_train, int(n * 0.75))
    n_va = min(max_val, int(n * 0.10))
    n_ca = min(max_cal, int(n * 0.10))
    train, val, cal = mon[:n_tr], mon[n_tr : n_tr + n_va], mon[n_tr + n_va : n_tr + n_va + n_ca]

    later_norm = np.where((day > 0) & is_norm)[0]
    later_atk = np.where((day > 0) & (~is_norm))[0]
    rng.shuffle(later_norm)
    rng.shuffle(later_atk)

    return Split(
        name="cic_chronological",
        train=train,
        val=val,
        cal=cal,
        test_normal=later_norm[: min(max_test_normal, len(later_norm))],
        test_attack=later_atk[: min(max_test_attack, len(later_atk))],
        protocol="chronological (Monday -> Tue-Fri)",
        meta={"seed": seed},
    )


def make_split(corpus: Dict, source: str, protocol: str, p: Optional[dict] = None) -> Split:
    """Dispatch split creation from params.yaml data config."""
    p = p or {}
    seed = int(p.get("seed", 0))
    n_train = int(p.get("n_train", 64000))
    n_val = int(p.get("n_val", 5000))
    n_cal = int(p.get("n_cal", 5000))
    n_test_normal = int(p.get("n_test_normal", 6000))
    n_test_attack = int(p.get("n_test_attack", 25000))

    if source == "cic_ids2017":
        return make_cic_chronological_split(
            corpus,
            seed=seed,
            max_train=n_train,
            max_val=n_val,
            max_cal=n_cal,
            max_test_normal=max(n_test_normal, 20000) if protocol == "chronological" else n_test_normal,
            max_test_attack=max(n_test_attack, 40000) if protocol == "chronological" else n_test_attack,
        )
    if protocol == "chronological":
        return make_chronological_split(
            corpus,
            seed=seed,
            n_train=n_train,
            n_val=n_val,
            n_cal=n_cal,
            n_test_normal=n_test_normal,
            n_test_attack=n_test_attack,
        )
    return make_random_split(
        corpus,
        seed=seed,
        n_train=n_train,
        n_val=n_val,
        n_cal=n_cal,
        n_test_normal=n_test_normal,
        n_attack=n_test_attack,
    )


def describe_split(corpus: Dict, split: Split) -> Dict:
    """Census of partition sizes and topological novelty in test flows."""
    src, dst = corpus["src_ips"], corpus["dst_ips"]
    tr_nodes = set(np.unique(np.concatenate([src[split.train], dst[split.train]])))
    te = split.test
    te_nodes = set(np.unique(np.concatenate([src[te], dst[te]])))
    tr_edges = set(zip(src[split.train], dst[split.train]))
    te_edges = set(zip(src[te], dst[te]))
    unseen_nodes = te_nodes - tr_nodes
    flows_unseen_node = int(sum((a in unseen_nodes) or (b in unseen_nodes) for a, b in zip(src[te], dst[te])))
    flows_unseen_edge = int(sum((a, b) not in tr_edges for a, b in zip(src[te], dst[te])))
    return {
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_cal": int(len(split.cal)),
        "n_test_normal": int(len(split.test_normal)),
        "n_test_attack": int(len(split.test_attack)),
        "train_nodes": len(tr_nodes),
        "test_nodes": len(te_nodes),
        "unseen_test_nodes": len(unseen_nodes),
        "train_edges": len(tr_edges),
        "test_edges": len(te_edges),
        "unseen_test_edges": len(te_edges - tr_edges),
        "test_flows_on_unseen_node": flows_unseen_node,
        "test_flows_on_unseen_edge": flows_unseen_edge,
        "protocol": split.protocol,
    }
