"""Graph, temporal, and flow-feature encoders for GraphINR-IDS (NumPy-first).

This module intentionally avoids top-level PyTorch or SciPy imports so lightweight
serving containers (src/predictor.py + app/main.py) can run using only NumPy.
SciPy sparse eigensolvers are imported lazily only during graph fitting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

UNSW_RAW_COLS: List[str] = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes",
    "dbytes", "sttl", "dttl", "sloss", "dloss", "service", "Sload", "Dload",
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt",
    "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
    "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "attack_cat", "Label",
]

# The 36 features used by GraphINR-IDS in the exact published order (Table 3).
UNSW_FEATURES: List[str] = [
    "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss", "Sload",
    "Dload", "Spkts", "Dpkts", "swin", "dwin", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Sintpkt", "Dintpkt",
    "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm",
]

UNSW_FEATURE_GROUPS: Dict[str, List[str]] = {
    "volume": ["sbytes", "dbytes", "Spkts", "Dpkts", "smeansz", "dmeansz", "Sload", "Dload"],
    "timing": ["dur", "Sjit", "Djit", "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat"],
    "header": ["sttl", "dttl", "swin", "dwin", "sloss", "dloss"],
    "application": ["trans_depth", "res_bdy_len", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"],
    "connection": [
        "is_sm_ips_ports", "ct_state_ttl", "ct_srv_src", "ct_srv_dst",
        "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    ],
}

# Observability tiers under encryption (Section 5.1, Table 3).
TIER_C_APPLICATION: List[str] = [
    "trans_depth", "res_bdy_len", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
]
TIER_B_TCP_HEADER: List[str] = [
    "swin", "dwin", "tcprtt", "synack", "ackdat", "sloss", "dloss",
]

UNSW_TIERS: Dict[str, List[str]] = {
    "A": [f for f in UNSW_FEATURES if f not in TIER_C_APPLICATION + TIER_B_TCP_HEADER],
    "AB": [f for f in UNSW_FEATURES if f not in TIER_C_APPLICATION],
    "ABC": list(UNSW_FEATURES),
}

CIC_FEATURES: List[str] = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std",
]

CIC_FILES_ORDER: List[str] = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]


def get_feature_names(tier: str = "ABC", source: str = "unsw") -> List[str]:
    """Return ordered flow feature names for a dataset and observability tier."""
    if source == "cic_ids2017":
        return list(CIC_FEATURES)
    key = tier.upper().replace("+", "")
    if key not in UNSW_TIERS:
        raise ValueError(f"Unknown feature tier {tier!r}; expected one of {list(UNSW_TIERS)}")
    return list(UNSW_TIERS[key])


def canon_unsw_label(v) -> str:
    """Canonicalize UNSW-NB15 attack_cat label values."""
    s = str(v).strip()
    if s.lower() in {"", "nan", "none", "normal", "benign", "0"}:
        return "Normal"
    s = " ".join(s.split())
    return {"Backdoors": "Backdoor"}.get(s, s)


class RevGraph:
    """Communication graph and spectral encoding built from benign fitting flows.

    Node index 0 is reserved as an explicit out-of-vocabulary (OOV) slot whose
    spectral coordinate is the zero vector (Section 4.2, Eq. 9-10).
    """

    OOV = 0

    def __init__(self, spectral_k: int = 32, max_nodes: int = 10000):
        self.k = spectral_k
        self.max_nodes = max_nodes
        self.ip_to_idx: Dict[str, int] = {}
        self.eigenvectors: Optional[np.ndarray] = None
        self.eigenvalues: Optional[np.ndarray] = None
        self.num_nodes = 0
        self.edge_index: Optional[np.ndarray] = None

    def fit(self, src: np.ndarray, dst: np.ndarray, verbose: bool = True) -> "RevGraph":
        from scipy.sparse import csr_matrix

        src_arr = np.asarray(src, dtype=str)
        dst_arr = np.asarray(dst, dtype=str)
        ips = np.unique(np.concatenate([src_arr, dst_arr]))
        if len(ips) > self.max_nodes - 1:
            cnt: Dict[str, int] = {}
            for ip in np.concatenate([src_arr, dst_arr]):
                cnt[ip] = cnt.get(ip, 0) + 1
            ips = np.array(sorted(cnt, key=cnt.get, reverse=True)[: self.max_nodes - 1])

        self.ip_to_idx = {str(ip): i + 1 for i, ip in enumerate(ips)}
        self.num_nodes = len(ips) + 1

        counts: Dict[Tuple[int, int], int] = {}
        for a, b in zip(src_arr, dst_arr):
            i, j = self.ip_to_idx.get(str(a)), self.ip_to_idx.get(str(b))
            if i is not None and j is not None:
                counts[(i, j)] = counts.get((i, j), 0) + 1

        rows, cols, w = [], [], []
        for (i, j), c in counts.items():
            rows += [i, j]
            cols += [j, i]
            w += [float(c), float(c)]
        A = csr_matrix((w, (rows, cols)), shape=(self.num_nodes, self.num_nodes))
        if counts:
            self.edge_index = np.array([[i for i, _ in counts], [j for _, j in counts]], dtype=np.int64)
        else:
            self.edge_index = np.zeros((2, 0), dtype=np.int64)
        self._spectral(A)
        self.eigenvectors[self.OOV, :] = 0.0
        # Sign disambiguation on non-OOV entries: largest-magnitude entry made positive (Lim et al., 2023).
        for c in range(self.eigenvectors.shape[1]):
            idx = int(np.argmax(np.abs(self.eigenvectors[:, c])))
            if self.eigenvectors[idx, c] < 0:
                self.eigenvectors[:, c] *= -1
        if verbose:
            print(
                f"[GRAPH] nodes={self.num_nodes - 1} (+1 OOV), "
                f"edges={len(counts)}, K={self.eigenvectors.shape[1]}"
            )
        return self

    def _spectral(self, A) -> None:
        N = self.num_nodes
        Ad = A.toarray().astype(np.float64)
        Ad = (Ad + Ad.T) / 2.0
        deg = Ad.sum(axis=1)
        deg[deg == 0] = 1.0
        dis = 1.0 / np.sqrt(deg)
        L = np.eye(N) - (dis[:, None] * Ad * dis[None, :])
        L = (L + L.T) / 2.0

        k = min(self.k, max(1, N - 2))
        if N < 512 or N <= k + 2:
            vals, vecs = np.linalg.eigh(L)
            o = np.argsort(vals)
            vals, vecs = vals[o], vecs[:, o]
        else:
            from scipy.sparse import csr_matrix
            from scipy.sparse.linalg import eigsh

            try:
                vals, vecs = eigsh(csr_matrix(L), k=k + 1, which="SM", tol=1e-6)
                o = np.argsort(vals)
                vals, vecs = vals[o], vecs[:, o]
            except Exception:
                vals, vecs = np.linalg.eigh(L)
                o = np.argsort(vals)
                vals, vecs = vals[o], vecs[:, o]

        upper = min(k + 1, vecs.shape[1])
        vals, vecs = vals[1:upper], vecs[:, 1:upper]
        if vecs.shape[1] == 0:
            vecs = np.zeros((N, 1))
            vals = np.zeros(1)

        if vecs.shape[1] < self.k:
            pad = self.k - vecs.shape[1]
            vecs = np.pad(vecs, ((0, 0), (0, pad)))
            vals = np.pad(vals, (0, pad))

        self.eigenvectors = vecs.astype(np.float32)
        self.eigenvalues = vals.astype(np.float32)

    def index(self, ips) -> np.ndarray:
        return np.array([self.ip_to_idx.get(str(ip), self.OOV) for ip in ips], dtype=np.int64)

    def oov_mask(self, src, dst) -> np.ndarray:
        return np.array(
            [(str(a) not in self.ip_to_idx) or (str(b) not in self.ip_to_idx) for a, b in zip(src, dst)],
            dtype=bool,
        )

    @staticmethod
    def encode_pairs(eigenvectors: np.ndarray, src_idx: np.ndarray, dst_idx: np.ndarray) -> np.ndarray:
        """Pure-NumPy PE(v_i, v_j) = [p(v_i) || p(v_j) || p(v_i) * p(v_j)]."""
        u_src = eigenvectors[src_idx]
        u_dst = eigenvectors[dst_idx]
        return np.concatenate([u_src, u_dst, u_src * u_dst], axis=1).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "spectral_k": int(self.k),
            "max_nodes": int(self.max_nodes),
            "num_nodes": int(self.num_nodes),
            "ip_to_idx": self.ip_to_idx,
        }

    @classmethod
    def from_dict(cls, d: dict, eigenvectors: Optional[np.ndarray] = None) -> "RevGraph":
        g = cls(spectral_k=d["spectral_k"], max_nodes=d.get("max_nodes", 10000))
        g.num_nodes = d["num_nodes"]
        g.ip_to_idx = {str(k): int(v) for k, v in d["ip_to_idx"].items()}
        g.eigenvectors = eigenvectors
        return g


@dataclass
class TimeNormaliser:
    """Min-max timestamp normalisation against the benign fitting window (Eq. 11)."""

    t0: float = 0.0
    span: float = 1.0
    clip: bool = False

    @classmethod
    def fit(cls, t_train: np.ndarray, clip: bool = False) -> "TimeNormaliser":
        t_arr = np.asarray(t_train, dtype=np.float64)
        t0 = float(np.min(t_arr))
        span = float(np.max(t_arr) - t0)
        return cls(t0=t0, span=span if span > 0 else 1.0, clip=clip)

    def __call__(self, t, clip: Optional[bool] = None) -> np.ndarray:
        do_clip = self.clip if clip is None else clip
        z = (np.asarray(t, dtype=np.float64) - self.t0) / self.span
        if do_clip:
            z = np.clip(z, 0.0, 1.0)
        return z.astype(np.float32)

    def to_dict(self) -> dict:
        return {"t0": float(self.t0), "span": float(self.span), "clip": bool(self.clip)}

    @classmethod
    def from_dict(cls, d: dict) -> "TimeNormaliser":
        return cls(t0=float(d["t0"]), span=float(d["span"]), clip=bool(d.get("clip", False)))


class MinMax:
    """Min-max feature scaler fitted on benign training flows; test values clipped to [0, 1]."""

    def __init__(self, lo: Optional[np.ndarray] = None, rng: Optional[np.ndarray] = None):
        self.lo = lo
        self.rng = rng

    def fit(self, X: np.ndarray) -> "MinMax":
        X_arr = np.asarray(X, dtype=np.float32)
        self.lo = X_arr.min(axis=0)
        hi = X_arr.max(axis=0)
        r = hi - self.lo
        r[r == 0] = 1.0
        self.rng = r
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.clip((X_arr - self.lo) / self.rng, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {"lo": self.lo.tolist(), "rng": self.rng.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "MinMax":
        return cls(
            lo=np.asarray(d["lo"], dtype=np.float32),
            rng=np.asarray(d["rng"], dtype=np.float32),
        )


def compute_temporal_omega(
    num_frequencies: int = 16,
    freq_min: float = 1.0,
    freq_max: float = 10000.0,
) -> np.ndarray:
    """Log-linearly spaced angular frequencies 2*pi*f_l for TE(t) (Eq. 12)."""
    log_freqs = np.linspace(math.log(freq_min), math.log(freq_max), num_frequencies, dtype=np.float64)
    return (2.0 * math.pi * np.exp(log_freqs)).astype(np.float32)


def encode_time_np(t_norm: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Pure-NumPy multi-frequency sinusoidal temporal encoding (Eq. 12)."""
    t_col = np.asarray(t_norm, dtype=np.float32).reshape(-1, 1)
    phase = t_col * omega.reshape(1, -1)
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)
