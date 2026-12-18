"""Generate data/sample_flows.csv: synthetic UNSW-NB15-schema flows for CI and offline labs.

Produces 2,400 flows (1,600 benign + 800 attack across 5 unseen families) spanning
16 internal/external IP endpoints and two chronological capture windows so that
random splits, chronological splits, graph spectral encodings, and encryption
tiers can all be smoke-tested offline in under a minute.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import UNSW_RAW_COLS

CLIENTS = [f"10.0.1.{i}" for i in range(1, 13)]
SERVERS = ["172.16.0.10", "172.16.0.11", "172.16.0.12", "172.16.0.20"]
ATTACKERS = ["192.168.99.5", "192.168.99.8"]
ATTACK_FAMILIES = ["Exploits", "DoS", "Generic", "Fuzzers", "Reconnaissance"]


def _base_flow(rng: np.random.Generator, src: str, dst: str, stime: float, is_attack: bool, fam: str) -> dict:
    # Realistic multi-modal benign flow relationships across volume, timing, header & context
    mode = 0 if dst.endswith(".10") or dst.endswith(".11") else 1
    if mode == 0:  # web / API traffic
        spkts = int(rng.integers(6, 18))
        dpkts = int(rng.integers(6, 22))
        smean = float(rng.uniform(60, 140))
        dmean = float(rng.uniform(180, 620))
        dur = float(rng.uniform(0.02, 0.45))
        sttl, dttl = 64, 60
        swin, dwin = 255, 255
        tcprtt = float(rng.uniform(0.002, 0.015))
    else:  # file / telemetry traffic
        spkts = int(rng.integers(12, 32))
        dpkts = int(rng.integers(10, 28))
        smean = float(rng.uniform(140, 380))
        dmean = float(rng.uniform(80, 240))
        dur = float(rng.uniform(0.10, 1.20))
        sttl, dttl = 64, 62
        swin, dwin = 255, 255
        tcprtt = float(rng.uniform(0.004, 0.025))

    sbytes = int(round(spkts * smean))
    dbytes = int(round(dpkts * dmean))
    sload = (sbytes * 8.0) / max(dur, 1e-4)
    dload = (dbytes * 8.0) / max(dur, 1e-4)
    synack = tcprtt * float(rng.uniform(0.4, 0.6))
    ackdat = tcprtt - synack
    sintpkt = dur / max(spkts, 1) * 1000.0
    dintpkt = dur / max(dpkts, 1) * 1000.0
    sjit = sintpkt * float(rng.uniform(0.05, 0.25))
    djit = dintpkt * float(rng.uniform(0.05, 0.25))
    sloss, dloss = 0, 0
    trans_depth = 1 if mode == 0 else 0
    res_bdy_len = int(dbytes * 0.4) if mode == 0 else 0
    ct_flw_http = 1 if mode == 0 else 0
    ct_srv_src = int(rng.integers(1, 6))
    ct_srv_dst = int(rng.integers(1, 6))

    if is_attack:
        if fam == "DoS":
            spkts *= int(rng.integers(12, 25))
            sbytes = int(spkts * float(rng.uniform(400, 900)))
            sload *= 20.0
            dur *= 0.25
            sttl = 254
            ct_srv_src = int(rng.integers(20, 45))
            ct_srv_dst = int(rng.integers(20, 45))
        elif fam == "Exploits":
            sbytes *= int(rng.integers(8, 16))
            smean *= 4.5
            sloss = int(rng.integers(4, 15))
            dloss = int(rng.integers(3, 12))
            tcprtt *= 8.0
            synack *= 8.0
            ackdat *= 8.0
            trans_depth = int(rng.integers(3, 8))
            sttl = 254
        elif fam == "Generic":
            spkts = int(rng.integers(2, 4))
            dpkts = 0
            sbytes = int(rng.integers(900, 2200))
            dbytes = 0
            dmean = 0.0
            dload = 0.0
            dttl = 0
            dwin = 0
            sttl = 254
            ct_srv_dst = int(rng.integers(25, 60))
        elif fam == "Fuzzers":
            sjit *= 18.0
            djit *= 16.0
            sintpkt *= 12.0
            sloss = int(rng.integers(5, 20))
            sbytes = int(sbytes * 3.5)
            sttl = 128
        elif fam == "Reconnaissance":
            spkts = 2
            dpkts = 2
            sbytes = 112
            dbytes = 88
            smean = 56.0
            dmean = 44.0
            dur = 0.0005
            sload = (sbytes * 8.0) / dur
            ct_srv_dst = int(rng.integers(30, 70))
            sttl = 254

    row = {c: 0 for c in UNSW_RAW_COLS}
    row.update({
        "srcip": src,
        "sport": int(rng.integers(1024, 65000)),
        "dstip": dst,
        "dsport": 80 if mode == 0 else 443,
        "proto": "tcp",
        "state": "FIN" if not is_attack else "REQ",
        "dur": round(dur, 6),
        "sbytes": sbytes,
        "dbytes": dbytes,
        "sttl": sttl,
        "dttl": dttl,
        "sloss": sloss,
        "dloss": dloss,
        "service": "http" if mode == 0 else "ssl",
        "Sload": round(sload, 3),
        "Dload": round(dload, 3),
        "Spkts": spkts,
        "Dpkts": dpkts,
        "swin": swin,
        "dwin": dwin,
        "stcpb": int(rng.integers(1000, 999999)),
        "dtcpb": int(rng.integers(1000, 999999)),
        "smeansz": round(smean, 2),
        "dmeansz": round(dmean, 2),
        "trans_depth": trans_depth,
        "res_bdy_len": res_bdy_len,
        "Sjit": round(sjit, 4),
        "Djit": round(djit, 4),
        "Stime": round(stime, 3),
        "Ltime": round(stime + dur, 3),
        "Sintpkt": round(sintpkt, 4),
        "Dintpkt": round(dintpkt, 4),
        "tcprtt": round(tcprtt, 6),
        "synack": round(synack, 6),
        "ackdat": round(ackdat, 6),
        "is_sm_ips_ports": 0,
        "ct_state_ttl": 1 if not is_attack else 3,
        "ct_flw_http_mthd": ct_flw_http,
        "is_ftp_login": 0,
        "ct_ftp_cmd": 0,
        "ct_srv_src": ct_srv_src,
        "ct_srv_dst": ct_srv_dst,
        "ct_dst_ltm": ct_srv_dst,
        "ct_src_ltm": ct_srv_src,
        "ct_src_dport_ltm": max(1, ct_srv_src // 2),
        "ct_dst_sport_ltm": max(1, ct_srv_dst // 2),
        "ct_dst_src_ltm": max(1, min(ct_srv_src, ct_srv_dst)),
        "attack_cat": fam if is_attack else "Normal",
        "Label": 1 if is_attack else 0,
    })
    return row


def main(n_benign: int = 1600, n_attack: int = 800, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    t_base_1 = 1421927400.0  # Jan 22, 2015 campaign window
    t_base_2 = 1424220000.0  # +26 days window (supports Protocol II smoke runs)
    rows = []

    for i in range(n_benign):
        src = str(rng.choice(CLIENTS))
        dst = str(rng.choice(SERVERS))
        base = t_base_1 if i < int(n_benign * 0.75) else t_base_2
        stime = base + float(rng.uniform(0.0, 2700.0))
        rows.append(_base_flow(rng, src, dst, stime, is_attack=False, fam="Normal"))

    for i in range(n_attack):
        fam = ATTACK_FAMILIES[i % len(ATTACK_FAMILIES)]
        src = str(rng.choice(CLIENTS if i % 4 != 0 else ATTACKERS))
        dst = str(rng.choice(SERVERS))
        base = t_base_1 if i < int(n_attack * 0.5) else t_base_2
        stime = base + float(rng.uniform(0.0, 2700.0))
        rows.append(_base_flow(rng, src, dst, stime, is_attack=True, fam=fam))

    Path("data").mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=UNSW_RAW_COLS)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out_path = Path("data/sample_flows.csv")
    df.to_csv(out_path, index=False)
    print(f"wrote {len(df)} synthetic flows to {out_path}")


if __name__ == "__main__":
    main()
