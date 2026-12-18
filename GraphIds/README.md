# GraphINR-IDS — Paper Reproduction & MLOps Production Pipeline

Productionized, Google-Colab-ready MLOps implementation of **GraphINR-IDS**
([Deepanramkumar & Helen Sharmila, 2026](https://doi.org/10.1007/s44443-026-01260-x),
*GraphINR-IDS: Graph-Topology-Aware implicit neural reconstruction for zero-day intrusion detection in encrypted network traffic*; reference code: [Deepan777/GraphINR-IDS](https://github.com/Deepan777/GraphINR-IDS)).

```
paper ─► reproduce (UNSW-NB15 / CIC-IDS2017) ─► DVC pipeline ─► gate + @champion registry ─► NumPy FastAPI ─► Docker ─► CI ─► Render/HF ─► Evidently drift + burn-in recalibration
```

## Repository map

| Path | What it is |
|---|---|
| `papers/s44443-026-01260-x.pdf` | Published GraphINR-IDS paper |
| `docs/paper_card.md` | Paper-to-implementation & MLOps specification |
| `params.yaml` | All DVC-tracked settings (dataset, protocol, encryption tier `A`/`AB`/`ABC`, SIREN/HFD/GCM, training, scoring, gate) |
| `dvc.yaml` | 5-stage DVC pipeline: `prepare` → `baseline` → `train` → `evaluate` → `gate` |
| `src/features.py` | UNSW-NB15 / CIC-IDS2017 feature tiers, `RevGraph` Laplacian encoder + OOV slot, `TimeNormaliser`, `MinMax` (zero PyTorch) |
| `src/scoring.py` | Standardised top-$\kappa$ residual `Scorer`, benign quantile calibration, rolling-window aggregation, per-family & bootstrap metrics |
| `src/model.py` | PyTorch `GraphINRIDS` (`SpectralGraphEncoder`, `TemporalEncoder`, `SIRENNetwork`, `HFD`, `GCM`, `GraphINRLoss`) |
| `src/data_loader.py` | Auto-downloading corpus loader (`sample`, `unsw_nb15` via Kagglehub / HF `Mouwiya/UNSW-NB15`, `cic_ids2017` via HF `c01dsnap/CIC-IDS2017`) |
| `src/prepare.py` | Stage 1: builds mutually disjoint benign `train`/`val`/`cal` and `test` Parquet partitions |
| `src/baselines_lib.py` & `src/baseline.py` | Stage 2: 11 one-class detectors (Isolation Forest, LOF, OCSVM, Dense AE, LSTM-AE, Deep SVDD, DAGMM, MemAE, USAD, Transformer-AE, DDPM) |
| `src/train.py` | Stage 3: trains GraphINR-IDS, calibrates `Scorer`, logs MLflow pyfunc & exports `models/weights.npz` |
| `src/predictor.py` | Pure-NumPy inference & per-feature residual attribution (serving image needs no PyTorch) |
| `src/evaluate.py` | Stage 4: writes `metrics/eval.json` and per-family detection report `metrics/per_family.txt` |
| `src/gate.py` | Stage 5: enforces F1/AUROC/FPR & baseline-gap release gate and promotes `@champion` in MLflow |
| `app/main.py` | FastAPI service: `/`, `/health`, `/predict`, `/docs` with JSONL prediction logging |
| `monitoring/` | Traffic/drift simulator (`simulate_traffic.py`), Evidently drift report (`drift_report.py`), and label-free burn-in recalibration (`recalibrate.py`) |
| `scripts/reproduce/` | Full paper reproduction suite (`exp1`–`exp12`, `aggregate.py`, `figures.py`, `run_all.py`) |
| `scripts/colab_state.py` | Saves/restores MLflow DB, DVC cache, models, prepared data, and paper outputs on Google Drive |
| `notebooks/graphinr_ids_colab.ipynb` | One-click Google Colab notebook to reproduce the paper & MLOps workflow |
| `notebooks/ticketrouter_session.ipynb` | Session notebook for incremental MLOps workshop sessions in Colab |
| `deploy/` & `Dockerfile` | Light NumPy Docker serving container (`~90 MB` RAM) + Render / Hugging Face Space deployers |
| `Dockerfile.pipeline` & `docker-compose.yml` | Full CPU-PyTorch pipeline container (`dvc repro`, `pytest`) + Compose API/pipeline services |
| `.github/workflows/ci.yml` | Ruff lint → unit tests → sample `dvc repro` → API & NumPy/PyTorch parity tests → Docker smoke test |

## Reproducing the paper in Google Colab

1. Open [notebooks/graphinr_ids_colab.ipynb](notebooks/graphinr_ids_colab.ipynb) (or [notebooks/ticketrouter_session.ipynb](notebooks/ticketrouter_session.ipynb)) in Google Colab with a GPU runtime (T4 or better).
2. Run **Step 1 & 2** to install dependencies and automatically fetch **UNSW-NB15** (and optionally **CIC-IDS2017**).
3. Run **Step 3** (`!dvc repro`) for the end-to-end MLOps pipeline on Protocol I.
4. Run **Step 4** (`!python -m scripts.reproduce.run_all`) to execute all 12 paper experiments (`exp1`–`exp12`) and generate `results/summary_tables.md` + `figures/rev_fig*.png`.

## Quick start (local or Colab CLI)

```bash
pip install -r requirements.txt

# 1. Smoke run on synthetic sample flows (<30 seconds, offline / CI default)
python -m scripts.make_sample
dvc repro
dvc metrics show
pytest -q

# 2. Reproduce Protocol I on UNSW-NB15 (set data.source: unsw_nb15 in params.yaml)
#    (auto-downloads raw CSVs via kagglehub or Mouwiya/UNSW-NB15 on Hugging Face)
dvc repro

# 3. Evaluate encryption-observable feature subsets (set features.tier: A or AB)
dvc repro

# 4. Run full paper experiments (or pass --quick for 1-seed validation)
python -m scripts.reproduce.run_all --exp 1 2 5 6 7 8 10 11 12

# 5. Serve pure-NumPy API & monitor drift
uvicorn app.main:app --reload --port 8000
python -m monitoring.simulate_traffic --n 200
python -m monitoring.simulate_traffic --n 200 --drift
python -m monitoring.drift_report --tail 200

# 6. Recover from distribution shift via label-free burn-in recalibration (§6.4.1)
python -m monitoring.recalibrate --burn-in 1000
```

## Docker (serving & full pipeline)

Google Colab cannot run the Docker daemon, so Docker builds run locally (with Docker Desktop), in GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)), or on Render/HF Spaces.

```bash
# 1. Run the full DVC pipeline + tests inside Docker (no local Python/PyTorch/DVC needed)
docker compose --profile pipeline run --rm pipeline

# 2. Build and run the lean pure-NumPy serving image (requires trained models/ from step 1 or Colab)
docker build -t graphinr-ids:serve .
docker run -d -p 7860:7860 --name graphinr graphinr-ids:serve
curl -sf http://localhost:7860/health
curl -sf -X POST http://localhost:7860/predict -H "Content-Type: application/json" \
  -d '{"srcip":"10.0.1.1","dstip":"172.16.0.10","stime":1421927450,"features":{"dur":0.14,"sbytes":1100,"dbytes":2600,"Spkts":10,"Dpkts":12,"sttl":64,"dttl":60}}'

# Or launch with Docker Compose (persists logs/ for Evidently drift reports)
docker compose up -d api
```

## Notes on MLOps design & paper faithfulness

* **Benign-only training & calibration.** Every quantity (`MinMax`, `RevGraph`, `TimeNormaliser`, `GraphINRIDS`, residual `(mu_k, sigma_k)`, and threshold `tau`) is fitted strictly on benign partitions (`train`, `val`, `cal`), so every attack family at test time is unseen by construction.
* **Serving without PyTorch.** `src/train.py` exports `models/weights.npz` (including precomputed `gcm_node_features`, Laplacian `eigenvectors`, and `omega`). `src/predictor.py` runs identical inference in pure NumPy; `tests/test_api.py::test_numpy_matches_pytorch` verifies numerical parity (`atol=1e-4`).
* **MLflow 2 & 3 compatibility.** `src/train.py` and `deploy/stage.py` adapt automatically across MLflow 2.x and 3.x tracking/registry APIs.
* **Drift & recalibration.** Consistent with Section 6.4.1 of the paper, `monitoring/recalibrate.py` refreshes both per-feature residual statistics `(mu_k, sigma_k)` and quantile threshold `tau` on a benign burn-in window rather than threshold-only recalibration.
