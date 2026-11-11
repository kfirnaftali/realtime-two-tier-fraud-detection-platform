# Real-Time Behavioral Fraud Detection Platform (Part I / Phase 1)

A low-cost, low-latency real-time behavioral fraud detection platform combining **Cloud Dataflow / Apache Beam** 5-minute stateful session windows, an in-worker **LightGBM** CPU fast-path triage engine, and a single-step **DiffusionGemma** (`nvidia/diffusiongemma-26B-A4B-it-NVFP4`) 4-slot semantic unmasking smart-path.

## Architecture Overview

1. **Stage 0 — Hot-Graph Quarantine Lookup**: Immediate CPU fast-path `BLOCK_AND_LOCK` (`$0` GPU) for repeat hits from quarantined `device_id`s and linked entities.
2. **Stage 1 — 5-Minute `device_id` Stateful Window**: Computes composite key permutations (`device_id#user_id`, `card_bin#device_id`, `geo_asn#device_id`) and `session_event_sequence`.
3. **Stage 2 — In-Worker `LightGBM` CPU Triage**: Self-contained `< 50 MB` model scoring 20 tabular/window features on CPU (`p50 <= 1.5 ms`, `p99 <= 2.5 ms`), offloading ~82% of traffic at `$0` GPU cost.
4. **Stage 3/4 — `DiffusionGemma` 4-Slot Smart-Path**: Single-step discrete diffusion unmasking across `q0` (Risk Severity), `q1` (Inline Action), `q2` (Taxonomy Code), and `q3` (State & Storage Routing), plus live natural-language zero-day policy injection (`< 5.0s` TTL).

## Local Development Setup

```bash
/usr/local/google/home/kfirnaftali/.pyenv/versions/3.12.13/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-build-isolation --no-deps
.venv/bin/pip check
.venv/bin/pytest tests/test_schemas_and_lgbm.py -v
```

## Running Locally (Zero-Cost CPU + Harness Mode)

1. **Command Center UI & API**:
   ```bash
   .venv/bin/uvicorn monitoring_app.app:app --host 127.0.0.1 --port 8080
   ```
   Open `http://127.0.0.1:8080` to inspect the Window & Telemetry Inspector, LightGBM vs. DiffusionGemma comparison card, 11-KPI FinOps scorecard, 1-click Red-Team Scenarios 1–5, and Live Zero-Day Policy Editor.

2. **Apache Beam / Dataflow Pipeline (DirectRunner)**:
   ```bash
   .venv/bin/python cart_promo_pipeline.py \
     --runner=DirectRunner \
     --region=us-central1 \
     --use_public_ips=false \
     --input_file=/path/to/events.jsonl \
     --output_dir=/tmp/fraud_pipeline_out
   ```

## Running Unit & E2E Tests

```bash
.venv/bin/pytest tests/test_schemas_and_lgbm.py tests/test_pipeline_and_engine.py tests/test_deployment_configs.py -v
.venv/bin/pytest tests/e2e/ -v
```

## Cloud Deployment (`deploy.sh`)

`deploy.sh` provisions the VPC/Private Google Access subnet, Private Service Connect (PSC) endpoints, Artifact Registry, GCS staging bucket, Pub/Sub topic/subscription, Dataflow Flex Template (`Dockerfile.flex` + `metadata.json`), and Cloud Run Command Center UI strictly in `--region=us-central1` with `--use_public_ips=false` and `DEPLOY_GPU_ENDPOINT=false` by default (zero paid GPU endpoints unless explicitly opted in).

```bash
# Preview deployment plan without cloud mutations
DRY_RUN=true PROJECT_ID=your-gcp-project ./deploy.sh

# Live deployment (uses $0 local DiffusionGemma harness unless DEPLOY_GPU_ENDPOINT=true)
PROJECT_ID=your-gcp-project ./deploy.sh
```

## Idempotent Cleanup (`cleanup_solution.sh`)

`cleanup_solution.sh` idempotently tears down Dataflow jobs, Cloud Run UI, Pub/Sub resources, Bigtable Hot-Graph, BigQuery Cold Archive, and GCS staging artifacts in `--region=us-central1`.

```bash
# Dry-run preview
DRY_RUN=true PROJECT_ID=your-gcp-project ./cleanup_solution.sh

# Live regional teardown (add --cleanup-gpu-endpoint if DEPLOY_GPU_ENDPOINT=true was used)
PROJECT_ID=your-gcp-project ./cleanup_solution.sh
```

