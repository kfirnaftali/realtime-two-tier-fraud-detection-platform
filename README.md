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
