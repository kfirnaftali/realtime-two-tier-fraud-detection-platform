"""Apache Beam / Cloud Dataflow Stateful Cascaded Fraud Detection Pipeline.

Implements:
- 5-minute (300,000 ms) stateful session window keyed by `device_id` (`StrUtf8Coder`)
- Inline HOT_GRAPH_QUARANTINE pre-check before ML scoring
- In-worker LightGBM CPU fast-path via Beam `RunInference(KeyedModelHandler(...))`
- 3-way `beam.Partition` (CPU Fast Approve / CPU Fast Block / DiffusionGemma Smart-Path)
- Single-step DiffusionGemma 4-slot unmasking via `RunInference(KeyedModelHandler(...))`
- `q3` State & Storage Routing sink (`COLD_DISPUTE_ARCHIVE`, `HOT_GRAPH_WATCH`, `HOT_GRAPH_QUARANTINE`)
- `--use_public_ips=false` normalization for `apache-beam==2.77.0` compatibility
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import apache_beam as beam
from apache_beam import coders
from apache_beam.io.filesystems import FileSystems
from apache_beam.ml.inference.base import KeyedModelHandler, ModelHandler, PredictionResult, RunInference
from apache_beam.options.pipeline_options import GoogleCloudOptions, PipelineOptions, StandardOptions, WorkerOptions
from apache_beam.transforms.timeutil import TimeDomain
from apache_beam.transforms.userstate import ReadModifyWriteStateSpec, TimerSpec, on_timer
from apache_beam.utils import timestamp as beam_ts
import numpy as np

from backend.diffusion_gemma_engine import (
    DiffusionGemmaEngine,
    LocalDeterministicDiffusionBackend,
    VertexAIPSCvLLMBackend,
    apply_pre_checkout_watch_guard,
    classify_triage_route,
)
from backend.policy_engine import PolicyMatchResult, ZeroDayPolicyEngine
from backend.quarantine_store import HotGraphQuarantineStore
from backend.session_window import (
    WINDOW_DURATION_MS,
    WindowEventRecord,
    compute_window_permutations,
    record_from_raw_event,
)
from fraud_platform.schemas import (
    CanonicalFraudPayload,
    DecisionSlots,
    EventType,
    InlineAction,
    LGBMTriage,
    LatencyBreakdownMs,
    PipelinePath,
    RawBehaviorEvent,
    RiskSeverityTier,
    ScoredDecisionEvent,
    StorageRouting,
    TaxonomyCode,
    WindowPermutations,
)
from models.lgbm_trainer import DEFAULT_ARTIFACT_PATH, LGBMTriageScorer
from models.synthetic_ieee_cis import NUM_FEATURES, extract_feature_vector

logger = logging.getLogger(__name__)

# Process-local store registry so DirectRunner / FnApiRunner workers and callers
# can pass shared HotGraphQuarantineStore / ZeroDayPolicyEngine instances cleanly
# without requiring pickling of locks across Beam DoFn construction.
_RUNTIME_REGISTRY_LOCK = threading.Lock()
_RUNTIME_QUARANTINE_STORES: dict[str, HotGraphQuarantineStore] = {}
_RUNTIME_POLICY_ENGINES: dict[str, ZeroDayPolicyEngine] = {}


def _read_text_from_path(path_str: str) -> str:
    """Read UTF-8 text from local filesystem or gs:// URI; fail loudly if missing."""
    raw = str(path_str).strip()
    if not raw:
        raise FileNotFoundError("Policy rules file path must not be empty")
    if raw.startswith("gs://"):
        if not FileSystems.exists(raw):
            raise FileNotFoundError(f"Policy rules file not found: {raw}")
        with FileSystems.open(raw) as fh:
            return fh.read().decode("utf-8")
    p = Path(raw)
    if not p.is_file():
        raise FileNotFoundError(f"Policy rules file not found: {raw}")
    return p.read_text(encoding="utf-8")


def _load_rules_from_file(eng: ZeroDayPolicyEngine, policy_rules_file: str) -> None:
    """Load JSON snapshot dict or rule list into a ZeroDayPolicyEngine."""
    text = _read_text_from_path(policy_rules_file)
    if not text.strip():
        return
    raw = json.loads(text)
    if isinstance(raw, dict) and "policies" in raw:
        snapshot = dict(raw)
        if snapshot.get("policies") and int(snapshot.get("version", 0)) <= 0:
            snapshot["version"] = max(1, len(snapshot["policies"]))
        eng.apply_remote_snapshot(snapshot)
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                eng.add_policy(item)
            elif isinstance(item, dict) and "rule_text" in item:
                eng.add_policy(
                    item["rule_text"],
                    action=item.get("action"),
                    author=item.get("author", "analyst"),
                    severity=item.get("severity"),
                    storage_routing=item.get("storage_routing"),
                )


def _get_or_init_policy_engine(
    policy_key: str,
    policy_rules_file: Optional[str] = None,
) -> ZeroDayPolicyEngine:
    """Thread-safe lookup/initialization of ZeroDayPolicyEngine for a Beam worker."""
    with _RUNTIME_REGISTRY_LOCK:
        eng = _RUNTIME_POLICY_ENGINES.get(policy_key)
        if eng is None:
            eng = ZeroDayPolicyEngine()
            if policy_rules_file:
                _load_rules_from_file(eng, policy_rules_file)
            _RUNTIME_POLICY_ENGINES[policy_key] = eng
        return eng


def normalize_beam_cli_args(argv: Sequence[str]) -> list[str]:
    """Normalize `--use_public_ips=false` -> `--no_use_public_ips` for apache-beam 2.77.0."""
    normalized: list[str] = []
    i = 0
    args = list(argv)
    while i < len(args):
        arg = args[i]
        low = arg.lower()
        if low.startswith("--use_public_ips="):
            val = low.split("=", 1)[1].strip()
            if val in {"false", "0", "no"}:
                normalized.append("--no_use_public_ips")
            elif val in {"true", "1", "yes"}:
                normalized.append("--use_public_ips")
            else:
                normalized.append(arg)
            i += 1
            continue
        if low == "--use_public_ips" and i + 1 < len(args):
            nxt = args[i + 1].strip().lower()
            if nxt in {"false", "0", "no"}:
                normalized.append("--no_use_public_ips")
                i += 2
                continue
            if nxt in {"true", "1", "yes"}:
                normalized.append("--use_public_ips")
                i += 2
                continue
        normalized.append(arg)
        i += 1
    return normalized


def build_pipeline_options(
    argv: Optional[Sequence[str]] = None,
) -> tuple[argparse.Namespace, PipelineOptions]:
    """Parse pipeline CLI flags and construct normalized Beam PipelineOptions."""
    raw_argv = list(argv) if argv is not None else []
    norm_argv = normalize_beam_cli_args(raw_argv)

    parser = argparse.ArgumentParser(
        description="Real-Time Behavioral Fraud Detection Beam/Dataflow Pipeline"
    )
    parser.add_argument("--runner", default="DirectRunner")
    parser.add_argument("--input_file", default=None)
    parser.add_argument("--input_subscription", default=None)
    parser.add_argument("--output_dir", default="pipeline_output")
    parser.add_argument("--sinks_dir", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--subnetwork", default=None)
    parser.add_argument("--network", default=None)
    parser.add_argument("--temp_location", default=None)
    parser.add_argument("--staging_location", default=None)
    parser.add_argument("--diffusion_gemma_endpoint", default=None)
    parser.add_argument("--lgbm_model_path", default=str(DEFAULT_ARTIFACT_PATH))
    parser.add_argument("--policy_rules_file", default=None)
    parser.add_argument("--streaming_trigger_frequency", type=int, default=60)
    parser.add_argument(
        "--use_public_ips",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    known, beam_remaining = parser.parse_known_args(norm_argv)
    if known.streaming_trigger_frequency <= 0:
        raise ValueError(
            f"--streaming_trigger_frequency must be > 0, got {known.streaming_trigger_frequency}"
        )

    # Reconstruct Beam options cleanly
    beam_flags = list(beam_remaining)
    beam_flags.append(f"--runner={known.runner}")
    if known.project:
        beam_flags.append(f"--project={known.project}")
    if known.region:
        beam_flags.append(f"--region={known.region}")
    if known.subnetwork:
        beam_flags.append(f"--subnetwork={known.subnetwork}")
    if known.network:
        beam_flags.append(f"--network={known.network}")
    if known.temp_location:
        beam_flags.append(f"--temp_location={known.temp_location}")
    if known.staging_location:
        beam_flags.append(f"--staging_location={known.staging_location}")
    if known.use_public_ips:
        beam_flags.append("--use_public_ips")
    else:
        beam_flags.append("--no_use_public_ips")

    pipeline_options = PipelineOptions(beam_flags)
    std_opts = pipeline_options.view_as(StandardOptions)
    std_opts.runner = known.runner
    if known.input_subscription and not known.input_file:
        std_opts.streaming = True

    gcloud_opts = pipeline_options.view_as(GoogleCloudOptions)
    if known.region:
        gcloud_opts.region = known.region
    if known.project:
        gcloud_opts.project = known.project

    worker_opts = pipeline_options.view_as(WorkerOptions)
    worker_opts.use_public_ips = bool(known.use_public_ips)
    if known.subnetwork:
        worker_opts.subnetwork = known.subnetwork
    if known.network:
        worker_opts.network = known.network

    return known, pipeline_options


# ---------------------------------------------------------------------------
# Beam DoFns & Weakref-Safe ModelHandlers
# ---------------------------------------------------------------------------


class ParseRawEventDoFn(beam.DoFn):
    """Parse JSON lines into TimestampedValue((device_id, event_dict)) or dead_letter."""

    DEAD_LETTER_TAG = "dead_letter"

    def process(self, element: str) -> Iterable[Any]:
        line = element.strip()
        if not line:
            return
        try:
            raw = RawBehaviorEvent.model_validate_json(line)
            event_dict = raw.to_inference_dict()
            yield beam.window.TimestampedValue(
                (raw.device_id, event_dict),
                raw.timestamp_epoch_ms / 1000.0,
            )
        except Exception as exc:
            yield beam.pvalue.TaggedOutput(
                self.DEAD_LETTER_TAG,
                json.dumps({"error": str(exc), "raw_line": line[:500]}),
            )


class StatefulSessionWindowDoFn(beam.DoFn):
    """Keyed 5-minute (300,000 ms) session window DoFn using shared permutation logic."""

    SEEN_COUNT_STATE = ReadModifyWriteStateSpec("device_seen_count", coders.VarIntCoder())
    WINDOW_EVENTS_STATE = ReadModifyWriteStateSpec("window_events", coders.PickleCoder())
    MAX_TS_STATE = ReadModifyWriteStateSpec("max_ts_ms", coders.VarIntCoder())
    SEQ_COUNTER_STATE = ReadModifyWriteStateSpec("seq_counter", coders.VarIntCoder())
    WINDOW_GC_TIMER = TimerSpec("window_gc_timer", TimeDomain.WATERMARK)

    def __init__(self, window_ms: int = WINDOW_DURATION_MS) -> None:
        self.window_ms = int(window_ms)

    def process(
        self,
        element: tuple[str, dict[str, Any]],
        seen_state=beam.DoFn.StateParam(SEEN_COUNT_STATE),
        window_state=beam.DoFn.StateParam(WINDOW_EVENTS_STATE),
        max_ts_state=beam.DoFn.StateParam(MAX_TS_STATE),
        seq_state=beam.DoFn.StateParam(SEQ_COUNTER_STATE),
        gc_timer=beam.DoFn.TimerParam(WINDOW_GC_TIMER),
    ) -> Iterable[tuple[str, dict[str, Any]]]:
        t0 = time.perf_counter_ns()
        device_id, event_dict = element
        raw = RawBehaviorEvent.model_validate(event_dict)

        seen_count = (seen_state.read() or 0) + 1
        seen_state.write(seen_count)

        seq_order = (seq_state.read() or 0) + 1
        seq_state.write(seq_order)

        prev_max_ts = max_ts_state.read() or 0
        anchor_ts_ms = max(prev_max_ts, int(raw.timestamp_epoch_ms))
        max_ts_state.write(anchor_ts_ms)

        stored_dicts: list[dict[str, Any]] = window_state.read() or []
        records = [WindowEventRecord.from_state_dict(d) for d in stored_dicts]
        records.append(record_from_raw_event(raw, seq_order=seq_order))

        kept_records, perms = compute_window_permutations(
            records,
            anchor_ts_ms=anchor_ts_ms,
            window_ms=self.window_ms,
        )
        window_state.write([r.to_state_dict() for r in kept_records])

        # Schedule watermark GC timer for 5m window expiration (never clears device_seen_count)
        gc_timer.set(beam_ts.Timestamp(micros=(anchor_ts_ms + self.window_ms + 1) * 1000))

        window_read_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
        enriched = {
            "event": event_dict,
            "device_seen_count": seen_count,
            "is_first_time_device": seen_count == 1,
            "permutations": perms.model_dump(by_alias=True),
            "window_read_ms": window_read_ms,
        }
        yield (device_id, enriched)

    @on_timer(WINDOW_GC_TIMER)
    def on_window_gc(
        self,
        window_state=beam.DoFn.StateParam(WINDOW_EVENTS_STATE),
    ) -> None:
        window_state.clear()


class BatchSortedSessionWindowDoFn(beam.DoFn):
    """Deterministic per-device chronological 5-minute window DoFn for bounded batch mode."""

    def __init__(self, window_ms: int = WINDOW_DURATION_MS) -> None:
        self.window_ms = int(window_ms)

    def process(
        self,
        element: tuple[str, Iterable[dict[str, Any]]],
    ) -> Iterable[tuple[str, dict[str, Any]]]:
        device_id, raw_events = element
        sorted_events = sorted(
            raw_events,
            key=lambda ev: (int(ev.get("timestamp_epoch_ms", 0)), str(ev.get("event_id", ""))),
        )
        seen_count = 0
        seq_order = 0
        anchor_ts_ms = 0
        records: list[WindowEventRecord] = []

        for event_dict in sorted_events:
            t0 = time.perf_counter_ns()
            raw = RawBehaviorEvent.model_validate(event_dict)
            seen_count += 1
            seq_order += 1
            anchor_ts_ms = max(anchor_ts_ms, int(raw.timestamp_epoch_ms))
            records.append(record_from_raw_event(raw, seq_order=seq_order))
            records, perms = compute_window_permutations(
                records,
                anchor_ts_ms=anchor_ts_ms,
                window_ms=self.window_ms,
            )
            window_read_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
            enriched = {
                "event": event_dict,
                "device_seen_count": seen_count,
                "is_first_time_device": seen_count == 1,
                "permutations": perms.model_dump(by_alias=True),
                "window_read_ms": window_read_ms,
            }
            yield (device_id, enriched)


class QuarantinePreCheckDoFn(beam.DoFn):
    """Stage 0 inline HOT_GRAPH_QUARANTINE lookup before LightGBM scoring."""

    QUARANTINED_TAG = "quarantined"

    def __init__(
        self,
        store_key: str,
        policy_key: Optional[str] = None,
        policy_rules_file: Optional[str] = None,
    ) -> None:
        self.store_key = store_key
        self.policy_key = policy_key or store_key
        self.policy_rules_file = policy_rules_file

    def _get_store(self) -> HotGraphQuarantineStore:
        with _RUNTIME_REGISTRY_LOCK:
            store = _RUNTIME_QUARANTINE_STORES.get(self.store_key)
            if store is None:
                store = HotGraphQuarantineStore()
                _RUNTIME_QUARANTINE_STORES[self.store_key] = store
            return store

    def process(self, element: tuple[str, dict[str, Any]]) -> Iterable[Any]:
        t0 = time.perf_counter_ns()
        device_id, ctx = element
        event_dict = ctx["event"]
        user_id = event_dict["user_context"]["user_id"]
        card_bin = event_dict["transaction"]["card_bin"]

        store = self._get_store()
        entry = store.is_quarantined(device_id, user_id=user_id, card_bin=card_bin)
        lookup_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)

        if entry is not None:
            perms = WindowPermutations.model_validate(ctx["permutations"])
            payload = CanonicalFraudPayload(
                event_id=event_dict["event_id"],
                timestamp_epoch_ms=int(event_dict["timestamp_epoch_ms"]),
                device_id=device_id,
                is_first_time_device=bool(ctx["is_first_time_device"]),
                device_seen_count=int(ctx["device_seen_count"]),
                user_context=event_dict["user_context"],
                transaction=event_dict["transaction"],
                dataflow_5m_window_permutations=perms,
                cold_start_telemetry=event_dict["cold_start_telemetry"],
                in_worker_lgbm_triage=LGBMTriage(
                    p_fraud_score=1.0,
                    routing_reason="CPU_HOT_GRAPH_QUARANTINE",
                ),
            )
            window_read_ms = float(ctx.get("window_read_ms", 0.0))
            policy_version = _get_or_init_policy_engine(
                self.policy_key, self.policy_rules_file
            ).version
            scored = ScoredDecisionEvent(
                event_id=payload.event_id,
                timestamp_epoch_ms=payload.timestamp_epoch_ms,
                device_id=payload.device_id,
                path_taken=PipelinePath.QUARANTINE_CPU_BLOCK,
                cpu_offloaded=True,
                quarantine_hit=True,
                decision_slots=DecisionSlots(
                    q0=RiskSeverityTier.CRITICAL,
                    q1=InlineAction.BLOCK_AND_LOCK,
                    q2=entry.taxonomy or TaxonomyCode.ATO_PROXY_KILL_CHAIN,
                    q3=StorageRouting.HOT_GRAPH_QUARANTINE,
                ),
                latency_breakdown_ms=LatencyBreakdownMs(
                    window_read_ms=window_read_ms,
                    quarantine_lookup_ms=lookup_ms,
                    lgbm_cpu_ms=0.0,
                    psc_hop_ms=0.0,
                    diffusion_unmask_ms=0.0,
                    total_ms=window_read_ms + lookup_ms,
                ),
                policy_version_applied=policy_version,
                matched_policy_ids=[],
                reasoning_summary=f"Stage 0 CPU Quarantine Hit: {entry.reason}",
                canonical_payload=payload,
            )
            out_dict = scored.model_dump(mode="json", by_alias=True)
            out_dict["decision"] = scored.decision_slots.model_dump(mode="json", by_alias=True)
            yield beam.pvalue.TaggedOutput(self.QUARANTINED_TAG, out_dict)
            return

        ctx["quarantine_lookup_ms"] = lookup_ms
        yield (device_id, ctx)


class LGBMModelHandler(
    ModelHandler[dict[str, Any], PredictionResult, LGBMTriageScorer]
):
    """Weakref-safe Beam ModelHandler for vectorized in-worker LightGBM CPU scoring."""

    def __init__(self, model_path: str = str(DEFAULT_ARTIFACT_PATH)) -> None:
        self.model_path = str(model_path)

    def load_model(self) -> LGBMTriageScorer:
        # LGBMTriageScorer is a regular Python class supporting weakref.ref(model).
        return LGBMTriageScorer(self.model_path)

    def run_inference(
        self,
        batch: Sequence[dict[str, Any]],
        model: LGBMTriageScorer,
        inference_args: Optional[dict[str, Any]] = None,
    ) -> Iterable[PredictionResult]:
        if not batch:
            return []

        t0 = time.perf_counter_ns()
        X = np.empty((len(batch), NUM_FEATURES), dtype=np.float32, order="C")
        payloads: list[dict[str, Any]] = []
        for idx, ctx in enumerate(batch):
            ev = ctx["event"]
            canonical_dict = {
                "event_id": ev["event_id"],
                "timestamp_epoch_ms": ev["timestamp_epoch_ms"],
                "device_id": ev["device_id"],
                "is_first_time_device": ctx["is_first_time_device"],
                "device_seen_count": ctx["device_seen_count"],
                "user_context": ev["user_context"],
                "transaction": ev["transaction"],
                "dataflow_5m_window_permutations": ctx["permutations"],
                "cold_start_telemetry": ev["cold_start_telemetry"],
                "in_worker_lgbm_triage": {
                    "p_fraud_score": 0.5,
                    "routing_reason": "PENDING_TRIAGE",
                },
            }
            payloads.append(canonical_dict)
            X[idx] = extract_feature_vector(canonical_dict)[0]

        probs = model.predict_proba_batch(X)
        elapsed_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
        per_item_ms = elapsed_ms / max(1, len(batch))

        results: list[PredictionResult] = []
        for ctx, p_val in zip(batch, probs):
            results.append(
                PredictionResult(
                    example=ctx,
                    inference={
                        "p_fraud_score": float(p_val),
                        "lgbm_cpu_ms": per_item_ms,
                    },
                )
            )
        return results


class ZeroDayPolicyPreCheckDoFn(beam.DoFn):
    """Evaluate active Zero-Day NL policies and compute Stage 3 triage route."""

    def __init__(self, policy_key: str, policy_rules_file: Optional[str] = None) -> None:
        self.policy_key = policy_key
        self.policy_rules_file = policy_rules_file

    def _get_engine(self) -> ZeroDayPolicyEngine:
        return _get_or_init_policy_engine(self.policy_key, self.policy_rules_file)

    def process(self, element: tuple[str, PredictionResult]) -> Iterable[tuple[str, dict[str, Any]]]:
        device_id, pred = element
        ctx = dict(pred.example)
        ev = ctx["event"]
        p_fraud = float(pred.inference["p_fraud_score"])
        lgbm_cpu_ms = float(pred.inference["lgbm_cpu_ms"])

        payload = CanonicalFraudPayload(
            event_id=ev["event_id"],
            timestamp_epoch_ms=int(ev["timestamp_epoch_ms"]),
            device_id=device_id,
            is_first_time_device=bool(ctx["is_first_time_device"]),
            device_seen_count=int(ctx["device_seen_count"]),
            user_context=ev["user_context"],
            transaction=ev["transaction"],
            dataflow_5m_window_permutations=WindowPermutations.model_validate(ctx["permutations"]),
            cold_start_telemetry=ev["cold_start_telemetry"],
            in_worker_lgbm_triage=LGBMTriage(
                p_fraud_score=p_fraud,
                routing_reason="PENDING_TRIAGE",
            ),
        )
        policy_engine = self._get_engine()
        policy_match = policy_engine.evaluate(payload)
        path_taken, routing_reason = classify_triage_route(payload, policy_match)
        payload.in_worker_lgbm_triage.routing_reason = routing_reason

        raw_et = ev.get("event_type", EventType.CHECKOUT.value)
        event_type_val = raw_et.value if isinstance(raw_et, EventType) else str(raw_et)

        enriched = {
            "payload": payload.model_dump(by_alias=True),
            "event_type": event_type_val,
            "path_taken": path_taken.value,
            "routing_reason": routing_reason,
            "window_read_ms": float(ctx.get("window_read_ms", 0.0)),
            "quarantine_lookup_ms": float(ctx.get("quarantine_lookup_ms", 0.0)),
            "lgbm_cpu_ms": lgbm_cpu_ms,
            "policy_version_applied": policy_engine.version,
            "policy_match": policy_match.model_dump(mode="json") if policy_match else None,
        }
        yield (device_id, enriched)


def triage_partition_fn(element: tuple[str, dict[str, Any]], num_partitions: int) -> int:
    """3-way Stage 3 Beam Partition: 0=CPU_APPROVE, 1=CPU_BLOCK, 2=SMART_PATH."""
    del num_partitions
    _, item = element
    path_val = item["path_taken"]
    if path_val == PipelinePath.LGBM_CPU_CLEAN.value:
        return 0
    if path_val == PipelinePath.LGBM_CPU_BOT.value:
        return 1
    return 2


class BuildCpuFastDecisionDoFn(beam.DoFn):
    """Build final ScoredDecisionEvent dict for CPU fast-path partitions (0 and 1)."""

    def process(self, element: tuple[str, dict[str, Any]]) -> Iterable[dict[str, Any]]:
        _, item = element
        payload = CanonicalFraudPayload.model_validate(item["payload"])
        path_taken = PipelinePath(item["path_taken"])

        if path_taken == PipelinePath.LGBM_CPU_CLEAN:
            slots = DecisionSlots(
                q0=RiskSeverityTier.LOW,
                q1=InlineAction.APPROVE,
                q2=TaxonomyCode.CLEAN_RETURNING,
                q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
            )
            reason = (
                f"CPU fast-path APPROVE: p_fraud={payload.in_worker_lgbm_triage.p_fraud_score:.4f} < 0.05"
            )
        else:
            perm = payload.dataflow_5m_window_permutations
            q2 = (
                TaxonomyCode.BIN_TESTING_RING
                if (perm.prior_cvv_failures_5m >= 2 and perm.card_bin_device_id_distinct_count >= 2)
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )
            slots = DecisionSlots(
                q0=RiskSeverityTier.CRITICAL,
                q1=InlineAction.BLOCK_AND_LOCK,
                q2=q2,
                q3=StorageRouting.HOT_GRAPH_QUARANTINE,
            )
            reason = (
                f"CPU fast-path BLOCK_AND_LOCK: p_fraud={payload.in_worker_lgbm_triage.p_fraud_score:.4f} > 0.95"
            )

        w_ms = float(item["window_read_ms"])
        q_ms = float(item["quarantine_lookup_ms"])
        l_ms = float(item["lgbm_cpu_ms"])
        scored = ScoredDecisionEvent(
            event_id=payload.event_id,
            timestamp_epoch_ms=payload.timestamp_epoch_ms,
            device_id=payload.device_id,
            path_taken=path_taken,
            cpu_offloaded=True,
            quarantine_hit=False,
            decision_slots=slots,
            latency_breakdown_ms=LatencyBreakdownMs(
                window_read_ms=w_ms,
                quarantine_lookup_ms=q_ms,
                lgbm_cpu_ms=l_ms,
                psc_hop_ms=0.0,
                diffusion_unmask_ms=0.0,
                total_ms=w_ms + q_ms + l_ms,
            ),
            policy_version_applied=int(item.get("policy_version_applied", 0)),
            matched_policy_ids=[],
            reasoning_summary=reason,
            canonical_payload=payload,
        )
        event_type = EventType(item.get("event_type", EventType.CHECKOUT.value))
        scored = apply_pre_checkout_watch_guard(scored, event_type)
        out = scored.model_dump(mode="json", by_alias=True)
        out["decision"] = scored.decision_slots.model_dump(mode="json", by_alias=True)
        yield out


class _DiffusionRunnerHolder:
    """Weakref-capable wrapper holding DiffusionGemmaEngine for Beam Shared."""

    def __init__(self, engine: DiffusionGemmaEngine) -> None:
        self.engine = engine


class DiffusionGemmaModelHandler(
    ModelHandler[dict[str, Any], PredictionResult, _DiffusionRunnerHolder]
):
    """Weakref-safe Beam ModelHandler for single-step DiffusionGemma Smart-Path."""

    def __init__(
        self,
        *,
        endpoint_url: Optional[str] = None,
        lgbm_model_path: str = str(DEFAULT_ARTIFACT_PATH),
        policy_key: str = "default",
        policy_rules_file: Optional[str] = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.lgbm_model_path = str(lgbm_model_path)
        self.policy_key = policy_key
        self.policy_rules_file = policy_rules_file

    def load_model(self) -> _DiffusionRunnerHolder:
        backend = (
            VertexAIPSCvLLMBackend(
                endpoint_url=self.endpoint_url,
                fallback_backend=LocalDeterministicDiffusionBackend(),
            )
            if self.endpoint_url
            else LocalDeterministicDiffusionBackend()
        )
        policy_engine = _get_or_init_policy_engine(self.policy_key, self.policy_rules_file)
        engine = DiffusionGemmaEngine(
            policy_engine=policy_engine,
            diffusion_backend=backend,
            lgbm_model_path=self.lgbm_model_path,
        )
        return _DiffusionRunnerHolder(engine)

    def run_inference(
        self,
        batch: Sequence[dict[str, Any]],
        model: _DiffusionRunnerHolder,
        inference_args: Optional[dict[str, Any]] = None,
    ) -> Iterable[PredictionResult]:
        results: list[PredictionResult] = []
        for item in batch:
            payload = CanonicalFraudPayload.model_validate(item["payload"])
            raw_pm = item.get("policy_match")
            policy_match = PolicyMatchResult.model_validate(raw_pm) if raw_pm else None
            scored = model.engine.score_windowed_payload(
                payload,
                window_read_ms=float(item["window_read_ms"]),
                quarantine_lookup_ms=float(item["quarantine_lookup_ms"]),
                lgbm_cpu_ms=float(item["lgbm_cpu_ms"]),
                policy_match=policy_match,
                apply_q3_sink=False,
            )
            event_type = EventType(item.get("event_type", EventType.CHECKOUT.value))
            scored = apply_pre_checkout_watch_guard(scored, event_type)
            out = scored.model_dump(mode="json", by_alias=True)
            out["decision"] = scored.decision_slots.model_dump(mode="json", by_alias=True)
            results.append(PredictionResult(example=item, inference=out))
        return results


class ReconcileQuarantineFeedbackDoFn(beam.DoFn):
    """Chronologically propagate Stage 0 HOT_GRAPH_QUARANTINE feedback per device within a Beam bundle/window."""

    def __init__(self, store_key: str) -> None:
        self.store_key = store_key

    def _get_store(self) -> HotGraphQuarantineStore:
        with _RUNTIME_REGISTRY_LOCK:
            store = _RUNTIME_QUARANTINE_STORES.get(self.store_key)
            if store is None:
                store = HotGraphQuarantineStore()
                _RUNTIME_QUARANTINE_STORES[self.store_key] = store
            return store

    @staticmethod
    def _sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        ts = int(item.get("timestamp_epoch_ms", 0))
        seen = int(item.get("canonical_payload", {}).get("device_seen_count", 0))
        eid = str(item.get("event_id", ""))
        return (ts, seen, eid)

    def process(self, element: tuple[str, Iterable[dict[str, Any]]]) -> Iterable[dict[str, Any]]:
        device_id, raw_items = element
        items = sorted(raw_items, key=self._sort_key)
        store = self._get_store()

        active_reason: Optional[str] = None
        active_taxonomy: Optional[str] = None

        for item in items:
            if item.get("quarantine_hit"):
                slots = item.get("decision_slots", {})
                if active_reason is None:
                    active_reason = str(item.get("reasoning_summary") or "HOT_GRAPH_QUARANTINE")
                if active_taxonomy is None:
                    active_taxonomy = str(slots.get("q2") or TaxonomyCode.ATO_PROXY_KILL_CHAIN.value)
                yield item
                continue

            payload_dict = item.get("canonical_payload", {})
            user_id = str(payload_dict.get("user_context", {}).get("user_id", "") or "")
            card_bin = str(payload_dict.get("transaction", {}).get("card_bin", "") or "")

            matched_entry = None
            if active_reason is None:
                matched_entry = store.is_quarantined(
                    device_id,
                    user_id=user_id or None,
                    card_bin=card_bin or None,
                )
                if matched_entry is not None:
                    active_reason = matched_entry.reason
                    active_taxonomy = (
                        matched_entry.taxonomy.value
                        if matched_entry.taxonomy is not None
                        else TaxonomyCode.ATO_PROXY_KILL_CHAIN.value
                    )
            else:
                # Increment store hit_count if entry is already registered
                store.is_quarantined(
                    device_id,
                    user_id=user_id or None,
                    card_bin=card_bin or None,
                )

            if active_reason is not None:
                reconciled = dict(item)
                reconciled_payload = dict(payload_dict)
                reconciled_payload["in_worker_lgbm_triage"] = {
                    "p_fraud_score": 1.0,
                    "routing_reason": "CPU_HOT_GRAPH_QUARANTINE",
                }
                lat = reconciled.get("latency_breakdown_ms", {})
                w_ms = float(lat.get("window_read_ms", 0.0))
                q_ms = float(lat.get("quarantine_lookup_ms", 0.0))
                slots_dict = {
                    "q0": RiskSeverityTier.CRITICAL.value,
                    "q1": InlineAction.BLOCK_AND_LOCK.value,
                    "q2": active_taxonomy or TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                    "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
                }
                reconciled["path_taken"] = PipelinePath.QUARANTINE_CPU_BLOCK.value
                reconciled["cpu_offloaded"] = True
                reconciled["quarantine_hit"] = True
                reconciled["decision_slots"] = slots_dict
                reconciled["decision"] = dict(slots_dict)
                reconciled["latency_breakdown_ms"] = {
                    "window_read_ms": w_ms,
                    "quarantine_lookup_ms": q_ms,
                    "lgbm_cpu_ms": 0.0,
                    "psc_hop_ms": 0.0,
                    "diffusion_unmask_ms": 0.0,
                    "total_ms": w_ms + q_ms,
                }
                reconciled["matched_policy_ids"] = []
                reconciled["reasoning_summary"] = (
                    active_reason
                    if active_reason.startswith("Stage 0 CPU Quarantine Hit:")
                    else f"Stage 0 CPU Quarantine Hit: {active_reason}"
                )
                reconciled["canonical_payload"] = reconciled_payload
                yield reconciled
                continue

            yield item

            slots = item.get("decision_slots", {})
            q3_val = slots.get("q3") or item.get("decision", {}).get("q3")
            if q3_val == StorageRouting.HOT_GRAPH_QUARANTINE.value:
                q2_val = slots.get("q2")
                q0_val = slots.get("q0")
                reason = str(item.get("reasoning_summary") or "HOT_GRAPH_QUARANTINE")
                perms = payload_dict.get("dataflow_5m_window_permutations", {})
                distinct_users = int(
                    perms.get(
                        "device_id#user_id_distinct_count",
                        perms.get("device_id_user_id_distinct_count", 1),
                    )
                )
                should_link_user = bool(user_id.strip()) and (
                    q2_val in {TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value, TaxonomyCode.BIN_TESTING_RING.value}
                    or (item.get("path_taken") == PipelinePath.LGBM_CPU_BOT.value and distinct_users == 1)
                )
                store.quarantine(
                    device_id=device_id,
                    reason=reason,
                    taxonomy=TaxonomyCode(q2_val) if q2_val else None,
                    severity=RiskSeverityTier(q0_val) if q0_val else RiskSeverityTier.CRITICAL,
                    event_id=item.get("event_id"),
                    timestamp_epoch_ms=item.get("timestamp_epoch_ms"),
                    linked_user_ids=[user_id] if should_link_user else (),
                )
                active_reason = reason
                active_taxonomy = q2_val or TaxonomyCode.ATO_PROXY_KILL_CHAIN.value


class RouteQ3SinkDoFn(beam.DoFn):
    """Route scored events by q3 storage routing and update HotGraphQuarantineStore."""

    COLD_ARCHIVE_TAG = "cold_archive"
    HOT_WATCH_TAG = "hot_watch"
    HOT_QUARANTINE_TAG = "hot_quarantine"

    def __init__(self, store_key: str) -> None:
        self.store_key = store_key

    def _get_store(self) -> HotGraphQuarantineStore:
        with _RUNTIME_REGISTRY_LOCK:
            store = _RUNTIME_QUARANTINE_STORES.get(self.store_key)
            if store is None:
                store = HotGraphQuarantineStore()
                _RUNTIME_QUARANTINE_STORES[self.store_key] = store
            return store

    def process(self, element: dict[str, Any]) -> Iterable[Any]:
        line = json.dumps(element, separators=(",", ":"))
        q3_val = element.get("decision_slots", {}).get("q3") or element.get("decision", {}).get("q3")
        q2_val = element.get("decision_slots", {}).get("q2")
        q0_val = element.get("decision_slots", {}).get("q0")
        device_id = element["device_id"]
        reason = element.get("reasoning_summary", "")

        store = self._get_store()
        if q3_val == StorageRouting.HOT_GRAPH_QUARANTINE.value:
            if not element.get("quarantine_hit"):
                user_id = (
                    element.get("canonical_payload", {})
                    .get("user_context", {})
                    .get("user_id")
                )
                path_val = element.get("path_taken")
                perms = element.get("canonical_payload", {}).get("dataflow_5m_window_permutations", {})
                distinct_users = int(
                    perms.get(
                        "device_id#user_id_distinct_count",
                        perms.get("device_id_user_id_distinct_count", 1),
                    )
                )
                should_link_user = bool(user_id and str(user_id).strip()) and (
                    q2_val in {TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value, TaxonomyCode.BIN_TESTING_RING.value}
                    or (path_val == PipelinePath.LGBM_CPU_BOT.value and distinct_users == 1)
                )
                store.quarantine(
                    device_id=device_id,
                    reason=reason or "HOT_GRAPH_QUARANTINE",
                    taxonomy=TaxonomyCode(q2_val) if q2_val else None,
                    severity=RiskSeverityTier(q0_val) if q0_val else RiskSeverityTier.CRITICAL,
                    event_id=element.get("event_id"),
                    timestamp_epoch_ms=element.get("timestamp_epoch_ms"),
                    linked_user_ids=[str(user_id)] if should_link_user else (),
                )
            yield beam.pvalue.TaggedOutput(self.HOT_QUARANTINE_TAG, line)
        elif q3_val == StorageRouting.HOT_GRAPH_WATCH.value:
            store.watch(
                device_id=device_id,
                reason=reason or "HOT_GRAPH_WATCH",
                taxonomy=TaxonomyCode(q2_val) if q2_val else None,
                severity=RiskSeverityTier(q0_val) if q0_val else RiskSeverityTier.MEDIUM,
                event_id=element.get("event_id"),
                timestamp_epoch_ms=element.get("timestamp_epoch_ms"),
            )
            yield beam.pvalue.TaggedOutput(self.HOT_WATCH_TAG, line)
        else:
            yield beam.pvalue.TaggedOutput(self.COLD_ARCHIVE_TAG, line)

        yield line


# ---------------------------------------------------------------------------
# Pipeline Builder & Runner
# ---------------------------------------------------------------------------


def _build_fraud_pipeline(
    p: beam.Pipeline,
    *,
    raw_lines: beam.PCollection[str],
    args: argparse.Namespace,
    run_key: str,
    is_streaming: bool,
    out_prefix: Callable[[str], str],
    sinks_prefix: Optional[Callable[[str], str]] = None,
) -> None:
    """Attach the full stateful fraud detection DAG and sinks to a Beam Pipeline."""
    parsed = (
        raw_lines
        | "ParseRawEvents"
        >> beam.ParDo(ParseRawEventDoFn()).with_outputs(
            ParseRawEventDoFn.DEAD_LETTER_TAG,
            main="events",
        )
    )
    keyed_events = (
        parsed.events
        | "TypeKeyedEvents"
        >> beam.Map(lambda kv: kv).with_output_types(tuple[str, dict[str, Any]])
    )

    trigger_freq = max(1, int(getattr(args, "streaming_trigger_frequency", 60)))
    if is_streaming:
        windowed = (
            keyed_events
            | "Stateful5mSessionWindow"
            >> beam.ParDo(StatefulSessionWindowDoFn()).with_output_types(
                tuple[str, dict[str, Any]]
            )
        )
        downstream_input = (
            windowed
            | "WindowForStreaming" >> beam.WindowInto(beam.window.FixedWindows(trigger_freq))
        )
    else:
        downstream_input = (
            keyed_events
            | "GroupByDeviceForBatchWindow" >> beam.GroupByKey()
            | "BatchSorted5mSessionWindow"
            >> beam.ParDo(BatchSortedSessionWindowDoFn()).with_output_types(
                tuple[str, dict[str, Any]]
            )
        )

    quarantine_checked = (
        downstream_input
        | "Stage0QuarantineCheck"
        >> beam.ParDo(
            QuarantinePreCheckDoFn(
                run_key,
                policy_key=run_key,
                policy_rules_file=args.policy_rules_file,
            )
        ).with_outputs(
            QuarantinePreCheckDoFn.QUARANTINED_TAG,
            main="to_lgbm",
        )
    )

    lgbm_scored = (
        quarantine_checked.to_lgbm
        | "TypeToLGBM"
        >> beam.Map(lambda kv: kv).with_output_types(tuple[str, dict[str, Any]])
        | "LightGBMCPUInference"
        >> RunInference(
            KeyedModelHandler(LGBMModelHandler(args.lgbm_model_path))
        )
    )

    policy_checked = (
        lgbm_scored
        | "ZeroDayPolicyPreCheck"
        >> beam.ParDo(ZeroDayPolicyPreCheckDoFn(run_key, args.policy_rules_file))
    )

    p_clean, p_bot, p_smart = (
        policy_checked | "Stage3TriageFork" >> beam.Partition(triage_partition_fn, 3)
    )

    cpu_clean_decisions = (
        p_clean | "BuildCPUCleanVerdict" >> beam.ParDo(BuildCpuFastDecisionDoFn())
    )
    cpu_bot_decisions = (
        p_bot | "BuildCPUBotVerdict" >> beam.ParDo(BuildCpuFastDecisionDoFn())
    )
    smart_decisions = (
        p_smart
        | "TypeToSmartPath"
        >> beam.Map(lambda kv: kv).with_output_types(tuple[str, dict[str, Any]])
        | "DiffusionGemmaSmartPath"
        >> RunInference(
            KeyedModelHandler(
                DiffusionGemmaModelHandler(
                    endpoint_url=args.diffusion_gemma_endpoint,
                    lgbm_model_path=args.lgbm_model_path,
                    policy_key=run_key,
                    policy_rules_file=args.policy_rules_file,
                )
            )
        )
        | "UnwrapSmartInference" >> beam.Map(lambda kv: kv[1].inference)
    )

    all_decisions = (
        quarantine_checked[QuarantinePreCheckDoFn.QUARANTINED_TAG],
        cpu_clean_decisions,
        cpu_bot_decisions,
        smart_decisions,
    ) | "FlattenDecisions" >> beam.Flatten()

    reconciled_decisions = (
        all_decisions
        | "KeyDecisionsByDevice"
        >> beam.Map(lambda item: (str(item["device_id"]), item)).with_output_types(
            tuple[str, dict[str, Any]]
        )
        | "GroupByDeviceForQuarantineFeedback" >> beam.GroupByKey()
        | "ReconcileStage0QuarantineFeedback"
        >> beam.ParDo(ReconcileQuarantineFeedbackDoFn(run_key))
    )

    routed = (
        reconciled_decisions
        | "RouteQ3Sinks"
        >> beam.ParDo(RouteQ3SinkDoFn(run_key)).with_outputs(
            RouteQ3SinkDoFn.COLD_ARCHIVE_TAG,
            RouteQ3SinkDoFn.HOT_WATCH_TAG,
            RouteQ3SinkDoFn.HOT_QUARANTINE_TAG,
            main="all",
        )
    )

    write_kwargs: dict[str, Any] = {"file_name_suffix": ".jsonl"}
    if is_streaming:
        write_kwargs["triggering_frequency"] = trigger_freq
    else:
        write_kwargs["num_shards"] = 1
        write_kwargs["shard_name_template"] = ""

    routed.all | "WriteAllDecisions" >> beam.io.WriteToText(
        out_prefix("decisions"),
        **write_kwargs,
    )
    if sinks_prefix is not None:
        routed[RouteQ3SinkDoFn.COLD_ARCHIVE_TAG] | "WriteColdArchive" >> beam.io.WriteToText(
            sinks_prefix("cold_dispute_archive"),
            **write_kwargs,
        )
        routed[RouteQ3SinkDoFn.HOT_WATCH_TAG] | "WriteHotWatch" >> beam.io.WriteToText(
            sinks_prefix("hot_graph_watch"),
            **write_kwargs,
        )
        routed[RouteQ3SinkDoFn.HOT_QUARANTINE_TAG] | "WriteHotQuarantine" >> beam.io.WriteToText(
            sinks_prefix("hot_graph_quarantine"),
            **write_kwargs,
        )
        parsed[ParseRawEventDoFn.DEAD_LETTER_TAG] | "WriteDeadLetter" >> beam.io.WriteToText(
            sinks_prefix("dead_letter"),
            **write_kwargs,
        )


def run_pipeline(
    argv: Optional[Sequence[str]] = None,
    *,
    quarantine_store: Optional[HotGraphQuarantineStore] = None,
    policy_engine: Optional[ZeroDayPolicyEngine] = None,
) -> dict[str, Any]:
    """Build and execute the Apache Beam fraud detection pipeline."""
    args, pipeline_options = build_pipeline_options(argv)
    if not args.input_file and not args.input_subscription:
        raise ValueError("Either --input_file or --input_subscription must be provided")

    run_key = f"run_{os.getpid()}_{time.time_ns()}"
    resolved_policy_engine = policy_engine or ZeroDayPolicyEngine()
    if args.policy_rules_file and str(args.policy_rules_file).strip():
        _load_rules_from_file(resolved_policy_engine, args.policy_rules_file)
    with _RUNTIME_REGISTRY_LOCK:
        _RUNTIME_QUARANTINE_STORES[run_key] = quarantine_store or HotGraphQuarantineStore()
        _RUNTIME_POLICY_ENGINES[run_key] = resolved_policy_engine

    out_dir = Path(args.output_dir)
    if not str(args.output_dir).startswith("gs://"):
        out_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = lambda name: str(out_dir / name)
    else:
        base = str(args.output_dir).rstrip("/")
        out_prefix = lambda name: f"{base}/{name}"

    sinks_prefix: Optional[Callable[[str], str]] = None
    if args.sinks_dir:
        sinks_str = str(args.sinks_dir)
        if not sinks_str.startswith("gs://"):
            sinks_path = Path(sinks_str)
            sinks_path.mkdir(parents=True, exist_ok=True)
            sinks_prefix = lambda name: str(sinks_path / name)
        else:
            sinks_base = sinks_str.rstrip("/")
            sinks_prefix = lambda name: f"{sinks_base}/{name}"

    is_streaming = bool(pipeline_options.view_as(StandardOptions).streaming)

    try:
        with beam.Pipeline(options=pipeline_options) as p:
            if args.input_file:
                raw_lines = p | "ReadNDJSON" >> beam.io.ReadFromText(args.input_file)
            else:
                raw_lines = p | "ReadPubSub" >> beam.io.ReadFromPubSub(
                    subscription=args.input_subscription
                ) | "DecodeUTF8" >> beam.Map(
                    lambda b: b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else str(b)
                )

            _build_fraud_pipeline(
                p,
                raw_lines=raw_lines,
                args=args,
                run_key=run_key,
                is_streaming=is_streaming,
                out_prefix=out_prefix,
                sinks_prefix=sinks_prefix,
            )

        summary: dict[str, Any] = {
            "output_dir": str(args.output_dir),
            "sinks_dir": str(args.sinks_dir) if args.sinks_dir else None,
            "runner": args.runner,
            "region": args.region,
            "use_public_ips": bool(args.use_public_ips),
        }
        if not str(args.output_dir).startswith("gs://"):
            decisions_file = out_dir / "decisions.jsonl"
            if decisions_file.exists():
                summary["decisions_count"] = len(
                    [ln for ln in decisions_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                )
            else:
                sharded = sorted(out_dir.glob("decisions*.jsonl"))
                summary["decisions_count"] = sum(
                    len([ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()])
                    for f in sharded
                )
        return summary
    finally:
        with _RUNTIME_REGISTRY_LOCK:
            _RUNTIME_QUARANTINE_STORES.pop(run_key, None)
            _RUNTIME_POLICY_ENGINES.pop(run_key, None)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    result = run_pipeline(argv)
    logger.info("Pipeline completed: %s", json.dumps(result))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
