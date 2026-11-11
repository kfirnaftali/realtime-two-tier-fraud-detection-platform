"""Real-time 11-KPI & FinOps aggregation engine for the Fraud Command Center."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from fraud_platform.schemas import (
    FinOpsSummary,
    GroundTruthLabel,
    InlineAction,
    KpiMetric,
    KpiSnapshot,
    RawBehaviorEvent,
    ScoredDecisionEvent,
    StorageRouting,
    TaxonomyCode,
)

DEFAULT_GPU_COST_PER_EVENT_USD: float = 0.0012


@dataclass(frozen=True)
class KpiSpec:
    """Static definition for one of the 11 frozen platform KPIs."""

    kpi_id: int
    key: str
    name: str
    pillar: str
    unit: str
    target_description: str


KPI_CATALOG: tuple[KpiSpec, ...] = (
    KpiSpec(
        kpi_id=1,
        key="cpu_fast_path_latency_ms",
        name="CPU Fast-Path Latency",
        pillar="Latency & SLA",
        unit="ms",
        target_description="p50 <= 1.5 ms, p99 <= 2.5 ms",
    ),
    KpiSpec(
        kpi_id=2,
        key="gpu_smart_path_latency_ms",
        name="GPU Smart-Path Latency",
        pillar="Latency & SLA",
        unit="ms",
        target_description="p50 <= 13.0 ms, p99 <= 18.5 ms",
    ),
    KpiSpec(
        kpi_id=3,
        key="blended_pipeline_sla_ms",
        name="Blended End-to-End Pipeline SLA",
        pillar="Latency & SLA",
        unit="ms",
        target_description="p95 <= 6.0 ms, p99 < 20.0 ms",
    ),
    KpiSpec(
        kpi_id=4,
        key="zero_day_policy_ttl",
        name="Zero-Day Policy Deployment TTL",
        pillar="Latency & SLA",
        unit="ms",
        target_description="< 5.0 seconds",
    ),
    KpiSpec(
        kpi_id=5,
        key="fraud_detection_rate_pct",
        name="Fraud Detection Rate (Value Recall)",
        pillar="Fraud Efficacy",
        unit="%",
        target_description=">= 96.5%",
    ),
    KpiSpec(
        kpi_id=6,
        key="false_positive_rate_pct",
        name="False Positive Rate (Insult Rate)",
        pillar="Fraud Efficacy",
        unit="%",
        target_description="<= 0.40%",
    ),
    KpiSpec(
        kpi_id=7,
        key="vip_rescue_rate_pct",
        name="VIP High-Velocity Rescue Rate",
        pillar="Fraud Efficacy",
        unit="%",
        target_description="100% Demo (>= 95.0% Prod)",
    ),
    KpiSpec(
        kpi_id=8,
        key="first_timer_precision_pct",
        name="First-Timer Cold-Start Precision",
        pillar="Fraud Efficacy",
        unit="%",
        target_description=">= 94.0%",
    ),
    KpiSpec(
        kpi_id=9,
        key="cpu_offload_ratio_pct",
        name="CPU Fast-Path Offload (GPU Saved)",
        pillar="Infra & FinOps",
        unit="%",
        target_description="80.0% - 85.0%",
    ),
    KpiSpec(
        kpi_id=10,
        key="repeat_quarantine_shielding_pct",
        name="Repeat-Attack Quarantine Shielding",
        pillar="Infra & FinOps",
        unit="%",
        target_description="100% after Txn #1",
    ),
    KpiSpec(
        kpi_id=11,
        key="hot_graph_memory_efficiency_pct",
        name="Hot-Graph Memory Efficiency (q3)",
        pillar="Infra & FinOps",
        unit="%",
        target_description="88.0% - 92.0% Cold Routed",
    ),
)

_SPEC_BY_KEY: dict[str, KpiSpec] = {spec.key: spec for spec in KPI_CATALOG}


def _finite_percentile(samples: Sequence[float] | deque[float], q: float) -> Optional[float]:
    if not samples:
        return None
    arr = np.asarray(samples, dtype=np.float64)
    val = float(np.percentile(arr, q))
    if not math.isfinite(val):
        return None
    return round(val, 4)


def _safe_nonneg(value: float, digits: int = 4) -> float:
    if not math.isfinite(value) or value < 0.0:
        return 0.0
    return round(float(value), digits)


class KpiTracker:
    """Thread-safe online aggregator for all 11 platform KPIs and FinOps counters."""

    def __init__(
        self,
        *,
        gpu_cost_per_event_usd: float = DEFAULT_GPU_COST_PER_EVENT_USD,
        max_latency_samples: int = 100_000,
    ) -> None:
        self._lock = threading.RLock()
        raw_gpu_cost = float(gpu_cost_per_event_usd)
        self.gpu_cost_per_event_usd = (
            raw_gpu_cost
            if (math.isfinite(raw_gpu_cost) and raw_gpu_cost >= 0.0)
            else 0.0
        )
        self.max_latency_samples = max(1, int(max_latency_samples))
        self._init_counters()

    def _init_counters(self) -> None:
        self._total_events: int = 0
        self._cpu_events: int = 0
        self._gpu_events: int = 0
        self._quarantine_hits: int = 0
        self._cold_routed_events: int = 0

        self._all_latencies: deque[float] = deque(maxlen=self.max_latency_samples)
        self._cpu_latencies: deque[float] = deque(maxlen=self.max_latency_samples)
        self._gpu_latencies: deque[float] = deque(maxlen=self.max_latency_samples)

        self._last_policy_ttl_ms: Optional[float] = None
        self._policy_update_count: int = 0

        self._fraud_sample_count: int = 0
        self._fraud_total_usd: float = 0.0
        self._fraud_caught_usd: float = 0.0
        self._fraud_caught_count: int = 0
        self._fraud_blocked_usd: float = 0.0

        self._legit_total_count: int = 0
        self._legit_blocked_count: int = 0

        self._vip_revenue_rescued_usd: float = 0.0
        self._vip_lgbm_flagged_count: int = 0
        self._vip_rescued_count: int = 0

        self._ft_flagged_count: int = 0
        self._ft_true_pos: int = 0

        self._quarantined_devices: set[str] = set()
        self._repeat_quarantine_attempts: int = 0
        self._repeat_cpu_shielded: int = 0

    def reset(self) -> None:
        """Reset all KPI, latency, quarantine-tracking, and FinOps counters."""
        with self._lock:
            self._init_counters()

    def record_policy_ttl(self, ttl_ms: float) -> None:
        """Record latest Zero-Day NL policy propagation latency in milliseconds (KPI #4)."""
        val = float(ttl_ms)
        if not math.isfinite(val) or val < 0.0:
            return
        with self._lock:
            self._last_policy_ttl_ms = round(val, 4)
            self._policy_update_count += 1

    def record(
        self,
        event_or_scored: RawBehaviorEvent | ScoredDecisionEvent,
        scored: Optional[ScoredDecisionEvent] = None,
        *,
        ground_truth: Optional[GroundTruthLabel] = None,
    ) -> None:
        """Record a scored decision event and optional ground-truth metadata.

        Supports both positional ``record(raw_event, scored_event)`` and
        single-arg ``record(scored_event, ground_truth=...)`` call patterns.
        """
        if scored is None:
            if not isinstance(event_or_scored, ScoredDecisionEvent):
                raise TypeError(
                    "When called with one argument, event_or_scored must be a ScoredDecisionEvent"
                )
            scored_ev = event_or_scored
            gt = ground_truth
        else:
            scored_ev = scored
            raw_gt = getattr(event_or_scored, "ground_truth_label", None)
            gt = ground_truth if ground_truth is not None else raw_gt

        raw_total_ms = float(scored_ev.latency_breakdown_ms.total_ms)
        total_ms = (
            raw_total_ms
            if (math.isfinite(raw_total_ms) and raw_total_ms >= 0.0)
            else 0.0
        )

        q1 = scored_ev.decision_slots.q1
        q2 = scored_ev.decision_slots.q2
        q3 = scored_ev.decision_slots.q3
        raw_amount_usd = float(scored_ev.canonical_payload.transaction.amount_usd)
        amount_usd = (
            raw_amount_usd
            if (math.isfinite(raw_amount_usd) and raw_amount_usd >= 0.0)
            else 0.0
        )
        raw_p_fraud = float(scored_ev.canonical_payload.in_worker_lgbm_triage.p_fraud_score)
        p_fraud = raw_p_fraud if math.isfinite(raw_p_fraud) else 0.0
        is_first_time = bool(scored_ev.canonical_payload.is_first_time_device)

        with self._lock:
            self._total_events += 1
            self._all_latencies.append(total_ms)

            if scored_ev.cpu_offloaded:
                self._cpu_events += 1
                self._cpu_latencies.append(total_ms)
            else:
                self._gpu_events += 1
                self._gpu_latencies.append(total_ms)

            if scored_ev.quarantine_hit:
                self._quarantine_hits += 1

            # KPI #10: Repeat-Attack Quarantine Shielding
            is_repeat_quarantined = bool(scored_ev.quarantine_hit) or (
                scored_ev.device_id in self._quarantined_devices
            )
            if is_repeat_quarantined:
                self._repeat_quarantine_attempts += 1
                if (
                    scored_ev.quarantine_hit
                    and scored_ev.cpu_offloaded
                    and q1 == InlineAction.BLOCK_AND_LOCK
                ):
                    self._repeat_cpu_shielded += 1
            elif q3 == StorageRouting.HOT_GRAPH_QUARANTINE:
                self._quarantined_devices.add(scored_ev.device_id)

            # KPI #11: Hot-Graph Memory Efficiency
            if q3 == StorageRouting.COLD_DISPUTE_ARCHIVE:
                self._cold_routed_events += 1

            # KPI #5: Value-Weighted Fraud Recall
            if gt is not None and gt.is_fraud:
                self._fraud_sample_count += 1
                self._fraud_total_usd += amount_usd
                if q1 != InlineAction.APPROVE:
                    self._fraud_caught_usd += amount_usd
                    self._fraud_caught_count += 1

            # FinOps: Fraud Blocked USD
            if q1 == InlineAction.BLOCK_AND_LOCK and (gt is None or gt.is_fraud):
                self._fraud_blocked_usd += amount_usd

            # KPI #6: False Positive Rate
            if gt is not None and not gt.is_fraud:
                self._legit_total_count += 1
                if q1 == InlineAction.BLOCK_AND_LOCK:
                    self._legit_blocked_count += 1

            # KPI #7 & FinOps VIP Revenue Rescued
            is_vip_burst = (
                (gt is not None and gt.is_vip_burst and not gt.is_fraud)
                or (gt is None and q2 == TaxonomyCode.CLEAN_VIP_BURST)
            )
            if is_vip_burst:
                if q1 == InlineAction.APPROVE:
                    self._vip_revenue_rescued_usd += amount_usd
                if p_fraud > 0.65:
                    self._vip_lgbm_flagged_count += 1
                    if q1 == InlineAction.APPROVE:
                        self._vip_rescued_count += 1

            # KPI #8: First-Timer Cold-Start Precision
            if is_first_time and gt is not None and q1 != InlineAction.APPROVE:
                self._ft_flagged_count += 1
                if gt.is_fraud:
                    self._ft_true_pos += 1

    def _build_metric(
        self,
        key: str,
        *,
        value: Optional[float],
        secondary_value: Optional[float] = None,
        passing: Optional[bool],
        sample_count: int,
    ) -> KpiMetric:
        spec = _SPEC_BY_KEY[key]
        return KpiMetric(
            kpi_id=spec.kpi_id,
            key=spec.key,
            name=spec.name,
            pillar=spec.pillar,
            value=value,
            secondary_value=secondary_value,
            unit=spec.unit,
            target_description=spec.target_description,
            passing=passing,
            sample_count=sample_count,
        )

    def snapshot(self) -> KpiSnapshot:
        """Compute an atomic, JSON-safe snapshot across all 11 KPIs and FinOps counters."""
        with self._lock:
            total = self._total_events
            cpu = self._cpu_events
            gpu = self._gpu_events

            # KPI #1: CPU Fast-Path Latency
            cpu_p50 = _finite_percentile(self._cpu_latencies, 50.0)
            cpu_p99 = _finite_percentile(self._cpu_latencies, 99.0)
            k1_pass = (
                (cpu_p50 <= 1.5 and cpu_p99 <= 2.5)
                if (cpu_p50 is not None and cpu_p99 is not None)
                else None
            )

            # KPI #2: GPU Smart-Path Latency
            gpu_p50 = _finite_percentile(self._gpu_latencies, 50.0)
            gpu_p99 = _finite_percentile(self._gpu_latencies, 99.0)
            k2_pass = (
                (gpu_p50 <= 13.0 and gpu_p99 <= 18.5)
                if (gpu_p50 is not None and gpu_p99 is not None)
                else None
            )

            # KPI #3: Blended Pipeline SLA
            blend_p95 = _finite_percentile(self._all_latencies, 95.0)
            blend_p99 = _finite_percentile(self._all_latencies, 99.0)
            k3_pass = (
                (blend_p95 <= 6.0 and blend_p99 < 20.0)
                if (blend_p95 is not None and blend_p99 is not None)
                else None
            )

            # KPI #4: Zero-Day Policy Deployment TTL (ms)
            k4_val = self._last_policy_ttl_ms
            k4_pass = (0.0 <= k4_val < 5000.0) if k4_val is not None else None

            # KPI #5: Fraud Detection Rate (Value Recall)
            if self._fraud_total_usd > 0.0:
                k5_val: Optional[float] = round(
                    100.0 * self._fraud_caught_usd / self._fraud_total_usd, 4
                )
                k5_pass: Optional[bool] = k5_val >= 96.5
            elif self._fraud_sample_count > 0:
                k5_val = round(
                    100.0 * self._fraud_caught_count / self._fraud_sample_count, 4
                )
                k5_pass = k5_val >= 96.5
            else:
                k5_val = None
                k5_pass = None

            # KPI #6: False Positive Rate
            if self._legit_total_count > 0:
                k6_val: Optional[float] = round(
                    100.0 * self._legit_blocked_count / self._legit_total_count, 4
                )
                k6_pass: Optional[bool] = k6_val <= 0.40
            else:
                k6_val = None
                k6_pass = None

            # KPI #7: VIP High-Velocity Rescue Rate
            if self._vip_lgbm_flagged_count > 0:
                k7_val: Optional[float] = round(
                    100.0 * self._vip_rescued_count / self._vip_lgbm_flagged_count, 4
                )
                k7_pass: Optional[bool] = k7_val >= 95.0
            else:
                k7_val = None
                k7_pass = None

            # KPI #8: First-Timer Cold-Start Precision
            if self._ft_flagged_count > 0:
                k8_val: Optional[float] = round(
                    100.0 * self._ft_true_pos / self._ft_flagged_count, 4
                )
                k8_pass: Optional[bool] = k8_val >= 94.0
            else:
                k8_val = None
                k8_pass = None

            # KPI #9: CPU Fast-Path Offload Ratio
            if total > 0:
                k9_val: Optional[float] = round(100.0 * cpu / total, 4)
                k9_pass: Optional[bool] = 80.0 <= k9_val <= 85.0
            else:
                k9_val = None
                k9_pass = None

            # KPI #10: Repeat-Attack Quarantine Shielding
            if self._repeat_quarantine_attempts > 0:
                k10_val: Optional[float] = round(
                    100.0 * self._repeat_cpu_shielded / self._repeat_quarantine_attempts,
                    4,
                )
                k10_pass: Optional[bool] = (
                    self._repeat_cpu_shielded == self._repeat_quarantine_attempts
                )
            else:
                k10_val = None
                k10_pass = None

            # KPI #11: Hot-Graph Memory Efficiency
            if total > 0:
                k11_val: Optional[float] = round(
                    100.0 * self._cold_routed_events / total, 4
                )
                k11_pass: Optional[bool] = 88.0 <= k11_val <= 92.0
            else:
                k11_val = None
                k11_pass = None

            kpis = {
                "cpu_fast_path_latency_ms": self._build_metric(
                    "cpu_fast_path_latency_ms",
                    value=cpu_p50,
                    secondary_value=cpu_p99,
                    passing=k1_pass,
                    sample_count=len(self._cpu_latencies),
                ),
                "gpu_smart_path_latency_ms": self._build_metric(
                    "gpu_smart_path_latency_ms",
                    value=gpu_p50,
                    secondary_value=gpu_p99,
                    passing=k2_pass,
                    sample_count=len(self._gpu_latencies),
                ),
                "blended_pipeline_sla_ms": self._build_metric(
                    "blended_pipeline_sla_ms",
                    value=blend_p95,
                    secondary_value=blend_p99,
                    passing=k3_pass,
                    sample_count=len(self._all_latencies),
                ),
                "zero_day_policy_ttl": self._build_metric(
                    "zero_day_policy_ttl",
                    value=k4_val,
                    passing=k4_pass,
                    sample_count=self._policy_update_count,
                ),
                "fraud_detection_rate_pct": self._build_metric(
                    "fraud_detection_rate_pct",
                    value=k5_val,
                    passing=k5_pass,
                    sample_count=self._fraud_sample_count,
                ),
                "false_positive_rate_pct": self._build_metric(
                    "false_positive_rate_pct",
                    value=k6_val,
                    passing=k6_pass,
                    sample_count=self._legit_total_count,
                ),
                "vip_rescue_rate_pct": self._build_metric(
                    "vip_rescue_rate_pct",
                    value=k7_val,
                    passing=k7_pass,
                    sample_count=self._vip_lgbm_flagged_count,
                ),
                "first_timer_precision_pct": self._build_metric(
                    "first_timer_precision_pct",
                    value=k8_val,
                    passing=k8_pass,
                    sample_count=self._ft_flagged_count,
                ),
                "cpu_offload_ratio_pct": self._build_metric(
                    "cpu_offload_ratio_pct",
                    value=k9_val,
                    passing=k9_pass,
                    sample_count=total,
                ),
                "repeat_quarantine_shielding_pct": self._build_metric(
                    "repeat_quarantine_shielding_pct",
                    value=k10_val,
                    passing=k10_pass,
                    sample_count=self._repeat_quarantine_attempts,
                ),
                "hot_graph_memory_efficiency_pct": self._build_metric(
                    "hot_graph_memory_efficiency_pct",
                    value=k11_val,
                    passing=k11_pass,
                    sample_count=total,
                ),
            }

            finops = FinOpsSummary(
                gpu_cost_saved_usd=_safe_nonneg(cpu * self.gpu_cost_per_event_usd, 4),
                gpu_saved_pct=_safe_nonneg(100.0 * cpu / total if total > 0 else 0.0, 2),
                vip_revenue_rescued_usd=_safe_nonneg(self._vip_revenue_rescued_usd, 2),
                fraud_blocked_usd=_safe_nonneg(self._fraud_blocked_usd, 2),
                cold_routed_pct=_safe_nonneg(
                    100.0 * self._cold_routed_events / total if total > 0 else 0.0, 2
                ),
            )

            return KpiSnapshot(
                kpis=kpis,
                finops=finops,
                total_events=total,
                cpu_events=cpu,
                gpu_events=gpu,
                quarantine_hits=self._quarantine_hits,
                timestamp_epoch_ms=int(time.time() * 1000),
            )


__all__ = [
    "DEFAULT_GPU_COST_PER_EVENT_USD",
    "KPI_CATALOG",
    "KpiSpec",
    "KpiTracker",
]
