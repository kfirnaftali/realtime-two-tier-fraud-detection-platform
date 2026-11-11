"""Stateful 5-minute device_id session window and composite key permutation builder."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

from fraud_platform.schemas import (
    EventType,
    NetworkPipe,
    RawBehaviorEvent,
    WindowPermutations,
)

WINDOW_DURATION_MS: int = 300_000


@dataclass(frozen=True)
class WindowEventRecord:
    """Compact immutable event record stored in the 5-minute sliding window."""

    timestamp_epoch_ms: int
    event_id: str
    event_type: str
    user_id: str
    card_bin: str
    cvv_match: bool
    amount_usd: float
    geo_hop_label: str
    seq_order: int = 0

    def to_state_dict(self) -> dict[str, object]:
        """Serialize to a plain dict for deterministic Beam state persistence."""
        return {
            "timestamp_epoch_ms": self.timestamp_epoch_ms,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "user_id": self.user_id,
            "card_bin": self.card_bin,
            "cvv_match": self.cvv_match,
            "amount_usd": self.amount_usd,
            "geo_hop_label": self.geo_hop_label,
            "seq_order": self.seq_order,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, object]) -> WindowEventRecord:
        """Reconstruct a WindowEventRecord from a serialized Beam state dict."""
        return cls(
            timestamp_epoch_ms=int(data["timestamp_epoch_ms"]),  # type: ignore[arg-type]
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            user_id=str(data["user_id"]),
            card_bin=str(data["card_bin"]),
            cvv_match=bool(data["cvv_match"]),
            amount_usd=float(data["amount_usd"]),  # type: ignore[arg-type]
            geo_hop_label=str(data["geo_hop_label"]),
            seq_order=int(data.get("seq_order", 0)),  # type: ignore[arg-type]
        )


def format_geo_hop_label(network_pipe: NetworkPipe) -> str:
    """Format '<City>/<ISP_Type>' hop label from NetworkPipe telemetry."""
    city = (network_pipe.city or "").strip() or (
        network_pipe.asn.strip() if network_pipe.asn else "Unknown"
    )
    isp = network_pipe.isp_name.strip().replace(" ", "_")
    return f"{city}/{isp}"


def format_sequence_token(
    record: WindowEventRecord,
    prev_ts_ms: Optional[int],
) -> str:
    """Format an individual kill-chain / session event token."""
    etype = record.event_type
    if etype == EventType.LOGIN_FAIL.value:
        return f"LOGIN_FAIL({record.user_id})"
    if etype == EventType.LOGIN_OK.value:
        return f"LOGIN_OK({record.user_id})"
    if etype == EventType.EMAIL_CHANGE.value:
        if prev_ts_ms is not None:
            dt_s = max(0, (record.timestamp_epoch_ms - prev_ts_ms) // 1000)
            if dt_s > 0:
                return f"EMAIL_CHANGE({record.user_id},+{dt_s}s)"
        return f"EMAIL_CHANGE({record.user_id})"
    if etype == EventType.CVV_FAIL.value:
        return f"CVV_FAIL({record.user_id},BIN:{record.card_bin})"

    amt = float(record.amount_usd)
    if not math.isfinite(amt):
        amt_str = str(amt)
    elif abs(amt - round(amt)) < 1e-6:
        amt_str = f"{int(round(amt))}"
    else:
        amt_str = f"{amt:.2f}"
    return f"CHECKOUT(${amt_str})"


def record_from_raw_event(
    event: RawBehaviorEvent,
    *,
    seq_order: int = 0,
) -> WindowEventRecord:
    """Project a RawBehaviorEvent into a compact WindowEventRecord."""
    return WindowEventRecord(
        timestamp_epoch_ms=int(event.timestamp_epoch_ms),
        event_id=event.event_id,
        event_type=event.event_type.value,
        user_id=event.user_context.user_id,
        card_bin=event.transaction.card_bin,
        cvv_match=bool(event.transaction.cvv_match),
        amount_usd=float(event.transaction.amount_usd),
        geo_hop_label=format_geo_hop_label(event.cold_start_telemetry.network_pipe),
        seq_order=seq_order,
    )


def _build_permutations_from_sorted(
    kept: Sequence[WindowEventRecord],
) -> WindowPermutations:
    txns_count_5m = len(kept)
    if txns_count_5m == 0:
        return WindowPermutations.model_construct(
            txns_count_5m=1,
            device_id_user_id_distinct_count=1,
            card_bin_device_id_distinct_count=1,
            prior_cvv_failures_5m=0,
            cvv_failure_rate_5m=0.0,
            geo_asn_device_id_hops=[],
            session_event_sequence="",
        )
    if txns_count_5m == 1:
        rec = kept[0]
        return WindowPermutations.model_construct(
            txns_count_5m=1,
            device_id_user_id_distinct_count=1,
            card_bin_device_id_distinct_count=1,
            prior_cvv_failures_5m=0,
            cvv_failure_rate_5m=0.0,
            geo_asn_device_id_hops=[rec.geo_hop_label],
            session_event_sequence=format_sequence_token(rec, None),
        )

    distinct_users: set[str] = set()
    distinct_bins: set[str] = set()
    geo_hops: list[str] = []
    tokens: list[str] = []
    prior_cvv_failures = 0
    prev_ts_ms: Optional[int] = None
    last_idx = txns_count_5m - 1

    for idx, rec in enumerate(kept):
        distinct_users.add(rec.user_id)
        distinct_bins.add(rec.card_bin)
        if not geo_hops or geo_hops[-1] != rec.geo_hop_label:
            geo_hops.append(rec.geo_hop_label)
        if idx < last_idx and (
            rec.event_type == EventType.CVV_FAIL.value or not rec.cvv_match
        ):
            prior_cvv_failures += 1
        tokens.append(format_sequence_token(rec, prev_ts_ms))
        prev_ts_ms = rec.timestamp_epoch_ms

    cvv_failure_rate = min(1.0, round(prior_cvv_failures / max(1, txns_count_5m), 6))
    return WindowPermutations.model_construct(
        txns_count_5m=txns_count_5m,
        device_id_user_id_distinct_count=max(1, len(distinct_users)),
        card_bin_device_id_distinct_count=max(1, len(distinct_bins)),
        prior_cvv_failures_5m=prior_cvv_failures,
        cvv_failure_rate_5m=cvv_failure_rate,
        geo_asn_device_id_hops=geo_hops,
        session_event_sequence=" -> ".join(tokens),
    )


def compute_window_permutations(
    entries: Sequence[WindowEventRecord],
    anchor_ts_ms: int,
    window_ms: int = WINDOW_DURATION_MS,
) -> tuple[list[WindowEventRecord], WindowPermutations]:
    """Evict events older than window_ms (> 300,000 ms) and compute composite permutations.

    Eviction rule: events with timestamp_epoch_ms >= anchor_ts_ms - window_ms remain
    in-window (inclusive 5-minute boundary); events strictly older (> 300,000 ms) are evicted.
    """
    cutoff_ms = int(anchor_ts_ms) - int(window_ms)
    kept = sorted(
        (e for e in entries if e.timestamp_epoch_ms >= cutoff_ms),
        key=lambda e: (e.timestamp_epoch_ms, e.seq_order),
    )

    if not kept:
        return [], _build_permutations_from_sorted(())

    return kept, _build_permutations_from_sorted(kept)


@dataclass
class _DeviceSessionState:
    seen_count: int = 0
    max_ts_ms: int = 0
    seq_counter: int = 0
    events: deque[WindowEventRecord] = None  # type: ignore[assignment]
    last_permutations: Optional[WindowPermutations] = None

    def __post_init__(self) -> None:
        if self.events is None:
            self.events = deque()


class SessionWindowAggregator:
    """Thread-safe in-memory 5-minute device_id session window aggregator.

    Maintains lifetime `device_seen_count` independently of the 5-minute (300,000 ms)
    sliding window so expired returning devices are never misclassified as first-timers.
    """

    def __init__(self, window_ms: int = WINDOW_DURATION_MS) -> None:
        if window_ms <= 0:
            raise ValueError("window_ms must be > 0")
        self.window_ms = int(window_ms)
        self._lock = threading.RLock()
        self._devices: dict[str, _DeviceSessionState] = {}

    def ingest_and_build_permutations(
        self,
        event: RawBehaviorEvent,
    ) -> tuple[WindowPermutations, int, float]:
        """Ingest event into its device_id window and return (permutations, seen_count, read_ms)."""
        t0 = time.perf_counter_ns()
        with self._lock:
            state = self._devices.get(event.device_id)
            if state is None:
                state = _DeviceSessionState()
                self._devices[event.device_id] = state

            state.seen_count += 1
            state.seq_counter += 1
            ev_ts = int(event.timestamp_epoch_ms)
            is_monotonic = (not state.events) or (ev_ts >= state.events[-1].timestamp_epoch_ms)
            if ev_ts > state.max_ts_ms:
                state.max_ts_ms = ev_ts

            record = record_from_raw_event(event, seq_order=state.seq_counter)
            state.events.append(record)

            if is_monotonic:
                cutoff_ms = state.max_ts_ms - self.window_ms
                events_dq = state.events
                while events_dq and events_dq[0].timestamp_epoch_ms < cutoff_ms:
                    events_dq.popleft()
                perms = _build_permutations_from_sorted(events_dq)
            else:
                kept, perms = compute_window_permutations(
                    list(state.events),
                    anchor_ts_ms=state.max_ts_ms,
                    window_ms=self.window_ms,
                )
                state.events = deque(kept)

            state.last_permutations = perms
            seen_count = state.seen_count

        window_read_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
        return perms, seen_count, window_read_ms

    def peek_permutations(
        self,
        event: RawBehaviorEvent,
    ) -> tuple[WindowPermutations, int]:
        """Non-mutating preview of window permutations including `event` plus prior seen count."""
        with self._lock:
            state = self._devices.get(event.device_id)
            if state is None:
                record = record_from_raw_event(event, seq_order=1)
                _, perms = compute_window_permutations(
                    [record],
                    anchor_ts_ms=record.timestamp_epoch_ms,
                    window_ms=self.window_ms,
                )
                return perms, 0

            anchor = max(state.max_ts_ms, int(event.timestamp_epoch_ms))
            record = record_from_raw_event(event, seq_order=state.seq_counter + 1)
            combined = list(state.events)
            combined.append(record)
            _, perms = compute_window_permutations(
                combined,
                anchor_ts_ms=anchor,
                window_ms=self.window_ms,
            )
            return perms, state.seen_count

    def seed_device_history(self, device_id: str, seen_count: int) -> None:
        """Seed lifetime device_seen_count for returning-device simulation without warmup events."""
        if seen_count < 0:
            raise ValueError("seen_count must be >= 0")
        with self._lock:
            state = self._devices.get(device_id)
            if state is None:
                state = _DeviceSessionState(seen_count=seen_count)
                self._devices[device_id] = state
            else:
                state.seen_count = max(state.seen_count, seen_count)

    def get_device_seen_count(self, device_id: str) -> int:
        """Return lifetime seen count for device_id (0 if never seen)."""
        with self._lock:
            state = self._devices.get(device_id)
            return state.seen_count if state is not None else 0

    def get_window_snapshot(self, device_id: str) -> Optional[WindowPermutations]:
        """Return the most recent WindowPermutations snapshot for device_id, if any."""
        with self._lock:
            state = self._devices.get(device_id)
            return state.last_permutations if state is not None else None

    def clear(self) -> None:
        """Reset all per-device window and lifetime seen-count state."""
        with self._lock:
            self._devices.clear()
