"""Inline HOT_GRAPH_QUARANTINE and HOT_GRAPH_WATCH store for Stage 0 CPU shielding."""

from __future__ import annotations

import threading
import time
from typing import Iterable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field

from fraud_platform.schemas import RiskSeverityTier, StorageRouting, TaxonomyCode


class QuarantineEntry(BaseModel):
    """Entry persisted in the Hot-Graph Quarantine / Watch store."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    entity_key: str
    entity_id: str
    entity_type: Literal["device", "user", "entity"]
    status: StorageRouting
    reason: str
    taxonomy: Optional[TaxonomyCode] = None
    severity: RiskSeverityTier = RiskSeverityTier.CRITICAL
    event_id: Optional[str] = None
    linked_entities: list[str] = Field(default_factory=list)
    created_at_epoch_ms: int
    updated_at_epoch_ms: int
    expires_at_epoch_ms: Optional[int] = None
    hit_count: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def device_id(self) -> Optional[str]:
        """Return device_id for device-scoped entries, else None."""
        return self.entity_id if self.entity_type == "device" else None


def _now_epoch_ms() -> int:
    return int(time.time() * 1000)


class HotGraphQuarantineStore:
    """Thread-safe O(1) Hot-Graph Quarantine and Watch store.

    Distinguishes hard-blocking `HOT_GRAPH_QUARANTINE` entries (Stage 0 CPU block)
    from non-blocking `HOT_GRAPH_WATCH` monitoring flags.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, QuarantineEntry] = {}
        self._device_user_links: dict[str, set[str]] = {}

    def _is_expired(self, entry: QuarantineEntry, now_ms: int) -> bool:
        return entry.expires_at_epoch_ms is not None and now_ms >= entry.expires_at_epoch_ms

    def _get_active_entry_unlocked(
        self,
        key: str,
        now_ms: int,
    ) -> Optional[QuarantineEntry]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._is_expired(entry, now_ms):
            del self._entries[key]
            return None
        return entry

    def record_link(self, device_id: str, user_id: str) -> None:
        """Record observed device_id <-> user_id graph edge for optional propagation."""
        if not device_id or not user_id:
            return
        with self._lock:
            users = self._device_user_links.setdefault(device_id, set())
            users.add(user_id)

    def is_quarantined(
        self,
        device_id: str,
        *,
        user_id: Optional[str] = None,
        card_bin: Optional[str] = None,
        linked_entities: Iterable[str] = (),
    ) -> Optional[QuarantineEntry]:
        """O(1) Stage 0 lookup returning active HOT_GRAPH_QUARANTINE entry or None.

        `HOT_GRAPH_WATCH` entries do NOT trigger Stage 0 hard-blocking.
        Shared 6-digit `card_bin` values are only matched if explicitly registered
        as a linked entity; they are never auto-quarantined globally.
        """
        if not device_id or not device_id.strip():
            return None

        now_ms = _now_epoch_ms()
        candidate_keys: list[str] = [f"device:{device_id}"]
        if user_id and user_id.strip():
            candidate_keys.append(f"user:{user_id}")
            candidate_keys.append(f"entity:{user_id}")
        if card_bin and card_bin.strip():
            candidate_keys.append(f"entity:{card_bin}")
            candidate_keys.append(f"entity:card_bin:{card_bin}")
        for eid in linked_entities:
            if eid and str(eid).strip():
                candidate_keys.append(f"entity:{eid}")

        with self._lock:
            for key in candidate_keys:
                entry = self._get_active_entry_unlocked(key, now_ms)
                if entry is not None and entry.status == StorageRouting.HOT_GRAPH_QUARANTINE:
                    entry.hit_count += 1
                    return entry.model_copy(deep=True)
            return None

    def is_watched(
        self,
        device_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> Optional[QuarantineEntry]:
        """Check whether device_id or user_id carries an active HOT_GRAPH_WATCH flag."""
        if not device_id or not device_id.strip():
            return None

        now_ms = _now_epoch_ms()
        candidate_keys = [f"device:{device_id}"]
        if user_id and user_id.strip():
            candidate_keys.append(f"user:{user_id}")
            candidate_keys.append(f"entity:{user_id}")

        with self._lock:
            for key in candidate_keys:
                entry = self._get_active_entry_unlocked(key, now_ms)
                if entry is not None and entry.status == StorageRouting.HOT_GRAPH_WATCH:
                    return entry.model_copy(deep=True)
            return None

    def _upsert_entry_unlocked(
        self,
        *,
        entity_key: str,
        entity_id: str,
        entity_type: Literal["device", "user", "entity"],
        status: StorageRouting,
        reason: str,
        taxonomy: Optional[TaxonomyCode],
        severity: RiskSeverityTier,
        event_id: Optional[str],
        linked_entities: list[str],
        now_ms: int,
        expires_at_ms: Optional[int],
        preserve_quarantine_over_watch: bool,
    ) -> QuarantineEntry:
        existing = self._get_active_entry_unlocked(entity_key, now_ms)
        if (
            preserve_quarantine_over_watch
            and existing is not None
            and existing.status == StorageRouting.HOT_GRAPH_QUARANTINE
            and status == StorageRouting.HOT_GRAPH_WATCH
        ):
            return existing

        if existing is not None:
            merged_links = sorted(set(existing.linked_entities) | set(linked_entities))
            existing.status = status
            existing.reason = reason
            existing.taxonomy = taxonomy or existing.taxonomy
            existing.severity = severity
            existing.event_id = event_id or existing.event_id
            existing.linked_entities = merged_links
            existing.updated_at_epoch_ms = now_ms
            existing.expires_at_epoch_ms = expires_at_ms
            return existing

        entry = QuarantineEntry(
            entity_key=entity_key,
            entity_id=entity_id,
            entity_type=entity_type,
            status=status,
            reason=reason,
            taxonomy=taxonomy,
            severity=severity,
            event_id=event_id,
            linked_entities=list(linked_entities),
            created_at_epoch_ms=now_ms,
            updated_at_epoch_ms=now_ms,
            expires_at_epoch_ms=expires_at_ms,
            hit_count=0,
        )
        self._entries[entity_key] = entry
        return entry

    def quarantine(
        self,
        device_id: str,
        *,
        reason: str = "HOT_GRAPH_QUARANTINE",
        taxonomy: Optional[TaxonomyCode] = None,
        severity: RiskSeverityTier = RiskSeverityTier.CRITICAL,
        event_id: Optional[str] = None,
        timestamp_epoch_ms: Optional[int] = None,
        linked_user_ids: Iterable[str] = (),
        linked_entities: Iterable[str] = (),
        ttl_seconds: Optional[float] = None,
        propagate_known_links: bool = False,
    ) -> QuarantineEntry:
        """Write or refresh a HOT_GRAPH_QUARANTINE entry for device_id and explicit linked entities."""
        if not device_id or not device_id.strip():
            raise ValueError("device_id must be a non-empty string")

        now_ms = int(timestamp_epoch_ms) if timestamp_epoch_ms is not None else _now_epoch_ms()
        expires_at_ms = (
            now_ms + int(ttl_seconds * 1000) if ttl_seconds is not None and ttl_seconds > 0 else None
        )

        with self._lock:
            explicit_users = [u for u in linked_user_ids if u and str(u).strip()]
            if propagate_known_links:
                explicit_users = sorted(
                    set(explicit_users) | self._device_user_links.get(device_id, set())
                )
            explicit_entities = [str(e) for e in linked_entities if e and str(e).strip()]
            all_links = sorted(set(explicit_users) | set(explicit_entities))

            device_entry = self._upsert_entry_unlocked(
                entity_key=f"device:{device_id}",
                entity_id=device_id,
                entity_type="device",
                status=StorageRouting.HOT_GRAPH_QUARANTINE,
                reason=reason,
                taxonomy=taxonomy,
                severity=severity,
                event_id=event_id,
                linked_entities=all_links,
                now_ms=now_ms,
                expires_at_ms=expires_at_ms,
                preserve_quarantine_over_watch=False,
            )

            for uid in explicit_users:
                self._upsert_entry_unlocked(
                    entity_key=f"user:{uid}",
                    entity_id=uid,
                    entity_type="user",
                    status=StorageRouting.HOT_GRAPH_QUARANTINE,
                    reason=f"Linked to quarantined device {device_id}: {reason}",
                    taxonomy=taxonomy,
                    severity=severity,
                    event_id=event_id,
                    linked_entities=[device_id],
                    now_ms=now_ms,
                    expires_at_ms=expires_at_ms,
                    preserve_quarantine_over_watch=False,
                )

            for eid in explicit_entities:
                self._upsert_entry_unlocked(
                    entity_key=f"entity:{eid}",
                    entity_id=eid,
                    entity_type="entity",
                    status=StorageRouting.HOT_GRAPH_QUARANTINE,
                    reason=f"Linked to quarantined device {device_id}: {reason}",
                    taxonomy=taxonomy,
                    severity=severity,
                    event_id=event_id,
                    linked_entities=[device_id],
                    now_ms=now_ms,
                    expires_at_ms=expires_at_ms,
                    preserve_quarantine_over_watch=False,
                )

            return device_entry.model_copy(deep=True)

    def watch(
        self,
        device_id: str,
        *,
        reason: str = "HOT_GRAPH_WATCH",
        taxonomy: Optional[TaxonomyCode] = None,
        severity: RiskSeverityTier = RiskSeverityTier.MEDIUM,
        event_id: Optional[str] = None,
        timestamp_epoch_ms: Optional[int] = None,
        linked_user_ids: Iterable[str] = (),
        linked_entities: Iterable[str] = (),
        ttl_seconds: Optional[float] = None,
    ) -> QuarantineEntry:
        """Write a non-blocking HOT_GRAPH_WATCH entry without downgrading active quarantines."""
        if not device_id or not device_id.strip():
            raise ValueError("device_id must be a non-empty string")

        now_ms = int(timestamp_epoch_ms) if timestamp_epoch_ms is not None else _now_epoch_ms()
        expires_at_ms = (
            now_ms + int(ttl_seconds * 1000) if ttl_seconds is not None and ttl_seconds > 0 else None
        )

        with self._lock:
            explicit_users = [u for u in linked_user_ids if u and str(u).strip()]
            explicit_entities = [str(e) for e in linked_entities if e and str(e).strip()]
            all_links = sorted(set(explicit_users) | set(explicit_entities))

            entry = self._upsert_entry_unlocked(
                entity_key=f"device:{device_id}",
                entity_id=device_id,
                entity_type="device",
                status=StorageRouting.HOT_GRAPH_WATCH,
                reason=reason,
                taxonomy=taxonomy,
                severity=severity,
                event_id=event_id,
                linked_entities=all_links,
                now_ms=now_ms,
                expires_at_ms=expires_at_ms,
                preserve_quarantine_over_watch=True,
            )
            return entry.model_copy(deep=True)

    def list_entries(
        self,
        *,
        status: Optional[StorageRouting] = None,
        include_expired: bool = False,
    ) -> list[QuarantineEntry]:
        """Return active (or all) Quarantine/Watch entries ordered by updated_at desc."""
        now_ms = _now_epoch_ms()
        with self._lock:
            if not include_expired:
                expired_keys = [
                    k for k, v in self._entries.items() if self._is_expired(v, now_ms)
                ]
                for k in expired_keys:
                    del self._entries[k]

            entries = list(self._entries.values())
            if status is not None:
                entries = [e for e in entries if e.status == status]
            entries.sort(key=lambda e: (e.updated_at_epoch_ms, e.entity_key), reverse=True)
            return [e.model_copy(deep=True) for e in entries]

    def clear(self) -> None:
        """Remove all quarantine, watch, and link entries."""
        with self._lock:
            self._entries.clear()
            self._device_user_links.clear()
