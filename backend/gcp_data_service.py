"""Local-first and pluggable GCP data service adapter (Pub/Sub, Bigtable, BigQuery/GCS).

Designed for zero-cost offline execution by default:
- Zero top-level ``google.cloud`` or ``google.auth`` imports.
- Zero outbound network connections on import or default instantiation.
- Lazy GCP client initialization only when ``GCP_DATA_MODE=gcp`` (or
  ``ENABLE_GCP_CLIENTS=true`` / ``enable_gcp=True``) is explicitly set.
- ``GCPDataService`` inherits ``write_cold_archive`` directly from
  ``LocalGcpDataService`` so class-level test monkeypatching on
  ``LocalGcpDataService.write_cold_archive`` applies cleanly across both classes.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Optional

from pydantic import BaseModel

from fraud_platform.schemas import RawBehaviorEvent, ScoredDecisionEvent

logger = logging.getLogger(__name__)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _to_plain_dict(obj: Any, *, by_alias: bool = True) -> dict[str, Any]:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=by_alias)
    if isinstance(obj, Mapping):
        return copy.deepcopy(dict(obj))
    raise TypeError(f"Expected BaseModel or Mapping, got {type(obj).__name__}")


class LocalGcpDataService:
    """Thread-safe local in-memory (and optional explicit-path JSONL) data adapter."""

    def __init__(
        self,
        *,
        project_id: Optional[str] = None,
        region: Optional[str] = None,
        pubsub_topic: Optional[str] = None,
        pubsub_subscription: Optional[str] = None,
        bigtable_instance_id: Optional[str] = None,
        bigtable_table_id: Optional[str] = None,
        bigquery_dataset: Optional[str] = None,
        bigquery_table: Optional[str] = None,
        gcs_bucket: Optional[str] = None,
        cold_archive_jsonl_path: Optional[Path | str] = None,
        max_cold_archive_records: int = 10_000,
        max_pubsub_queue_size: int = 10_000,
        enable_gcp: Optional[bool] = None,
        raise_on_cloud_error: bool = False,
        pubsub_publisher: Any = None,
        pubsub_subscriber: Any = None,
        bigtable_table: Any = None,
        bigquery_client: Any = None,
        gcs_client: Any = None,
    ) -> None:
        self.project_id = (
            project_id
            if project_id is not None
            else os.environ.get("GCP_PROJECT_ID", "").strip()
        )
        self.region = (
            region
            if region is not None
            else (os.environ.get("GCP_REGION", "").strip() or "us-central1")
        )
        self.pubsub_topic = (
            pubsub_topic
            if pubsub_topic is not None
            else os.environ.get("PUBSUB_TOPIC", "").strip()
        )
        self.pubsub_subscription = (
            pubsub_subscription
            if pubsub_subscription is not None
            else os.environ.get("PUBSUB_SUBSCRIPTION", "").strip()
        )
        self.bigtable_instance_id = (
            bigtable_instance_id
            if bigtable_instance_id is not None
            else os.environ.get("BIGTABLE_INSTANCE_ID", "").strip()
        )
        self.bigtable_table_id = (
            bigtable_table_id
            if bigtable_table_id is not None
            else os.environ.get("BIGTABLE_TABLE_ID", "").strip()
        )
        self.bigquery_dataset = (
            bigquery_dataset
            if bigquery_dataset is not None
            else os.environ.get("BIGQUERY_DATASET", "").strip()
        )
        self.bigquery_table = (
            bigquery_table
            if bigquery_table is not None
            else os.environ.get("BIGQUERY_TABLE", "").strip()
        )
        self.gcs_bucket = (
            gcs_bucket
            if gcs_bucket is not None
            else os.environ.get("GCS_COLD_ARCHIVE_BUCKET", "").strip()
        )

        env_jsonl = os.environ.get("COLD_ARCHIVE_JSONL_PATH", "").strip()
        resolved_jsonl = cold_archive_jsonl_path or (env_jsonl or None)
        self.cold_archive_jsonl_path: Optional[Path] = (
            Path(resolved_jsonl) if resolved_jsonl is not None else None
        )

        self.max_cold_archive_records = max(1, int(max_cold_archive_records))
        self.max_pubsub_queue_size = max(1, int(max_pubsub_queue_size))
        self.raise_on_cloud_error = bool(raise_on_cloud_error)

        if enable_gcp is None:
            data_mode = os.environ.get("GCP_DATA_MODE", "").strip().lower()
            self.gcp_enabled = (data_mode == "gcp") or _env_truthy("ENABLE_GCP_CLIENTS")
        else:
            self.gcp_enabled = bool(enable_gcp)

        self._pubsub_publisher = pubsub_publisher
        self._pubsub_subscriber = pubsub_subscriber
        self._bigtable_table = bigtable_table
        self._bigquery_client = bigquery_client
        self._gcs_client = gcs_client
        self._cloud_initialized = False

        self._lock = threading.RLock()
        self._cold_archive: deque[dict[str, Any]] = deque(
            maxlen=self.max_cold_archive_records
        )
        self._hot_quarantine: dict[str, dict[str, Any]] = {}
        self._hot_watch: dict[str, dict[str, Any]] = {}
        self._pubsub_queue: deque[dict[str, Any]] = deque(
            maxlen=self.max_pubsub_queue_size
        )

    # ------------------------------------------------------------------
    # Cloud extension hooks (no-op in pure LocalGcpDataService)
    # ------------------------------------------------------------------

    def _emit_cloud_cold_archive(self, record: dict[str, Any]) -> None:
        return None

    def _emit_cloud_bigtable(self, kind: str, record: dict[str, Any]) -> None:
        return None

    def _emit_cloud_pubsub_publish(self, payload: dict[str, Any]) -> Optional[str]:
        return None

    def _pull_cloud_pubsub(self, max_messages: int) -> Optional[list[dict[str, Any]]]:
        return None

    # ------------------------------------------------------------------
    # Cold Dispute Archive (q3 == COLD_DISPUTE_ARCHIVE)
    # ------------------------------------------------------------------

    def write_cold_archive(
        self,
        event: ScoredDecisionEvent | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a scored decision event with full canonical payload for CE 3.0 auditability."""
        record = _to_plain_dict(event, by_alias=True)
        with self._lock:
            self._cold_archive.append(record)
            jsonl_path = self.cold_archive_jsonl_path

        if jsonl_path is not None:
            try:
                jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            except Exception as exc:
                logger.warning("Cold archive JSONL write failed (non-fatal): %s", exc)
                if self.raise_on_cloud_error:
                    raise

        self._emit_cloud_cold_archive(record)
        return copy.deepcopy(record)

    def list_cold_archive(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        """Return archived cold-dispute records (deep-copied)."""
        with self._lock:
            items = list(self._cold_archive)
        if limit is not None:
            if limit <= 0:
                return []
            items = items[-int(limit) :]
        return copy.deepcopy(items)

    def cold_archive_count(self) -> int:
        """Return number of stored cold archive records."""
        with self._lock:
            return len(self._cold_archive)

    # ------------------------------------------------------------------
    # Hot-Graph Mirrors (Bigtable Quarantine / Watch)
    # ------------------------------------------------------------------

    def write_hot_quarantine(self, entry: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
        """Persist or update a HOT_GRAPH_QUARANTINE mirror record."""
        record = _to_plain_dict(entry, by_alias=True)
        key = str(
            record.get("entity_key")
            or record.get("device_id")
            or record.get("entity_id")
            or uuid.uuid4().hex
        )
        with self._lock:
            self._hot_quarantine[key] = record
        self._emit_cloud_bigtable("quarantine", record)
        return copy.deepcopy(record)

    def write_hot_watch(self, entry: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
        """Persist or update a HOT_GRAPH_WATCH mirror record."""
        record = _to_plain_dict(entry, by_alias=True)
        key = str(
            record.get("entity_key")
            or record.get("device_id")
            or record.get("entity_id")
            or uuid.uuid4().hex
        )
        with self._lock:
            self._hot_watch[key] = record
        self._emit_cloud_bigtable("watch", record)
        return copy.deepcopy(record)

    def list_hot_quarantine(self) -> list[dict[str, Any]]:
        """Return all mirrored hot quarantine entries."""
        with self._lock:
            return copy.deepcopy(list(self._hot_quarantine.values()))

    def list_hot_watch(self) -> list[dict[str, Any]]:
        """Return all mirrored hot watch entries."""
        with self._lock:
            return copy.deepcopy(list(self._hot_watch.values()))

    # ------------------------------------------------------------------
    # Pub/Sub Event Stream Adapter
    # ------------------------------------------------------------------

    def publish_event(self, event: RawBehaviorEvent | Mapping[str, Any]) -> str:
        """Enqueue a raw behavioral event locally and optionally publish to Pub/Sub."""
        payload = _to_plain_dict(event, by_alias=True)
        cloud_msg_id = self._emit_cloud_pubsub_publish(payload)
        msg_id = cloud_msg_id or f"local_{uuid.uuid4().hex[:12]}"
        envelope = {
            "message_id": msg_id,
            "published_at_ms": int(time.time() * 1000),
            "payload": payload,
        }
        with self._lock:
            self._pubsub_queue.append(envelope)
        return msg_id

    def pull_events(self, max_messages: int = 100) -> list[dict[str, Any]]:
        """Pull up to ``max_messages`` raw events from Pub/Sub or the local queue."""
        limit = max(0, int(max_messages))
        if limit == 0:
            return []

        cloud_msgs = self._pull_cloud_pubsub(limit)
        if cloud_msgs is not None:
            return cloud_msgs

        out: list[dict[str, Any]] = []
        with self._lock:
            while self._pubsub_queue and len(out) < limit:
                envelope = self._pubsub_queue.popleft()
                out.append(copy.deepcopy(envelope["payload"]))
        return out

    # ------------------------------------------------------------------
    # Lifecycle & Introspection
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all in-memory archive, mirror, and queue buffers."""
        with self._lock:
            self._cold_archive.clear()
            self._hot_quarantine.clear()
            self._hot_watch.clear()
            self._pubsub_queue.clear()

    def clear(self) -> None:
        """Alias for ``reset()``."""
        self.reset()

    def get_status(self) -> dict[str, Any]:
        """Return service mode and buffer counts without touching network sockets."""
        with self._lock:
            return {
                "mode": "gcp" if self.gcp_enabled else "local_memory",
                "gcp_enabled": self.gcp_enabled,
                "region": self.region,
                "project_id": self.project_id or None,
                "cold_archive_count": len(self._cold_archive),
                "hot_quarantine_count": len(self._hot_quarantine),
                "hot_watch_count": len(self._hot_watch),
                "pubsub_queue_depth": len(self._pubsub_queue),
            }


class GCPDataService(LocalGcpDataService):
    """Pluggable GCP Pub/Sub + Bigtable + BigQuery/GCS adapter over LocalGcpDataService.

    Deliberately inherits ``write_cold_archive`` from ``LocalGcpDataService`` so
    monkeypatching ``LocalGcpDataService.write_cold_archive`` intercepts calls on
    ``GCPDataService`` instances too.
    """

    def _has_any_cloud_target(self) -> bool:
        return self.gcp_enabled or any(
            client is not None
            for client in (
                self._pubsub_publisher,
                self._pubsub_subscriber,
                self._bigtable_table,
                self._bigquery_client,
                self._gcs_client,
            )
        )

    def _init_gcp_clients(self) -> None:
        if not self.gcp_enabled:
            return
        with self._lock:
            if self._cloud_initialized or not self.gcp_enabled:
                return
            try:
                if self._pubsub_publisher is None and self.project_id and self.pubsub_topic:
                    try:
                        from google.cloud import pubsub_v1  # type: ignore[import-not-found]

                        self._pubsub_publisher = pubsub_v1.PublisherClient()
                    except Exception as exc:
                        logger.warning("Lazy Pub/Sub PublisherClient init skipped: %s", exc)

                if self._pubsub_subscriber is None and self.project_id and self.pubsub_subscription:
                    try:
                        from google.cloud import pubsub_v1  # type: ignore[import-not-found]

                        self._pubsub_subscriber = pubsub_v1.SubscriberClient()
                    except Exception as exc:
                        logger.warning("Lazy Pub/Sub SubscriberClient init skipped: %s", exc)

                if (
                    self._bigtable_table is None
                    and self.project_id
                    and self.bigtable_instance_id
                    and self.bigtable_table_id
                ):
                    try:
                        from google.cloud import bigtable  # type: ignore[import-not-found]

                        bt_client = bigtable.Client(project=self.project_id, admin=False)
                        self._bigtable_table = bt_client.instance(self.bigtable_instance_id).table(
                            self.bigtable_table_id
                        )
                    except Exception as exc:
                        logger.warning("Lazy Bigtable client init skipped: %s", exc)

                if (
                    self._bigquery_client is None
                    and self.project_id
                    and self.bigquery_dataset
                    and self.bigquery_table
                ):
                    try:
                        from google.cloud import bigquery  # type: ignore[import-not-found]

                        self._bigquery_client = bigquery.Client(
                            project=self.project_id,
                            location=self.region,
                        )
                    except Exception as exc:
                        logger.warning("Lazy BigQuery client init skipped: %s", exc)

                if self._gcs_client is None and self.gcs_bucket:
                    try:
                        from google.cloud import storage  # type: ignore[import-not-found]

                        self._gcs_client = storage.Client(project=self.project_id or None)
                    except Exception as exc:
                        logger.warning("Lazy GCS client init skipped: %s", exc)
            finally:
                self._cloud_initialized = True

    def _emit_cloud_cold_archive(self, record: dict[str, Any]) -> None:
        if not self._has_any_cloud_target():
            return
        self._init_gcp_clients()

        if self._bigquery_client is not None and self.project_id and self.bigquery_dataset and self.bigquery_table:
            bq_errors: Any = None
            try:
                table_ref = f"{self.project_id}.{self.bigquery_dataset}.{self.bigquery_table}"
                bq_errors = self._bigquery_client.insert_rows_json(table_ref, [record])
                if bq_errors:
                    logger.warning("BigQuery cold archive insert errors: %s", bq_errors)
            except Exception as exc:
                logger.warning("BigQuery cold archive write failed (non-fatal): %s", exc)
                if self.raise_on_cloud_error:
                    raise
            if bq_errors and self.raise_on_cloud_error:
                raise RuntimeError(f"BigQuery cold archive insert errors: {bq_errors}")

        if self._gcs_client is not None and self.gcs_bucket:
            try:
                bucket = self._gcs_client.bucket(self.gcs_bucket)
                ts_ms = record.get("timestamp_epoch_ms", int(time.time() * 1000))
                ev_id = record.get("event_id", uuid.uuid4().hex[:10])
                blob = bucket.blob(f"cold_archive/{ts_ms}_{ev_id}.json")
                blob.upload_from_string(
                    json.dumps(record, separators=(",", ":")),
                    content_type="application/json",
                )
            except Exception as exc:
                logger.warning("GCS cold archive write failed (non-fatal): %s", exc)
                if self.raise_on_cloud_error:
                    raise

    def _emit_cloud_bigtable(self, kind: str, record: dict[str, Any]) -> None:
        if not self._has_any_cloud_target():
            return
        self._init_gcp_clients()
        if self._bigtable_table is None:
            return
        try:
            entity_type = str(record.get("entity_type") or "device")
            entity_id = str(
                record.get("entity_id")
                or record.get("device_id")
                or "unknown"
            )
            row_key = f"{entity_type}#{entity_id}".encode("utf-8")
            row = self._bigtable_table.direct_row(row_key)
            row.set_cell("graph", b"status", str(record.get("status", kind.upper())).encode("utf-8"))
            row.set_cell("graph", b"reason", str(record.get("reason", "")).encode("utf-8"))
            row.set_cell("graph", b"taxonomy", str(record.get("taxonomy", "")).encode("utf-8"))
            row.set_cell(
                "graph",
                b"updated_at_ms",
                str(record.get("updated_at_epoch_ms", int(time.time() * 1000))).encode("utf-8"),
            )
            row.commit()
        except Exception as exc:
            logger.warning("Bigtable %s write failed (non-fatal): %s", kind, exc)
            if self.raise_on_cloud_error:
                raise

    def _emit_cloud_pubsub_publish(self, payload: dict[str, Any]) -> Optional[str]:
        if not self._has_any_cloud_target():
            return None
        self._init_gcp_clients()
        if self._pubsub_publisher is None or not self.project_id or not self.pubsub_topic:
            return None
        try:
            topic_path = self._pubsub_publisher.topic_path(self.project_id, self.pubsub_topic)
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            future = self._pubsub_publisher.publish(topic_path, data)
            return str(future.result(timeout=2.0))
        except Exception as exc:
            logger.warning("Pub/Sub publish failed (non-fatal): %s", exc)
            if self.raise_on_cloud_error:
                raise
            return None

    def _pull_cloud_pubsub(self, max_messages: int) -> Optional[list[dict[str, Any]]]:
        if not self._has_any_cloud_target():
            return None
        self._init_gcp_clients()
        if (
            self._pubsub_subscriber is None
            or not self.project_id
            or not self.pubsub_subscription
        ):
            return None
        try:
            sub_path = self._pubsub_subscriber.subscription_path(
                self.project_id, self.pubsub_subscription
            )
            response = self._pubsub_subscriber.pull(
                request={"subscription": sub_path, "max_messages": max_messages},
                timeout=2.0,
            )
            events: list[dict[str, Any]] = []
            ack_ids: list[str] = []
            for received in getattr(response, "received_messages", []):
                raw_bytes = received.message.data
                events.append(json.loads(raw_bytes.decode("utf-8")))
                ack_ids.append(received.ack_id)
            if ack_ids:
                self._pubsub_subscriber.acknowledge(
                    request={"subscription": sub_path, "ack_ids": ack_ids}
                )
            return events
        except Exception as exc:
            logger.warning("Pub/Sub pull failed (falling back to local queue): %s", exc)
            if self.raise_on_cloud_error:
                raise
            return None


__all__ = ["GCPDataService", "LocalGcpDataService"]
