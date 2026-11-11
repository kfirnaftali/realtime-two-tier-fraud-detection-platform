"""Frozen Pydantic v2 data contracts and enumerations for the Real-Time Behavioral Fraud Detection Platform."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Optional

from pydantic import (
    AliasChoices,
    BeforeValidator,
    ConfigDict,
    Field,
    BaseModel,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# 1. Enumerations (8 frozen (str, Enum) classes)
# ---------------------------------------------------------------------------


class RiskSeverityTier(str, Enum):
    """Canvas slot q0: standardized risk severity tier."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class InlineAction(str, Enum):
    """Canvas slot q1: checkout disposition / friction action."""

    APPROVE = "APPROVE"
    STEP_UP_3DS_BIO = "STEP_UP_3DS_BIO"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    BLOCK_AND_LOCK = "BLOCK_AND_LOCK"


class TaxonomyCode(str, Enum):
    """Canvas slot q2: primary explainable classification taxonomy."""

    CLEAN_RETURNING = "CLEAN_RETURNING"
    CLEAN_VIP_BURST = "CLEAN_VIP_BURST"
    CLEAN_FIRST_TIMER = "CLEAN_FIRST_TIMER"
    ATO_PROXY_KILL_CHAIN = "ATO_PROXY_KILL_CHAIN"
    BIN_TESTING_RING = "BIN_TESTING_RING"
    FIRST_TIMER_STEALTH_BOT = "FIRST_TIMER_STEALTH_BOT"
    COERCED_APP_SCAM = "COERCED_APP_SCAM"


class StorageRouting(str, Enum):
    """Canvas slot q3: downstream state & storage routing."""

    COLD_DISPUTE_ARCHIVE = "COLD_DISPUTE_ARCHIVE"
    HOT_GRAPH_WATCH = "HOT_GRAPH_WATCH"
    HOT_GRAPH_QUARANTINE = "HOT_GRAPH_QUARANTINE"


class FingerprintConsistency(str, Enum):
    """Cold-start Pillar 1: browser/hardware fingerprint consistency."""

    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"
    CONTRADICTION = "CONTRADICTION"


class IpType(str, Enum):
    """Cold-start Pillar 2: network pipe classification."""

    RESIDENTIAL_ISP = "RESIDENTIAL_ISP"
    MOBILE_5G = "MOBILE_5G"
    RESIDENTIAL_ISP_ROTATING_PROXY = "RESIDENTIAL_ISP_ROTATING_PROXY"
    DATACENTER_ASN = "DATACENTER_ASN"
    TOR_EXIT = "TOR_EXIT"
    VPN_TUNNEL = "VPN_TUNNEL"


class EventType(str, Enum):
    """Session stream event types."""

    LOGIN_FAIL = "LOGIN_FAIL"
    LOGIN_OK = "LOGIN_OK"
    EMAIL_CHANGE = "EMAIL_CHANGE"
    CVV_FAIL = "CVV_FAIL"
    CHECKOUT = "CHECKOUT"


class PipelinePath(str, Enum):
    """Cascaded CPU -> GPU execution path taken for an event."""

    QUARANTINE_CPU_BLOCK = "QUARANTINE_CPU_BLOCK"
    LGBM_CPU_CLEAN = "LGBM_CPU_CLEAN"
    LGBM_CPU_BOT = "LGBM_CPU_BOT"
    DIFFUSION_GEMMA_SMART_PATH = "DIFFUSION_GEMMA_SMART_PATH"


def _normalize_fingerprint_consistency(value: Any) -> Any:
    if isinstance(value, str) and value == "CONTRADICTORY":
        return FingerprintConsistency.CONTRADICTION.value
    return value


# ---------------------------------------------------------------------------
# 2. Context & Cold-Start Telemetry Sub-Models
# ---------------------------------------------------------------------------


class UserContext(BaseModel):
    """Account-level user metadata."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    user_id: str = Field(min_length=1)
    account_age_days: int = Field(default=0, ge=0)
    is_vip: bool = False


class TransactionContext(BaseModel):
    """Checkout / micro-authorization transaction details."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    amount_usd: float = Field(ge=0.0, allow_inf_nan=False)
    category: str = Field(default="RETAIL", min_length=1)
    card_bin: str = Field(min_length=6, max_length=8, pattern=r"^\d{6,8}$")
    cvv_match: bool = True


class DeviceFingerprint(BaseModel):
    """Cold-Start Pillar 1: Device & browser fingerprint consistency."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    claimed_os_browser: str = Field(min_length=1)
    webgl_gpu_renderer: str = Field(min_length=1)
    screen_resolution: str = Field(min_length=3)
    system_lang: str = Field(default="en-US", min_length=2)
    timezone: str = Field(default="UTC", min_length=1)
    fingerprint_consistency: Annotated[
        FingerprintConsistency,
        BeforeValidator(_normalize_fingerprint_consistency),
    ] = FingerprintConsistency.CONSISTENT


class NetworkPipe(BaseModel):
    """Cold-Start Pillar 2: IP type, ASN, and proxy telemetry."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    ip_type: IpType
    isp_name: str = Field(min_length=1)
    asn: str = ""
    vpn_or_datacenter_asn: bool = False
    tcp_rtt_contradiction: bool = False
    city: Optional[str] = None


class BehavioralBiometrics(BaseModel):
    """Cold-Start Pillar 3: Mouse, keyboard, paste, and coercion biometrics."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    form_fill_duration_ms: int = Field(ge=0)
    mouse_movement_entropy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    scroll_count: int = Field(default=0, ge=0)
    typing_cadence_wpm: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cc_field_input_method: str = Field(
        default="TYPED_NATURAL",
        min_length=1,
        validation_alias=AliasChoices("cc_field_input_method", "cc_input_method"),
    )
    paste_detected_on_cc: bool = False
    active_call_detected: bool = Field(
        default=False,
        validation_alias=AliasChoices("active_call_detected", "active_voice_call"),
    )


class ColdStartTelemetry(BaseModel):
    """Combined 3-pillar cold-start telemetry block."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    device_fingerprint: DeviceFingerprint
    network_pipe: NetworkPipe
    behavioral_biometrics: BehavioralBiometrics


# ---------------------------------------------------------------------------
# 3. Windowing, Triage & Payload Models
# ---------------------------------------------------------------------------


class WindowPermutations(BaseModel):
    """Dataflow 5-minute device_id session window composite key permutations."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    txns_count_5m: int = Field(default=1, ge=1)
    device_id_user_id_distinct_count: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices(
            "device_id#user_id_distinct_count",
            "device_id_user_id_distinct_count",
        ),
        serialization_alias="device_id#user_id_distinct_count",
    )
    card_bin_device_id_distinct_count: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices(
            "card_bin#device_id_distinct_count",
            "card_bin_device_id_distinct_count",
        ),
        serialization_alias="card_bin#device_id_distinct_count",
    )
    prior_cvv_failures_5m: int = Field(default=0, ge=0)
    cvv_failure_rate_5m: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    geo_asn_device_id_hops: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "geo_asn#device_id_hops",
            "geo_asn_device_id_hops",
        ),
        serialization_alias="geo_asn#device_id_hops",
    )
    session_event_sequence: str = Field(
        default="",
        validation_alias=AliasChoices(
            "session_event_sequence",
            "session_kill_chain_sequence",
        ),
    )


class LGBMTriage(BaseModel):
    """In-worker LightGBM CPU fast-path triage output."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    p_fraud_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    routing_reason: str = Field(min_length=1)


class GroundTruthLabel(BaseModel):
    """Evaluation-only ground truth metadata; structurally excluded from inference."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    is_fraud: bool = False
    is_vip_burst: bool = False
    expected_taxonomy: Optional[TaxonomyCode] = None
    scenario_id: Optional[int] = Field(default=None, ge=1, le=5)


class RawBehaviorEvent(BaseModel):
    """Inbound raw behavioral session event before 5-minute window enrichment."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    event_id: str = Field(min_length=1)
    timestamp_epoch_ms: int = Field(ge=0)
    device_id: str = Field(min_length=1)
    event_type: EventType = EventType.CHECKOUT
    user_context: UserContext
    transaction: TransactionContext
    cold_start_telemetry: ColdStartTelemetry
    ground_truth_label: Optional[GroundTruthLabel] = None

    def to_inference_dict(self) -> dict[str, Any]:
        """Serialize event strictly without ground_truth_label for inference."""
        return self.model_dump(by_alias=False, exclude={"ground_truth_label"})


class CanonicalFraudPayload(BaseModel):
    """Canonical label-free payload passed from Dataflow CPU triage to DiffusionGemma."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    event_id: str = Field(min_length=1)
    timestamp_epoch_ms: int = Field(ge=0)
    device_id: str = Field(min_length=1)
    is_first_time_device: bool
    device_seen_count: int = Field(default=1, ge=1)
    user_context: UserContext
    transaction: TransactionContext
    dataflow_5m_window_permutations: WindowPermutations
    cold_start_telemetry: ColdStartTelemetry
    in_worker_lgbm_triage: LGBMTriage

    @model_validator(mode="after")
    def _validate_device_seen_consistency(self) -> CanonicalFraudPayload:
        if "device_seen_count" not in self.model_fields_set:
            self.device_seen_count = 1 if self.is_first_time_device else 2
        else:
            expected_first_time = self.device_seen_count == 1
            if self.is_first_time_device != expected_first_time:
                raise ValueError(
                    "Contradictory first-time device state: "
                    f"is_first_time_device={self.is_first_time_device} "
                    f"with device_seen_count={self.device_seen_count}"
                )
        return self

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize with canonical #-delimited wire aliases."""
        return self.model_dump(by_alias=True)


# ---------------------------------------------------------------------------
# 4. Decision, Latency, Policy & KPI Models
# ---------------------------------------------------------------------------


class DecisionSlots(BaseModel):
    """Strict 4-slot DiffusionGemma / fast-path decision readout."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    q0: RiskSeverityTier
    q1: InlineAction
    q2: TaxonomyCode
    q3: StorageRouting


class LatencyBreakdownMs(BaseModel):
    """Per-stage execution latency breakdown in milliseconds."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    window_read_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    quarantine_lookup_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    lgbm_cpu_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    psc_hop_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    diffusion_unmask_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    total_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


class ScoredDecisionEvent(BaseModel):
    """Complete scored event emitted by the cascaded fraud engine."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    event_id: str = Field(min_length=1)
    timestamp_epoch_ms: int = Field(ge=0)
    device_id: str = Field(min_length=1)
    path_taken: PipelinePath
    cpu_offloaded: bool
    quarantine_hit: bool = False
    decision_slots: DecisionSlots
    latency_breakdown_ms: LatencyBreakdownMs
    policy_version_applied: int = Field(default=0, ge=0)
    matched_policy_ids: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""
    canonical_payload: CanonicalFraudPayload

    @model_validator(mode="after")
    def _validate_path_flags(self) -> ScoredDecisionEvent:
        expected_cpu_offloaded = (
            self.path_taken != PipelinePath.DIFFUSION_GEMMA_SMART_PATH
        )
        if self.cpu_offloaded != expected_cpu_offloaded:
            raise ValueError(
                f"cpu_offloaded={self.cpu_offloaded} inconsistent with path_taken={self.path_taken}"
            )
        expected_quarantine_hit = (
            self.path_taken == PipelinePath.QUARANTINE_CPU_BLOCK
        )
        if self.quarantine_hit != expected_quarantine_hit:
            raise ValueError(
                f"quarantine_hit={self.quarantine_hit} inconsistent with path_taken={self.path_taken}"
            )
        return self


class ZeroDayPolicy(BaseModel):
    """Natural-language zero-day policy rule injected inline."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    policy_id: str = Field(min_length=1)
    rule_text: str = Field(min_length=3)
    action: InlineAction = InlineAction.BLOCK_AND_LOCK
    severity: RiskSeverityTier = RiskSeverityTier.HIGH
    author: str = Field(default="analyst", min_length=1)
    created_at_epoch_ms: int = Field(ge=0)
    updated_at_epoch_ms: int = Field(ge=0)
    propagation_ttl_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    active: bool = True
    version: int = Field(default=1, ge=1)

    @field_validator("rule_text", mode="before")
    @classmethod
    def _strip_and_validate_rule_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if len(stripped) < 3:
                raise ValueError(
                    "rule_text must be at least 3 non-whitespace characters"
                )
            return stripped
        return value


class KpiMetric(BaseModel):
    """Individual KPI metric state."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    kpi_id: int = Field(ge=1, le=11)
    key: str = Field(min_length=1)
    name: str = Field(min_length=1)
    pillar: str = Field(min_length=1)
    value: Optional[float] = Field(default=None, allow_inf_nan=False)
    secondary_value: Optional[float] = Field(default=None, allow_inf_nan=False)
    unit: str = Field(default="%", min_length=1)
    target_description: str = Field(min_length=1)
    passing: Optional[bool] = None
    sample_count: int = Field(default=0, ge=0)


class FinOpsSummary(BaseModel):
    """FinOps cost & revenue impact summary."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    gpu_cost_saved_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    gpu_saved_pct: float = Field(default=0.0, ge=0.0, le=100.0, allow_inf_nan=False)
    vip_revenue_rescued_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    fraud_blocked_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cold_routed_pct: float = Field(default=0.0, ge=0.0, le=100.0, allow_inf_nan=False)


class KpiSnapshot(BaseModel):
    """Aggregated snapshot across all 11 KPIs and FinOps counters."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    kpis: dict[str, KpiMetric] = Field(default_factory=dict)
    finops: FinOpsSummary = Field(default_factory=FinOpsSummary)
    total_events: int = Field(default=0, ge=0)
    cpu_events: int = Field(default=0, ge=0)
    gpu_events: int = Field(default=0, ge=0)
    quarantine_hits: int = Field(default=0, ge=0)
    timestamp_epoch_ms: int = Field(default=0, ge=0)
