"""Live Zero-Day Natural-Language Policy Engine with deterministic zero-eval AST compiler."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from pydantic import BaseModel, ConfigDict, Field

from fraud_platform.schemas import (
    CanonicalFraudPayload,
    InlineAction,
    RiskSeverityTier,
    StorageRouting,
    TaxonomyCode,
    ZeroDayPolicy,
)

MIN_RULE_TEXT_LEN: int = 3
MAX_RULE_TEXT_LEN: int = 2000
MAX_TOKENS: int = 256
MAX_AST_DEPTH: int = 32

ACTION_PRIORITY: dict[InlineAction, int] = {
    InlineAction.BLOCK_AND_LOCK: 3,
    InlineAction.MANUAL_REVIEW: 2,
    InlineAction.STEP_UP_3DS_BIO: 1,
    InlineAction.APPROVE: 0,
}

SEVERITY_PRIORITY: dict[RiskSeverityTier, int] = {
    RiskSeverityTier.CRITICAL: 3,
    RiskSeverityTier.HIGH: 2,
    RiskSeverityTier.MEDIUM: 1,
    RiskSeverityTier.LOW: 0,
}

STORAGE_PRIORITY: dict[StorageRouting, int] = {
    StorageRouting.HOT_GRAPH_QUARANTINE: 2,
    StorageRouting.HOT_GRAPH_WATCH: 1,
    StorageRouting.COLD_DISPUTE_ARCHIVE: 0,
}


# ---------------------------------------------------------------------------
# 1. Static Field Registry (All CanonicalFraudPayload fields)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FieldSpec:
    canonical_name: str
    value_type: str  # "float" | "int" | "bool" | "str" | "str_upper" | "str_list"
    extractor: Callable[[CanonicalFraudPayload], Any]
    aliases: tuple[str, ...] = ()


_FIELD_SPECS: tuple[_FieldSpec, ...] = (
    # Top-level
    _FieldSpec("event_id", "str", lambda p: p.event_id),
    _FieldSpec("timestamp_epoch_ms", "int", lambda p: p.timestamp_epoch_ms),
    _FieldSpec("device_id", "str", lambda p: p.device_id, ("device",)),
    _FieldSpec(
        "is_first_time_device",
        "bool",
        lambda p: p.is_first_time_device,
        ("first_timer", "first_time_device", "is_first_timer"),
    ),
    _FieldSpec(
        "device_seen_count",
        "int",
        lambda p: p.device_seen_count,
        ("device_seen", "seen_count"),
    ),
    # UserContext
    _FieldSpec("user_id", "str", lambda p: p.user_context.user_id, ("user",)),
    _FieldSpec(
        "account_age_days",
        "int",
        lambda p: p.user_context.account_age_days,
        ("account_age", "tenure_days"),
    ),
    _FieldSpec("is_vip", "bool", lambda p: p.user_context.is_vip, ("vip",)),
    # TransactionContext
    _FieldSpec(
        "amount_usd",
        "float",
        lambda p: p.transaction.amount_usd,
        ("amount", "tx_amount", "transaction_amount", "transactionamt"),
    ),
    _FieldSpec(
        "category",
        "str_upper",
        lambda p: p.transaction.category.upper(),
        ("product_category", "merchant_category", "productcd"),
    ),
    _FieldSpec("card_bin", "str", lambda p: p.transaction.card_bin, ("bin",)),
    _FieldSpec(
        "cvv_match",
        "bool",
        lambda p: p.transaction.cvv_match,
        ("cvv", "cvv_ok"),
    ),
    # WindowPermutations
    _FieldSpec(
        "txns_count_5m",
        "int",
        lambda p: p.dataflow_5m_window_permutations.txns_count_5m,
        ("velocity", "txns_5m", "attempts_5m"),
    ),
    _FieldSpec(
        "device_id#user_id_distinct_count",
        "int",
        lambda p: p.dataflow_5m_window_permutations.device_id_user_id_distinct_count,
        (
            "device_id_user_id_distinct_count",
            "distinct_users_5m",
            "distinct_users",
            "device_id#user_id",
        ),
    ),
    _FieldSpec(
        "card_bin#device_id_distinct_count",
        "int",
        lambda p: p.dataflow_5m_window_permutations.card_bin_device_id_distinct_count,
        (
            "card_bin_device_id_distinct_count",
            "distinct_bins_5m",
            "distinct_bins",
            "card_bin#device_id",
        ),
    ),
    _FieldSpec(
        "prior_cvv_failures_5m",
        "int",
        lambda p: p.dataflow_5m_window_permutations.prior_cvv_failures_5m,
        ("cvv_failures_5m", "cvv_failures", "prior_cvv_failures"),
    ),
    _FieldSpec(
        "cvv_failure_rate_5m",
        "float",
        lambda p: p.dataflow_5m_window_permutations.cvv_failure_rate_5m,
        ("cvv_fail_rate", "cvv_failure_rate"),
    ),
    _FieldSpec(
        "geo_asn#device_id_hops",
        "str_list",
        lambda p: p.dataflow_5m_window_permutations.geo_asn_device_id_hops,
        (
            "geo_asn_device_id_hops",
            "geo_hops",
            "geo_hops_count_5m",
            "geo_asn#device_id",
        ),
    ),
    _FieldSpec(
        "session_event_sequence",
        "str",
        lambda p: p.dataflow_5m_window_permutations.session_event_sequence,
        ("session_kill_chain_sequence", "kill_chain", "session_sequence"),
    ),
    # DeviceFingerprint
    _FieldSpec(
        "claimed_os_browser",
        "str",
        lambda p: p.cold_start_telemetry.device_fingerprint.claimed_os_browser,
        ("os_browser", "user_agent", "claimed_os"),
    ),
    _FieldSpec(
        "webgl_gpu_renderer",
        "str",
        lambda p: p.cold_start_telemetry.device_fingerprint.webgl_gpu_renderer,
        ("webgl", "gpu_renderer", "webgl_renderer"),
    ),
    _FieldSpec(
        "screen_resolution",
        "str",
        lambda p: p.cold_start_telemetry.device_fingerprint.screen_resolution,
        ("resolution", "screen"),
    ),
    _FieldSpec(
        "system_lang",
        "str",
        lambda p: p.cold_start_telemetry.device_fingerprint.system_lang,
        ("lang", "locale"),
    ),
    _FieldSpec(
        "timezone",
        "str",
        lambda p: p.cold_start_telemetry.device_fingerprint.timezone,
        ("tz",),
    ),
    _FieldSpec(
        "fingerprint_consistency",
        "str_upper",
        lambda p: p.cold_start_telemetry.device_fingerprint.fingerprint_consistency.value,
        ("fp_consistency", "fingerprint"),
    ),
    # NetworkPipe
    _FieldSpec(
        "ip_type",
        "str_upper",
        lambda p: p.cold_start_telemetry.network_pipe.ip_type.value,
        ("network_type", "ip"),
    ),
    _FieldSpec(
        "isp_name",
        "str",
        lambda p: p.cold_start_telemetry.network_pipe.isp_name,
        ("isp",),
    ),
    _FieldSpec(
        "asn",
        "str_upper",
        lambda p: p.cold_start_telemetry.network_pipe.asn.upper(),
        ("network_asn",),
    ),
    _FieldSpec(
        "vpn_or_datacenter_asn",
        "bool",
        lambda p: p.cold_start_telemetry.network_pipe.vpn_or_datacenter_asn,
        ("vpn_or_datacenter",),
    ),
    _FieldSpec(
        "tcp_rtt_contradiction",
        "bool",
        lambda p: p.cold_start_telemetry.network_pipe.tcp_rtt_contradiction,
        ("rtt_contradiction",),
    ),
    _FieldSpec(
        "city",
        "str",
        lambda p: p.cold_start_telemetry.network_pipe.city or "",
        ("geo_city",),
    ),
    # BehavioralBiometrics
    _FieldSpec(
        "form_fill_duration_ms",
        "int",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.form_fill_duration_ms,
        ("form_fill_ms", "form_fill_duration", "form_fill"),
    ),
    _FieldSpec(
        "mouse_movement_entropy",
        "float",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.mouse_movement_entropy,
        ("mouse_entropy", "entropy"),
    ),
    _FieldSpec(
        "scroll_count",
        "int",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.scroll_count,
        ("scrolls",),
    ),
    _FieldSpec(
        "typing_cadence_wpm",
        "float",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.typing_cadence_wpm,
        ("typing_wpm", "wpm"),
    ),
    _FieldSpec(
        "cc_field_input_method",
        "str_upper",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.cc_field_input_method.upper(),
        ("cc_input_method",),
    ),
    _FieldSpec(
        "paste_detected_on_cc",
        "bool",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.paste_detected_on_cc,
        ("paste_on_cc", "cc_paste"),
    ),
    _FieldSpec(
        "active_call_detected",
        "bool",
        lambda p: p.cold_start_telemetry.behavioral_biometrics.active_call_detected,
        ("active_voice_call", "active_call"),
    ),
    # LGBMTriage
    _FieldSpec(
        "p_fraud_score",
        "float",
        lambda p: p.in_worker_lgbm_triage.p_fraud_score,
        ("p_fraud", "lgbm_score"),
    ),
    _FieldSpec(
        "routing_reason",
        "str",
        lambda p: p.in_worker_lgbm_triage.routing_reason,
    ),
)

_FIELD_REGISTRY: dict[str, _FieldSpec] = {}
for _spec in _FIELD_SPECS:
    _FIELD_REGISTRY[_spec.canonical_name.lower()] = _spec
    for _alias in _spec.aliases:
        _FIELD_REGISTRY[_alias.lower()] = _spec


# ---------------------------------------------------------------------------
# 2. AST Nodes
# ---------------------------------------------------------------------------


class RuleNode(Protocol):
    """Protocol for compiled policy AST nodes."""

    def matches(self, payload: CanonicalFraudPayload) -> bool: ...
    def describe(self) -> str: ...


@dataclass(frozen=True)
class ConditionLeaf:
    field: str
    op: str
    value: Any
    raw_phrase: str

    def matches(self, payload: CanonicalFraudPayload) -> bool:
        spec = _FIELD_REGISTRY[self.field.lower()]
        actual = spec.extractor(payload)
        op = self.op
        expected = self.value

        if spec.value_type == "str_list":
            if op in {"contains", "icontains"}:
                needle = str(expected).lower() if op == "icontains" else str(expected)
                items = [str(x).lower() if op == "icontains" else str(x) for x in actual]
                return any(needle in item for item in items)
            if op == "startswith":
                needle = str(expected).lower()
                return any(str(x).lower().startswith(needle) for x in actual)
            actual = len(actual)

        if spec.value_type == "str_upper":
            if isinstance(expected, tuple):
                expected = tuple(str(x).upper() for x in expected)
            elif isinstance(expected, str):
                expected = expected.upper()
            actual = str(actual).upper()
        elif spec.value_type == "str":
            actual = str(actual)

        if op == "eq":
            return bool(actual == expected)
        if op == "ne":
            return bool(actual != expected)
        if op == "gt":
            return bool(actual > expected)
        if op == "ge":
            return bool(actual >= expected)
        if op == "lt":
            return bool(actual < expected)
        if op == "le":
            return bool(actual <= expected)
        if op == "in":
            return bool(actual in expected)
        if op == "not_in":
            return bool(actual not in expected)
        if op == "contains":
            return str(expected) in str(actual)
        if op == "icontains":
            return str(expected).lower() in str(actual).lower()
        if op == "startswith":
            return str(actual).lower().startswith(str(expected).lower())
        raise ValueError(f"Unsupported operator: {op}")

    def describe(self) -> str:
        return f"({self.field} {self.op} {self.value!r})"


@dataclass(frozen=True)
class NotNode:
    child: RuleNode

    def matches(self, payload: CanonicalFraudPayload) -> bool:
        return not self.child.matches(payload)

    def describe(self) -> str:
        return f"(NOT {self.child.describe()})"


@dataclass(frozen=True)
class AndNode:
    children: tuple[RuleNode, ...]

    def matches(self, payload: CanonicalFraudPayload) -> bool:
        return all(child.matches(payload) for child in self.children)

    def describe(self) -> str:
        return "(" + " AND ".join(c.describe() for c in self.children) + ")"


@dataclass(frozen=True)
class OrNode:
    children: tuple[RuleNode, ...]

    def matches(self, payload: CanonicalFraudPayload) -> bool:
        return any(child.matches(payload) for child in self.children)

    def describe(self) -> str:
        return "(" + " OR ".join(c.describe() for c in self.children) + ")"


# ---------------------------------------------------------------------------
# 3. Deterministic NL Rule Compiler (3 Stages, ReDoS-safe, Zero eval)
# ---------------------------------------------------------------------------

_ACTION_PATTERNS: tuple[tuple[re.Pattern[str], InlineAction], ...] = (
    (re.compile(r"\b(?:block_and_lock|block\s+and\s+lock|hard\s+block|block|deny|reject|lock)\b", re.I), InlineAction.BLOCK_AND_LOCK),
    (re.compile(r"\b(?:manual_review|manual\s+review|analyst\s+review|escalate|hold|review|flag)\b", re.I), InlineAction.MANUAL_REVIEW),
    (re.compile(r"\b(?:step_up_3ds_bio|step[- ]up(?:\s+3ds(?:\s+bio)?)?|3ds|passkey|biometric|challenge|mfa)\b", re.I), InlineAction.STEP_UP_3DS_BIO),
    (re.compile(r"\b(?:approve|allow|permit|rescue|whitelist)\b", re.I), InlineAction.APPROVE),
)

_SEVERITY_PATTERNS: tuple[tuple[re.Pattern[str], RiskSeverityTier], ...] = (
    (re.compile(r"\bcritical\b", re.I), RiskSeverityTier.CRITICAL),
    (re.compile(r"\bhigh\b", re.I), RiskSeverityTier.HIGH),
    (re.compile(r"\bmedium\b", re.I), RiskSeverityTier.MEDIUM),
    (re.compile(r"\blow\b", re.I), RiskSeverityTier.LOW),
)

_STORAGE_PATTERNS: tuple[tuple[re.Pattern[str], StorageRouting], ...] = (
    (re.compile(r"\b(?:hot_graph_quarantine|quarantine)\b", re.I), StorageRouting.HOT_GRAPH_QUARANTINE),
    (re.compile(r"\b(?:hot_graph_watch|watch)\b", re.I), StorageRouting.HOT_GRAPH_WATCH),
    (re.compile(r"\b(?:cold_dispute_archive|cold\s+archive|archive)\b", re.I), StorageRouting.COLD_DISPUTE_ARCHIVE),
)

_LEADING_DIRECTIVE_RE = re.compile(
    r"^\s*(?:(?:(?:,\s*)?(?:and|then)|,)\s+)?(?:(?:require|send\s+to|route\s+to|trigger|enforce|apply|set)\b\s*)?"
    r"(?:block_and_lock|block\s+and\s+lock|hard\s+block|block|deny|reject|lock|"
    r"manual_review|manual\s+review|analyst\s+review|escalate|hold|review|flag|"
    r"step_up_3ds_bio|step[- ]up(?:\s+3ds(?:\s+bio)?)?|3ds|passkey|biometric|challenge|mfa|"
    r"approve|allow|permit|rescue|whitelist)\b"
    r"(?:\s+(?:all|any|transactions?|orders?|purchases?|checkouts?|events?|attempts?)\b)?"
    r"(?:\s*(?:\b(?:when|if|where|with|for|on)\b|:))?\s*",
    re.I,
)
_LEADING_MODIFIER_RE = re.compile(
    r"^\s*(?:(?:(?:,\s*)?(?:and|then)|,)\s+)?(?:(?:send\s+to|route\s+to|put\s+in|add\s+to|mark(?:\s+as)?|flag\s+as|set(?:\s+severity)?(?:\s+to)?|as)\s+)?"
    r"(?:hot_graph_quarantine|quarantine|hot_graph_watch|watch|cold_dispute_archive|cold\s+archive|archive|"
    r"critical|high|medium|low)\b"
    r"(?:\s+(?:all|any|transactions?|orders?|purchases?|checkouts?|events?|attempts?)\b)?"
    r"(?:\s*(?:\b(?:when|if|where|with|for|on)\b|:))?\s*",
    re.I,
)
_TRAILING_DIRECTIVE_RE = re.compile(
    r"(?:\s*(?:(?:then|,)\s*)?\band\b\s+|\s*(?:then|,)\s*|\s+)"
    r"(?:(?:require|send\s+to|route\s+to|put\s+in|add\s+to|mark(?:\s+as)?|flag\s+as|set(?:\s+severity)?(?:\s+to)?|trigger|enforce)\b\s*)?"
    r"\b(?:block_and_lock|block\s+and\s+lock|hard\s+block|block|deny|reject|lock|"
    r"manual_review|manual\s+review|analyst\s+review|escalate|hold|review|flag|"
    r"step_up_3ds_bio|step[- ]up(?:\s+3ds(?:\s+bio)?)?|3ds|passkey|biometric|challenge|mfa|"
    r"approve|allow|permit|rescue|whitelist|"
    r"hot_graph_quarantine|quarantine|hot_graph_watch|watch|cold_dispute_archive|cold\s+archive|archive|"
    r"critical|high|medium|low)(?:\s*\.)?\s*$",
    re.I,
)
_PRECEDED_BY_OPERATOR_RE = re.compile(
    r"(?:==|!=|>=|<=|>|<|=|\bis(?:\s+not)?|\bequals|\bi?contains|\bstarts\s+with)\s*$",
    re.I,
)


def _strip_directive_clauses(stripped: str) -> str:
    """Strip leading and trailing NL action/storage/severity directives safely."""
    cond = stripped
    for _ in range(6):
        updated = _LEADING_MODIFIER_RE.sub("", cond)
        updated = _LEADING_DIRECTIVE_RE.sub("", updated)
        if updated == cond:
            break
        cond = updated
    for _ in range(6):
        m = _TRAILING_DIRECTIVE_RE.search(cond)
        if m is None:
            break
        prefix = cond[: m.start()]
        if _PRECEDED_BY_OPERATOR_RE.search(prefix):
            break
        cond = prefix
    cond = cond.strip()
    return cond if cond else stripped

# Explicit expression matcher: <field> <op> <value>
_EXPLICIT_EXPR_RE = re.compile(
    r"(?P<field>[A-Za-z][A-Za-z0-9_#]*)\s*"
    r"(?P<op>==|!=|>=|<=|>|<|=|\bnot\s+in\b|\bin\b|\bis\s+not\b|\bis\b|\bcontains\b|\bicontains\b|\bstarts\s+with\b|\bequals\b)\s*"
    r"(?P<val>\[[^\]]*\]|\"[^\"]*\"|'[^']*'|\$?\s*-?\d+(?:\.\d+)?\s*(?:milliseconds?|millis|ms|seconds?|sec|s|usd|dollars?|%)?|[A-Za-z0-9_.:/\-#]+)",
    re.I,
)

# NL comparative patterns
_NL_AMOUNT_OVER_RE = re.compile(
    r"(?:(?:amount_usd|amount|orders?|purchases?|transactions?|txns?)\s+)?(?:over|above|greater\s+than|more\s+than|exceeding)\s*\$?\s*(\d+(?:\.\d+)?)(?:\s*(?:usd|dollars?))?\b",
    re.I,
)
_NL_AMOUNT_UNDER_RE = re.compile(
    r"(?:(?:amount_usd|amount|orders?|purchases?|transactions?|txns?)\s+)?(?:under|below|less\s+than)\s*\$?\s*(\d+(?:\.\d+)?)(?:\s*(?:usd|dollars?))?\b",
    re.I,
)
_NL_AMOUNT_BETWEEN_RE = re.compile(
    r"between\s*\$?\s*(\d+(?:\.\d+)?)(?:\s*(?:usd|dollars?))?\s*(?:and|to|-)\s*\$?\s*(\d+(?:\.\d+)?)(?:\s*(?:usd|dollars?))?\b",
    re.I,
)
_NL_FORM_FILL_UNDER_RE = re.compile(
    r"form\s+fill(?:\s+duration)?\s*(?:under|below|less\s+than|<)\s*(\d+(?:\.\d+)?)\s*(milliseconds?|millis|ms|seconds?|sec|s)?\b",
    re.I,
)
_NL_FORM_FILL_OVER_RE = re.compile(
    r"form\s+fill(?:\s+duration)?\s*(?:over|above|greater\s+than|more\s+than|>)\s*(\d+(?:\.\d+)?)\s*(milliseconds?|millis|ms|seconds?|sec|s)?\b",
    re.I,
)
_NL_BIN_RE = re.compile(r"\bbin[:\s]+(\d{6,8})\b", re.I)
_NL_ASN_RE = re.compile(r"\bAS(\d{2,8})\b", re.I)

_NL_PHRASE_RULES: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], RuleNode]], ...] = (
    (_NL_AMOUNT_BETWEEN_RE, lambda m: AndNode((
        ConditionLeaf("amount_usd", "ge", _require_finite_float(float(m.group(1)), m.group(1)), m.group(0)),
        ConditionLeaf("amount_usd", "le", _require_finite_float(float(m.group(2)), m.group(2)), m.group(0)),
    ))),
    (_NL_FORM_FILL_UNDER_RE, lambda m: ConditionLeaf(
        "form_fill_duration_ms",
        "lt",
        _parse_duration_ms(m.group(1), m.group(2)),
        m.group(0),
    )),
    (_NL_FORM_FILL_OVER_RE, lambda m: ConditionLeaf(
        "form_fill_duration_ms",
        "gt",
        _parse_duration_ms(m.group(1), m.group(2)),
        m.group(0),
    )),
    (_NL_AMOUNT_OVER_RE, lambda m: ConditionLeaf("amount_usd", "gt", _require_finite_float(float(m.group(1)), m.group(1)), m.group(0))),
    (_NL_AMOUNT_UNDER_RE, lambda m: ConditionLeaf("amount_usd", "lt", _require_finite_float(float(m.group(1)), m.group(1)), m.group(0))),
    (_NL_BIN_RE, lambda m: ConditionLeaf("card_bin", "eq", m.group(1), m.group(0))),
    (_NL_ASN_RE, lambda m: ConditionLeaf("asn", "eq", f"AS{m.group(1)}", m.group(0))),
    # Categories
    (re.compile(r"\b(?:DIGITAL_GIFT_CARD|digital\s+gift\s+cards?|gift\s+cards?)\b", re.I),
     lambda m: ConditionLeaf("category", "eq", "DIGITAL_GIFT_CARD", m.group(0))),
    (re.compile(r"\bELECTRONICS\b|\belectronics\b", re.I),
     lambda m: ConditionLeaf("category", "eq", "ELECTRONICS", m.group(0))),
    (re.compile(r"\b(?:MICRO_AUTH|micro[- ]?auths?)\b", re.I),
     lambda m: ConditionLeaf("category", "eq", "MICRO_AUTH", m.group(0))),
    (re.compile(r"\bRETAIL\b|\bretail\b", re.I),
     lambda m: ConditionLeaf("category", "eq", "RETAIL", m.group(0))),
    # IP types (longest first)
    (re.compile(r"\b(?:RESIDENTIAL_ISP_ROTATING_PROXY|(?:residential\s+)?rotating\s+prox(?:y|ies)|residential\s+prox(?:y|ies))\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "RESIDENTIAL_ISP_ROTATING_PROXY", m.group(0))),
    (re.compile(r"\b(?:DATACENTER_ASN|datacenter(?:\s+(?:asn|ips?))?|cloud\s+asn)\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "DATACENTER_ASN", m.group(0))),
    (re.compile(r"\b(?:TOR_EXIT|tor(?:\s+(?:exits?|nodes?))?)\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "TOR_EXIT", m.group(0))),
    (re.compile(r"\b(?:VPN_TUNNEL|vpn(?:\s+(?:tunnels?|ips?))?)\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "VPN_TUNNEL", m.group(0))),
    (re.compile(r"\b(?:MOBILE_5G|mobile\s+5g)\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "MOBILE_5G", m.group(0))),
    (re.compile(r"\b(?:RESIDENTIAL_ISP|residential\s+isp)\b", re.I),
     lambda m: ConditionLeaf("ip_type", "eq", "RESIDENTIAL_ISP", m.group(0))),
    # Fingerprint & WebGL
    (re.compile(r"\b(?:google\s+)?swiftshader\b", re.I),
     lambda m: ConditionLeaf("webgl_gpu_renderer", "icontains", "SwiftShader", m.group(0))),
    (re.compile(r"\bfingerprint\s+contradiction\b", re.I),
     lambda m: ConditionLeaf("fingerprint_consistency", "eq", "CONTRADICTION", m.group(0))),
    # Biometrics & Window NL phrases
    (re.compile(r"\b(?:paste_detected_on_cc|pasted?\s+(?:detected\s+)?(?:on\s+)?(?:cc|card)|copy[- ]?paste)\b", re.I),
     lambda m: ConditionLeaf("paste_detected_on_cc", "eq", True, m.group(0))),
    (re.compile(r"\b(?:active_call_detected|active[_ ](?:voice|phone)[_ ]?call|on\s+(?:an?\s+)?(?:active\s+)?(?:phone|voice)?\s*call)\b", re.I),
     lambda m: ConditionLeaf("active_call_detected", "eq", True, m.group(0))),
    (re.compile(r"\b(?:zero|no)\s+mouse(?:\s+movement)?\b", re.I),
     lambda m: ConditionLeaf("mouse_movement_entropy", "le", 0.01, m.group(0))),
    (re.compile(r"\b(?:zero|no)\s+scroll(?:s|ing)?\b", re.I),
     lambda m: ConditionLeaf("scroll_count", "eq", 0, m.group(0))),
    (re.compile(r"\b(?:distinct\s+users|multi[- ]?user|multiple\s+users)\b", re.I),
     lambda m: ConditionLeaf("device_id#user_id_distinct_count", "gt", 1, m.group(0))),
    (re.compile(r"\b(?:multiple\s+bins|multiple\s+cards|distinct\s+bins)\b", re.I),
     lambda m: ConditionLeaf("card_bin#device_id_distinct_count", "gt", 1, m.group(0))),
    (re.compile(r"\b(?:geo\s+hops|ip\s+hops|multiple\s+cities|rotating\s+cities)\b", re.I),
     lambda m: ConditionLeaf("geo_asn#device_id_hops", "gt", 1, m.group(0))),
    (re.compile(r"\b(?:first[- ]?time(?:r|\s+devices?)?|new\s+devices?)\b", re.I),
     lambda m: ConditionLeaf("is_first_time_device", "eq", True, m.group(0))),
    (re.compile(r"\breturning\s+devices?\b", re.I),
     lambda m: ConditionLeaf("is_first_time_device", "eq", False, m.group(0))),
    (re.compile(r"\bnon[- ]?vip\b", re.I),
     lambda m: ConditionLeaf("is_vip", "eq", False, m.group(0))),
    (re.compile(r"\bvip\b", re.I),
     lambda m: ConditionLeaf("is_vip", "eq", True, m.group(0))),
    (re.compile(r"\b(?:cvv\s+fail(?:ure)?s?|cvv\s+mismatch)\b", re.I),
     lambda m: OrNode((
         ConditionLeaf("cvv_match", "eq", False, m.group(0)),
         ConditionLeaf("prior_cvv_failures_5m", "gt", 0, m.group(0)),
     ))),
)

_BOOL_OP_AND_RE = re.compile(r"\bAND\b", re.I)
_BOOL_OP_OR_RE = re.compile(r"\bOR\b", re.I)
_BOOL_OP_NOT_RE = re.compile(r"\bNOT\b", re.I)
_STOPWORD_RE = re.compile(
    r"\b(?:all|from|ips?|transactions?|orders?|purchases?|attempts?|checkouts?|events?|devices?|users?|"
    r"that|have|has|is|are|was|were|using|via|on|the|a|an|any|detected|at|to|for|of|in|"
    r"when|if|where|with|and|or|require|send|route|trigger|enforce|apply|set|then|"
    r"quarantine|watch|archive|critical|high|medium|low)\b",
    re.I,
)


def _require_finite_float(num: float, raw_context: str) -> float:
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric literal not allowed: {raw_context!r}")
    return num


def _parse_duration_ms(num_str: str, unit: Optional[str]) -> int:
    val = _require_finite_float(float(num_str), num_str)
    if unit and unit.lower() in {"s", "sec", "second", "seconds"}:
        val = _require_finite_float(val * 1000.0, f"{num_str}{unit}")
    return int(round(val))


def _coerce_numeric_scalar(text: str, value_type: str, raw_val: str) -> int | float:
    cleaned = text.lstrip("$").strip()
    low_c = cleaned.lower()
    is_pct = cleaned.endswith("%")
    if is_pct:
        num = float(cleaned[:-1].strip()) / 100.0
    elif low_c.endswith("milliseconds"):
        num = float(cleaned[:-12].strip())
    elif low_c.endswith("millisecond"):
        num = float(cleaned[:-11].strip())
    elif low_c.endswith("millis"):
        num = float(cleaned[:-6].strip())
    elif low_c.endswith("ms"):
        num = float(cleaned[:-2].strip())
    elif low_c.endswith("seconds"):
        num = float(cleaned[:-7].strip()) * 1000.0
    elif low_c.endswith("second"):
        num = float(cleaned[:-6].strip()) * 1000.0
    elif low_c.endswith("sec"):
        num = float(cleaned[:-3].strip()) * 1000.0
    elif low_c.endswith("s") and not low_c.endswith("us"):
        num = float(cleaned[:-1].strip()) * 1000.0
    elif low_c.endswith("dollars"):
        num = float(cleaned[:-7].strip())
    elif low_c.endswith("dollar"):
        num = float(cleaned[:-6].strip())
    elif low_c.endswith("usd"):
        num = float(cleaned[:-3].strip())
    else:
        num = float(cleaned)
    _require_finite_float(num, raw_val)
    if value_type in {"int", "str_list"} and not is_pct:
        return int(round(num))
    return float(num)


def _coerce_bool_scalar(text: str, raw_val: str) -> bool:
    low = text.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    raise ValueError(f"Expected boolean literal, got {raw_val!r}")


def _coerce_literal(raw_val: str, value_type: str, op: str) -> Any:
    text = raw_val.strip()
    if op in {"in", "not_in"}:
        inner = text
        if inner.startswith("[") and inner.endswith("]"):
            inner = inner[1:-1]
        parts = [p.strip().strip("\"'") for p in inner.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Empty list literal in operator {op}: {raw_val!r}")
        if value_type in {"int", "float", "str_list"}:
            return tuple(_coerce_numeric_scalar(p, value_type, raw_val) for p in parts)
        if value_type == "bool":
            return tuple(_coerce_bool_scalar(p, raw_val) for p in parts)
        if value_type == "str_upper":
            return tuple(p.upper() for p in parts)
        return tuple(parts)

    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1]

    if value_type == "str_list" and op in {"contains", "icontains", "startswith"}:
        if not text:
            raise ValueError(f"Empty string literal for str_list {op}: {raw_val!r}")
        return text

    if value_type == "bool":
        return _coerce_bool_scalar(text, raw_val)

    if value_type in {"int", "float", "str_list"}:
        return _coerce_numeric_scalar(text, value_type, raw_val)

    if value_type == "str_upper":
        return text.upper()
    return text


def _normalize_op(raw_op: str) -> str:
    low = re.sub(r"\s+", " ", raw_op.strip().lower())
    mapping = {
        "==": "eq",
        "=": "eq",
        "is": "eq",
        "equals": "eq",
        "!=": "ne",
        "is not": "ne",
        ">": "gt",
        ">=": "ge",
        "<": "lt",
        "<=": "le",
        "in": "in",
        "not in": "not_in",
        "contains": "contains",
        "icontains": "icontains",
        "starts with": "startswith",
    }
    if low not in mapping:
        raise ValueError(f"Unsupported operator {raw_op!r}")
    return mapping[low]


@dataclass(frozen=True)
class _Tok:
    kind: str  # "LPAREN" | "RPAREN" | "AND" | "OR" | "NOT" | "NODE"
    value: Any = None


def _tokenize_condition(cond_text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos = 0
    n = len(cond_text)

    while pos < n:
        if cond_text[pos].isspace() or cond_text[pos] == ",":
            pos += 1
            continue
        if cond_text[pos] == "(":
            tokens.append(_Tok("LPAREN"))
            pos += 1
            continue
        if cond_text[pos] == ")":
            tokens.append(_Tok("RPAREN"))
            pos += 1
            continue

        # 1. Explicit <field> <op> <value>
        m_exp = _EXPLICIT_EXPR_RE.match(cond_text, pos)
        if m_exp is not None:
            field_raw = m_exp.group("field")
            spec = _FIELD_REGISTRY.get(field_raw.lower())
            if spec is None:
                raise ValueError(f"Unknown policy field: {field_raw!r}")
            op = _normalize_op(m_exp.group("op"))
            val = _coerce_literal(m_exp.group("val"), spec.value_type, op)
            tokens.append(
                _Tok(
                    "NODE",
                    ConditionLeaf(spec.canonical_name, op, val, m_exp.group(0)),
                )
            )
            pos = m_exp.end()
            continue

        # 2. Boolean keywords (AND / OR / NOT)
        m_not = _BOOL_OP_NOT_RE.match(cond_text, pos)
        if m_not is not None:
            tokens.append(_Tok("NOT"))
            pos = m_not.end()
            continue
        m_and = _BOOL_OP_AND_RE.match(cond_text, pos)
        if m_and is not None:
            tokens.append(_Tok("AND"))
            pos = m_and.end()
            continue
        m_or = _BOOL_OP_OR_RE.match(cond_text, pos)
        if m_or is not None:
            tokens.append(_Tok("OR"))
            pos = m_or.end()
            continue

        # 3. NL comparative & entity/enum phrases
        matched_nl = False
        for pattern, builder in _NL_PHRASE_RULES:
            m_nl = pattern.match(cond_text, pos)
            if m_nl is not None:
                tokens.append(_Tok("NODE", builder(m_nl)))
                pos = m_nl.end()
                matched_nl = True
                break
        if matched_nl:
            continue

        # 4. Standalone boolean field name or strict grammatical stopword allowlist
        m_ident = re.match(r"[A-Za-z][A-Za-z0-9_#]*", cond_text[pos:])
        if m_ident is not None:
            word = m_ident.group(0)
            spec = _FIELD_REGISTRY.get(word.lower())
            if spec is not None and spec.value_type == "bool":
                tokens.append(
                    _Tok("NODE", ConditionLeaf(spec.canonical_name, "eq", True, word))
                )
                pos += m_ident.end()
                continue
            if _STOPWORD_RE.fullmatch(word):
                pos += m_ident.end()
                continue
            raise ValueError(f"Unsupported policy term or unknown field: {word!r}")

        # 5. Allow only trailing/standalone sentence '.', reject all other unexpected chars
        ch = cond_text[pos]
        if ch == "." and (pos + 1 == n or cond_text[pos + 1].isspace()):
            pos += 1
            continue
        raise ValueError(f"Invalid or unsupported policy syntax near {cond_text[pos:pos+24]!r}")

    if len(tokens) > MAX_TOKENS:
        raise ValueError(f"Policy exceeds max token limit ({MAX_TOKENS})")
    return tokens


def _group_same_field_ors(tokens: list[_Tok]) -> list[_Tok]:
    """Bind adjacent same-field `OR` predicates tightly only across implicit `AND` boundaries."""
    if not tokens:
        return tokens
    out: list[_Tok] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if (
            tok.kind == "NODE"
            and isinstance(tok.value, ConditionLeaf)
            and i + 2 < len(tokens)
            and tokens[i + 1].kind == "OR"
            and tokens[i + 2].kind == "NODE"
            and isinstance(tokens[i + 2].value, ConditionLeaf)
            and tokens[i].value.field == tokens[i + 2].value.field
        ):
            field_name = tokens[i].value.field
            group: list[RuleNode] = [tokens[i].value, tokens[i + 2].value]
            j = i + 3
            while (
                j + 1 < len(tokens)
                and tokens[j].kind == "OR"
                and tokens[j + 1].kind == "NODE"
                and isinstance(tokens[j + 1].value, ConditionLeaf)
                and tokens[j + 1].value.field == field_name
            ):
                group.append(tokens[j + 1].value)
                j += 2

            left_tok = out[-1] if out else None
            right_tok = tokens[j] if j < len(tokens) else None
            has_explicit_tight_op = (
                (left_tok is not None and left_tok.kind in {"AND", "NOT"})
                or (right_tok is not None and right_tok.kind == "AND")
            )
            has_implicit_and = (
                (left_tok is not None and left_tok.kind in {"NODE", "RPAREN"})
                or (right_tok is not None and right_tok.kind in {"NODE", "LPAREN", "NOT"})
            )
            if not has_explicit_tight_op and has_implicit_and:
                out.append(_Tok("NODE", OrNode(tuple(group))))
                i = j
                continue
        out.append(tok)
        i += 1
    return out


def _insert_implicit_ands(tokens: list[_Tok]) -> list[_Tok]:
    if not tokens:
        return tokens
    out: list[_Tok] = [tokens[0]]
    left_kinds = {"NODE", "RPAREN"}
    right_kinds = {"NODE", "LPAREN", "NOT"}
    for tok in tokens[1:]:
        if out[-1].kind in left_kinds and tok.kind in right_kinds:
            out.append(_Tok("AND"))
        out.append(tok)
    return out


class _Parser:
    def __init__(self, tokens: list[_Tok]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Optional[_Tok]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, kind: Optional[str] = None) -> _Tok:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of policy expression")
        if kind is not None and tok.kind != kind:
            raise ValueError(f"Expected {kind}, got {tok.kind}")
        self.pos += 1
        return tok

    def parse(self) -> RuleNode:
        if not self.tokens:
            raise ValueError("Policy rule does not contain any valid condition predicates")
        node = self._parse_or(depth=0)
        if self.peek() is not None:
            raise ValueError(f"Unexpected trailing token in policy: {self.peek()}")
        return node

    def _parse_or(self, depth: int) -> RuleNode:
        if depth > MAX_AST_DEPTH:
            raise ValueError("Policy AST depth limit exceeded")
        items = [self._parse_and(depth + 1)]
        while (tok := self.peek()) is not None and tok.kind == "OR":
            self.consume("OR")
            items.append(self._parse_and(depth + 1))
        return items[0] if len(items) == 1 else OrNode(tuple(items))

    def _parse_and(self, depth: int) -> RuleNode:
        if depth > MAX_AST_DEPTH:
            raise ValueError("Policy AST depth limit exceeded")
        items = [self._parse_not(depth + 1)]
        while (tok := self.peek()) is not None and tok.kind == "AND":
            self.consume("AND")
            items.append(self._parse_not(depth + 1))
        return items[0] if len(items) == 1 else AndNode(tuple(items))

    def _parse_not(self, depth: int) -> RuleNode:
        if depth > MAX_AST_DEPTH:
            raise ValueError("Policy AST depth limit exceeded")
        tok = self.peek()
        if tok is not None and tok.kind == "NOT":
            self.consume("NOT")
            return NotNode(self._parse_not(depth + 1))
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> RuleNode:
        if depth > MAX_AST_DEPTH:
            raise ValueError("Policy AST depth limit exceeded")
        tok = self.peek()
        if tok is None:
            raise ValueError("Incomplete policy expression")
        if tok.kind == "LPAREN":
            self.consume("LPAREN")
            expr = self._parse_or(depth + 1)
            self.consume("RPAREN")
            return expr
        if tok.kind == "NODE":
            self.consume("NODE")
            return tok.value
        raise ValueError(f"Unexpected token {tok.kind} in policy expression")


@dataclass(frozen=True)
class _CompiledRuleSpec:
    action: InlineAction
    severity: RiskSeverityTier
    storage_routing: StorageRouting
    ast: RuleNode


def compile_nl_rule(
    rule_text: str,
    *,
    action_override: InlineAction | str | None = None,
    severity_override: RiskSeverityTier | str | None = None,
    storage_override: StorageRouting | str | None = None,
) -> _CompiledRuleSpec:
    """Compile a natural-language or structured zero-day rule into a deterministic AST."""
    if not isinstance(rule_text, str):
        raise ValueError("rule_text must be a string")
    if "\x00" in rule_text:
        raise ValueError("rule_text must not contain null bytes")
    stripped = rule_text.strip()
    if len(stripped) < MIN_RULE_TEXT_LEN:
        raise ValueError(f"rule_text must be at least {MIN_RULE_TEXT_LEN} characters")
    if len(stripped) > MAX_RULE_TEXT_LEN:
        raise ValueError(f"rule_text exceeds max length ({MAX_RULE_TEXT_LEN} chars)")

    # Stage 1: Extract directives
    inferred_action = InlineAction.BLOCK_AND_LOCK
    for pat, act in _ACTION_PATTERNS:
        if pat.search(stripped):
            inferred_action = act
            break

    if action_override is not None:
        resolved_action = (
            action_override
            if isinstance(action_override, InlineAction)
            else InlineAction(str(action_override).strip().upper())
        )
    else:
        resolved_action = inferred_action

    inferred_severity: Optional[RiskSeverityTier] = None
    for pat, sev in _SEVERITY_PATTERNS:
        if pat.search(stripped):
            inferred_severity = sev
            break
    if severity_override is not None:
        resolved_severity = (
            severity_override
            if isinstance(severity_override, RiskSeverityTier)
            else RiskSeverityTier(str(severity_override).strip().upper())
        )
    elif inferred_severity is not None:
        resolved_severity = inferred_severity
    elif resolved_action == InlineAction.BLOCK_AND_LOCK:
        resolved_severity = (
            RiskSeverityTier.CRITICAL
            if re.search(r"\b(?:quarantine|critical|lock)\b", stripped, re.I)
            else RiskSeverityTier.HIGH
        )
    elif resolved_action == InlineAction.MANUAL_REVIEW:
        resolved_severity = RiskSeverityTier.HIGH
    elif resolved_action == InlineAction.STEP_UP_3DS_BIO:
        resolved_severity = RiskSeverityTier.MEDIUM
    else:
        resolved_severity = RiskSeverityTier.LOW

    inferred_storage: Optional[StorageRouting] = None
    for pat, stg in _STORAGE_PATTERNS:
        if pat.search(stripped):
            inferred_storage = stg
            break
    if storage_override is not None:
        resolved_storage = (
            storage_override
            if isinstance(storage_override, StorageRouting)
            else StorageRouting(str(storage_override).strip().upper())
        )
    elif inferred_storage is not None:
        resolved_storage = inferred_storage
    elif resolved_action == InlineAction.BLOCK_AND_LOCK:
        resolved_storage = StorageRouting.HOT_GRAPH_QUARANTINE
    elif resolved_action in {InlineAction.MANUAL_REVIEW, InlineAction.STEP_UP_3DS_BIO}:
        resolved_storage = StorageRouting.HOT_GRAPH_WATCH
    else:
        resolved_storage = StorageRouting.COLD_DISPUTE_ARCHIVE

    # Strip leading/trailing action/storage/severity directive wrappers before condition lexing
    cond_text = _strip_directive_clauses(stripped)

    # Stage 2 & 3: Lex -> Same-field OR grouping -> Implicit AND -> Recursive-descent AST
    raw_tokens = _tokenize_condition(cond_text)
    grouped_tokens = _group_same_field_ors(raw_tokens)
    final_tokens = _insert_implicit_ands(grouped_tokens)
    ast = _Parser(final_tokens).parse()

    return _CompiledRuleSpec(
        action=resolved_action,
        severity=resolved_severity,
        storage_routing=resolved_storage,
        ast=ast,
    )


# ---------------------------------------------------------------------------
# 4. Policy Snapshot, Match Result & Engine
# ---------------------------------------------------------------------------


class PolicyMatchResult(BaseModel):
    """Result returned when one or more active Zero-Day NL policies match."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    matched: bool = True
    policy_version: int = Field(ge=0)
    winning_policy: ZeroDayPolicy
    matched_policies: list[ZeroDayPolicy] = Field(default_factory=list)
    matched_policy_ids: list[str] = Field(default_factory=list)
    action: InlineAction
    severity: RiskSeverityTier
    storage_routing: StorageRouting
    taxonomy_hint: Optional[TaxonomyCode] = None
    explanation: str = ""


@dataclass(frozen=True)
class _CompiledPolicy:
    policy: ZeroDayPolicy
    spec: _CompiledRuleSpec


@dataclass(frozen=True)
class _PolicySnapshot:
    version: int
    updated_at_epoch_ms: int
    policies: tuple[_CompiledPolicy, ...]
    by_id: dict[str, _CompiledPolicy]
    prompt_rubric: str
    reset_epoch: int = 0


def _render_rubric(policies: Sequence[_CompiledPolicy], version: int) -> str:
    if not policies:
        return "ACTIVE_ZERO_DAY_POLICIES (version=0): NONE"
    lines = [f"ACTIVE_ZERO_DAY_POLICIES (version={version}):"]
    for item in policies:
        p = item.policy
        lines.append(
            f"- [{p.policy_id}] action={p.action.value} severity={p.severity.value} "
            f"storage={item.spec.storage_routing.value} :: {p.rule_text}"
        )
    return "\n".join(lines)


class _SyncPathLock:
    """Reentrant intra-process (RLock) + cross-process (flock LOCK_EX) per resolved sync path."""

    def __init__(self, resolved_sync_path: str) -> None:
        self.resolved_sync_path = resolved_sync_path
        self.lock_path = Path(f"{resolved_sync_path}.lock")
        self._rlock = threading.RLock()
        self._depth = 0
        self._fd: Optional[int] = None

    @contextmanager
    def acquire(self, *, create_parent: bool) -> Iterator[None]:
        self._rlock.acquire()
        entered = False
        try:
            if self._depth == 0:
                if create_parent:
                    self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
                fd = os.open(self.lock_path, flags, 0o666)
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(fd)
                    raise
                self._fd = fd
            self._depth += 1
            entered = True
            yield
        finally:
            if entered:
                self._depth -= 1
                if self._depth == 0:
                    fd_to_close = self._fd
                    self._fd = None
                    if fd_to_close is not None:
                        try:
                            if fcntl is not None:
                                fcntl.flock(fd_to_close, fcntl.LOCK_UN)
                        finally:
                            os.close(fd_to_close)
            self._rlock.release()


_SYNC_PATH_LOCKS_GUARD = threading.Lock()
_SYNC_PATH_LOCKS: weakref.WeakValueDictionary[str, _SyncPathLock] = (
    weakref.WeakValueDictionary()
)


@contextmanager
def _acquire_sync_path_lock(
    sync_path: Optional[Path],
    *,
    create_parent: bool,
) -> Iterator[None]:
    if sync_path is None:
        yield
        return
    resolved = os.path.realpath(os.fspath(sync_path))
    with _SYNC_PATH_LOCKS_GUARD:
        lock_obj = _SYNC_PATH_LOCKS.get(resolved)
        if lock_obj is None:
            lock_obj = _SyncPathLock(resolved)
            _SYNC_PATH_LOCKS[resolved] = lock_obj
    with lock_obj.acquire(create_parent=create_parent):
        yield


class ZeroDayPolicyEngine:
    """Thread-safe, lock-free-read Zero-Day NL Policy Engine (< 5.0 s propagation)."""

    def __init__(
        self,
        *,
        policy_sync_path: Optional[Path | str] = None,
        on_policy_change: Optional[Callable[[dict[str, Any]], None]] = None,
        poll_interval_s: float = 0.25,
    ) -> None:
        self._lock = threading.RLock()
        self._snapshot = _PolicySnapshot(
            version=0,
            updated_at_epoch_ms=0,
            policies=(),
            by_id={},
            prompt_rubric=_render_rubric((), 0),
            reset_epoch=0,
        )
        self._last_propagation_ttl_ms: Optional[float] = None
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        if on_policy_change is not None:
            self._listeners.append(on_policy_change)

        self._sync_path: Optional[Path] = (
            Path(policy_sync_path) if policy_sync_path is not None else None
        )
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._last_sync_check_mono = 0.0
        self._last_sync_mtime_ns: Optional[int] = None
        self._last_sync_size: Optional[int] = None
        self._last_sync_ino: Optional[int] = None

        if self._sync_path is not None and self._sync_path.exists():
            self.maybe_refresh(force=True)

    @property
    def version(self) -> int:
        return self._snapshot.version

    @property
    def last_propagation_ttl_ms(self) -> Optional[float]:
        return self._last_propagation_ttl_ms

    def has_active_policies(self) -> bool:
        return bool(self._snapshot.policies)

    def register_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register an in-process observer notified on policy mutations."""
        with self._lock:
            self._listeners.append(callback)

    def add_policy(
        self,
        rule_text: str,
        action: InlineAction | str | None = None,
        author: str = "analyst",
        *,
        severity: RiskSeverityTier | str | None = None,
        storage_routing: StorageRouting | str | None = None,
        policy_id: Optional[str] = None,
    ) -> ZeroDayPolicy:
        """Compile and atomically activate a new NL policy rule (< 50 ms in-process)."""
        t0 = time.perf_counter()
        compiled = compile_nl_rule(
            rule_text,
            action_override=action,
            severity_override=severity,
            storage_override=storage_routing,
        )

        pid = policy_id or f"pol_{uuid.uuid4().hex[:10]}"
        clean_author = (author or "analyst").strip() or "analyst"

        sync_path = self._sync_path
        with _acquire_sync_path_lock(sync_path, create_parent=True):
            with self._lock:
                if sync_path is not None:
                    self._maybe_refresh_locked(force=True, sync_path=sync_path)
                new_version = self._snapshot.version + 1
                now_ms = max(int(time.time() * 1000), self._snapshot.updated_at_epoch_ms)
                ttl_ms = max(0.001, round((time.perf_counter() - t0) * 1000.0, 4))
                policy = ZeroDayPolicy(
                    policy_id=pid,
                    rule_text=rule_text.strip(),
                    action=compiled.action,
                    severity=compiled.severity,
                    author=clean_author,
                    created_at_epoch_ms=now_ms,
                    updated_at_epoch_ms=now_ms,
                    propagation_ttl_ms=ttl_ms,
                    active=True,
                    version=new_version,
                )
                entry = _CompiledPolicy(policy=policy, spec=compiled)
                new_list = tuple(
                    [p for p in self._snapshot.policies if p.policy.policy_id != pid] + [entry]
                )
                new_by_id = {p.policy.policy_id: p for p in new_list}
                new_snapshot = _PolicySnapshot(
                    version=new_version,
                    updated_at_epoch_ms=now_ms,
                    policies=new_list,
                    by_id=new_by_id,
                    prompt_rubric=_render_rubric(new_list, new_version),
                    reset_epoch=self._snapshot.reset_epoch,
                )
                self._persist_snapshot_unlocked(new_snapshot, sync_path=sync_path)
                self._snapshot = new_snapshot
                self._last_propagation_ttl_ms = max(
                    0.001, round((time.perf_counter() - t0) * 1000.0, 4)
                )
                snapshot_dict = self._snapshot_to_dict(new_snapshot)
                listeners = list(self._listeners)

        for cb in listeners:
            try:
                cb(snapshot_dict)
            except Exception:
                pass
        return policy.model_copy(deep=True)

    def remove_policy(self, policy_id: str) -> bool:
        """Remove an existing policy by ID. Returns False without bumping version if missing."""
        t0 = time.perf_counter()
        sync_path = self._sync_path
        with _acquire_sync_path_lock(sync_path, create_parent=True):
            with self._lock:
                if sync_path is not None:
                    self._maybe_refresh_locked(force=True, sync_path=sync_path)
                if policy_id not in self._snapshot.by_id:
                    return False
                now_ms = max(int(time.time() * 1000), self._snapshot.updated_at_epoch_ms)
                new_version = self._snapshot.version + 1
                new_list = tuple(
                    p for p in self._snapshot.policies if p.policy.policy_id != policy_id
                )
                new_by_id = {p.policy.policy_id: p for p in new_list}
                new_snapshot = _PolicySnapshot(
                    version=new_version,
                    updated_at_epoch_ms=now_ms,
                    policies=new_list,
                    by_id=new_by_id,
                    prompt_rubric=_render_rubric(new_list, new_version),
                    reset_epoch=self._snapshot.reset_epoch,
                )
                self._persist_snapshot_unlocked(new_snapshot, sync_path=sync_path)
                self._snapshot = new_snapshot
                self._last_propagation_ttl_ms = max(
                    0.001, round((time.perf_counter() - t0) * 1000.0, 4)
                )
                snapshot_dict = self._snapshot_to_dict(new_snapshot)
                listeners = list(self._listeners)

        for cb in listeners:
            try:
                cb(snapshot_dict)
            except Exception:
                pass
        return True

    def clear_policies(self, *, reset_version: bool = False) -> int:
        """Remove all active policies and return count removed."""
        t0 = time.perf_counter()
        sync_path = self._sync_path
        with _acquire_sync_path_lock(sync_path, create_parent=True):
            with self._lock:
                if sync_path is not None:
                    self._maybe_refresh_locked(force=True, sync_path=sync_path)
                count = len(self._snapshot.policies)
                new_version = (
                    0
                    if reset_version
                    else (self._snapshot.version + 1 if count > 0 else self._snapshot.version)
                )
                new_reset_epoch = (
                    self._snapshot.reset_epoch + 1
                    if reset_version
                    else self._snapshot.reset_epoch
                )
                now_ms = max(int(time.time() * 1000), self._snapshot.updated_at_epoch_ms)
                new_snapshot = _PolicySnapshot(
                    version=new_version,
                    updated_at_epoch_ms=now_ms,
                    policies=(),
                    by_id={},
                    prompt_rubric=_render_rubric((), new_version),
                    reset_epoch=new_reset_epoch,
                )
                self._persist_snapshot_unlocked(new_snapshot, sync_path=sync_path)
                self._snapshot = new_snapshot
                self._last_propagation_ttl_ms = max(
                    0.001, round((time.perf_counter() - t0) * 1000.0, 4)
                )
                snapshot_dict = self._snapshot_to_dict(new_snapshot)
                listeners = list(self._listeners)

        if count > 0:
            for cb in listeners:
                try:
                    cb(snapshot_dict)
                except Exception:
                    pass
        return count

    def list_policies(self) -> list[ZeroDayPolicy]:
        """Return copies of all active ZeroDayPolicy entries."""
        self.maybe_refresh()
        snap = self._snapshot
        return [item.policy.model_copy(deep=True) for item in snap.policies]

    def render_prompt_rubric(self) -> str:
        """Render active policies as a compact rubric string for DiffusionGemma context."""
        self.maybe_refresh()
        return self._snapshot.prompt_rubric

    def evaluate(
        self,
        payload: CanonicalFraudPayload | Mapping[str, Any],
    ) -> Optional[PolicyMatchResult]:
        """Evaluate active policies against payload; returns winning PolicyMatchResult or None."""
        if self._sync_path is not None:
            self.maybe_refresh()

        snap = self._snapshot
        if not snap.policies:
            return None

        typed_payload = (
            payload
            if isinstance(payload, CanonicalFraudPayload)
            else CanonicalFraudPayload.model_validate(payload)
        )

        matched: list[_CompiledPolicy] = [
            item for item in snap.policies if item.spec.ast.matches(typed_payload)
        ]
        if not matched:
            return None

        matched.sort(
            key=lambda item: (
                ACTION_PRIORITY[item.policy.action],
                SEVERITY_PRIORITY[item.policy.severity],
                STORAGE_PRIORITY[item.spec.storage_routing],
                item.policy.version,
                item.policy.policy_id,
            ),
            reverse=True,
        )
        winner = matched[0]
        return PolicyMatchResult(
            matched=True,
            policy_version=snap.version,
            winning_policy=winner.policy.model_copy(deep=True),
            matched_policies=[m.policy.model_copy(deep=True) for m in matched],
            matched_policy_ids=[m.policy.policy_id for m in matched],
            action=winner.policy.action,
            severity=winner.policy.severity,
            storage_routing=winner.spec.storage_routing,
            explanation=(
                f"Matched {len(matched)} zero-day policy rule(s); "
                f"winner={winner.policy.policy_id} ({winner.policy.action.value})"
            ),
        )

    @staticmethod
    def _snapshot_to_dict(snapshot: _PolicySnapshot) -> dict[str, Any]:
        return {
            "version": snapshot.version,
            "reset_epoch": snapshot.reset_epoch,
            "updated_at_epoch_ms": snapshot.updated_at_epoch_ms,
            "policies": [
                {
                    "policy": item.policy.model_dump(mode="json"),
                    "storage_routing": item.spec.storage_routing.value,
                }
                for item in snapshot.policies
            ],
        }

    def export_snapshot_dict(self) -> dict[str, Any]:
        """Serialize current policy snapshot for cross-worker replication."""
        return self._snapshot_to_dict(self._snapshot)

    def apply_remote_snapshot(self, snapshot_data: Mapping[str, Any]) -> bool:
        """Idempotently apply a newer remote snapshot (from Pub/Sub or file sync)."""
        remote_version = int(snapshot_data.get("version", 0))
        remote_reset_epoch = int(snapshot_data.get("reset_epoch", 0))
        with self._lock:
            if (remote_reset_epoch, remote_version) <= (
                self._snapshot.reset_epoch,
                self._snapshot.version,
            ):
                return False
            compiled_items: list[_CompiledPolicy] = []
            for raw_entry in snapshot_data.get("policies", []):
                pol = ZeroDayPolicy.model_validate(raw_entry["policy"])
                stg = StorageRouting(raw_entry["storage_routing"])
                spec = compile_nl_rule(
                    pol.rule_text,
                    action_override=pol.action,
                    severity_override=pol.severity,
                    storage_override=stg,
                )
                compiled_items.append(_CompiledPolicy(policy=pol, spec=spec))
            tup = tuple(compiled_items)
            self._snapshot = _PolicySnapshot(
                version=remote_version,
                updated_at_epoch_ms=int(snapshot_data.get("updated_at_epoch_ms", int(time.time() * 1000))),
                policies=tup,
                by_id={p.policy.policy_id: p for p in tup},
                prompt_rubric=_render_rubric(tup, remote_version),
                reset_epoch=remote_reset_epoch,
            )
            return True

    def _maybe_refresh_locked(self, *, force: bool, sync_path: Path) -> bool:
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_sync_check_mono) < self._poll_interval_s:
            return False
        self._last_sync_check_mono = now_mono
        try:
            stat = sync_path.stat()
        except OSError:
            return False
        sig = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if (
            not force
            and (self._last_sync_mtime_ns, self._last_sync_size, self._last_sync_ino) == sig
        ):
            return False
        try:
            data = json.loads(sync_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        try:
            applied = self.apply_remote_snapshot(data)
        except (ValueError, KeyError, TypeError):
            return False
        self._last_sync_mtime_ns, self._last_sync_size, self._last_sync_ino = sig
        return applied

    def maybe_refresh(self, *, force: bool = False) -> bool:
        """Check `policy_sync_path` for newer policy snapshots without background threads."""
        sync_path = self._sync_path
        if sync_path is None:
            return False
        if not force and (time.monotonic() - self._last_sync_check_mono) < self._poll_interval_s:
            return False
        try:
            resolved = os.path.realpath(os.fspath(sync_path))
            if not sync_path.exists() and not Path(f"{resolved}.lock").exists():
                return False
        except OSError:
            return False
        try:
            with _acquire_sync_path_lock(sync_path, create_parent=False):
                with self._lock:
                    return self._maybe_refresh_locked(force=force, sync_path=sync_path)
        except OSError:
            return False

    def _persist_snapshot_unlocked(
        self,
        snapshot: _PolicySnapshot,
        *,
        sync_path: Optional[Path] = None,
    ) -> None:
        target_path = sync_path if sync_path is not None else self._sync_path
        if target_path is None:
            return
        resolved_target = Path(os.path.realpath(os.fspath(target_path)))
        resolved_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = resolved_target.with_suffix(
            f".tmp.{os.getpid()}.{threading.get_ident()}"
        )
        payload = json.dumps(self._snapshot_to_dict(snapshot), separators=(",", ":"))
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, resolved_target)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        try:
            st = resolved_target.stat()
            self._last_sync_mtime_ns = st.st_mtime_ns
            self._last_sync_size = st.st_size
            self._last_sync_ino = st.st_ino
        except OSError:
            pass

    def _persist_sync_unlocked(self) -> None:
        self._persist_snapshot_unlocked(self._snapshot)
