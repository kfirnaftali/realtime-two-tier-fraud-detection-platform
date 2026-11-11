"""Self-contained synthetic IEEE-CIS-aligned dataset & 20-feature extractor.

Deliberately excludes device fingerprint contradiction, behavioral biometrics,
and session kill-chain narrative text from the 20 tabular LightGBM features so
that routine returning traffic resolves on CPU (<0.05 or >0.95) while cold-start
first-timers, proxy ATO, and VIP flash-sale bursts land in ambiguous zones
requiring DiffusionGemma smart-path reasoning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from fraud_platform.schemas import (
    BehavioralBiometrics,
    CanonicalFraudPayload,
    ColdStartTelemetry,
    DeviceFingerprint,
    FingerprintConsistency,
    IpType,
    LGBMTriage,
    NetworkPipe,
    TransactionContext,
    UserContext,
    WindowPermutations,
)

FEATURE_NAMES: tuple[str, ...] = (
    "amount_usd",
    "log_amount_usd",
    "is_micro_auth",
    "is_digital_gift_card",
    "category_code",
    "card_bin_network",
    "cvv_match",
    "account_age_days",
    "is_vip",
    "is_first_time_device",
    "device_seen_count",
    "txns_count_5m",
    "distinct_users_5m",
    "distinct_bins_5m",
    "prior_cvv_failures_5m",
    "cvv_failure_rate_5m",
    "geo_hops_count_5m",
    "amount_to_tenure_ratio",
    "vpn_or_datacenter_asn",
    "is_mobile_ip",
)

NUM_FEATURES: int = len(FEATURE_NAMES)

CATEGORY_CODES: dict[str, float] = {
    "RETAIL": 0.0,
    "ELECTRONICS": 1.0,
    "DIGITAL_GIFT_CARD": 2.0,
    "MICRO_AUTH": 3.0,
}

_PRODUCT_CD_MAP: dict[str, str] = {
    "RETAIL": "W",
    "ELECTRONICS": "H",
    "DIGITAL_GIFT_CARD": "C",
    "MICRO_AUTH": "S",
}


@dataclass(frozen=True)
class CohortSpec:
    """Specification of a disjoint tabular cohort and its historical fraud posterior."""

    name: str
    share: float
    p_fraud: float
    description: str


COHORT_SPECS: tuple[CohortSpec, ...] = (
    CohortSpec(
        name="A_ROUTINE_RETURNING_CLEAN",
        share=0.59,
        p_fraud=0.012,
        description="Returning clean shoppers with low velocity and zero CVV failures.",
    ),
    CohortSpec(
        name="H_RETURNING_HIGH_VALUE_GIFT_CARD",
        share=0.03,
        p_fraud=0.14,
        description="Returning single-txn high-value digital gift cards (APP scam ambiguity).",
    ),
    CohortSpec(
        name="B_OBVIOUS_RETURNING_BOT",
        share=0.06,
        p_fraud=0.985,
        description="High-velocity credential/card-dump botnet flood from returning devices.",
    ),
    CohortSpec(
        name="C_MULTI_USER_PROXY_ATO",
        share=0.08,
        p_fraud=0.52,
        description="Scenario 1: Multi-user/geo-hop ATO vs shared residential checkout.",
    ),
    CohortSpec(
        name="D_FIRST_TIMER_DATACENTER_VPN",
        share=0.06,
        p_fraud=0.35,
        description="Scenario 2: First-timer stealth bot vs privacy-VPN guest.",
    ),
    CohortSpec(
        name="E_CLEAN_FIRST_TIMER_MOBILE_RESIDENTIAL",
        share=0.08,
        p_fraud=0.18,
        description="Scenario 5: Legitimate first-time mobile/residential guest checkout.",
    ),
    CohortSpec(
        name="F_SINGLE_CARD_RAPID_BURST",
        share=0.06,
        p_fraud=0.78,
        description="Scenario 4: Rapid single-card VIP flash-sale burst vs card-dump burst.",
    ),
    CohortSpec(
        name="G_BIN_ENUMERATION_RING",
        share=0.04,
        p_fraud=0.88,
        description="Scenario 3: Micro-auth BIN enumeration with high CVV failure rate.",
    ),
)


def _fill_feature_buffer(
    buf: np.ndarray,
    *,
    amount_usd: float,
    category: str,
    card_bin: str,
    cvv_match: bool,
    account_age_days: int,
    is_vip: bool,
    is_first_time_device: bool,
    device_seen_count: int,
    txns_count_5m: int,
    distinct_users_5m: int,
    distinct_bins_5m: int,
    prior_cvv_failures_5m: int,
    cvv_failure_rate_5m: float,
    geo_hops_count_5m: int,
    vpn_or_datacenter_asn: bool,
    ip_type_value: str,
) -> np.ndarray:
    amt = max(0.0, float(amount_usd))
    cat_upper = str(category).upper()
    bin_network = (
        float(int(card_bin[0])) if card_bin and card_bin[0].isdigit() else 0.0
    )
    age = max(0, int(account_age_days))
    txns = max(1, int(txns_count_5m))
    seen = max(1, int(device_seen_count))

    buf[0, 0] = amt
    buf[0, 1] = math.log1p(amt)
    buf[0, 2] = 1.0 if (amt <= 2.5 or cat_upper == "MICRO_AUTH") else 0.0
    buf[0, 3] = 1.0 if cat_upper == "DIGITAL_GIFT_CARD" else 0.0
    buf[0, 4] = CATEGORY_CODES.get(cat_upper, 4.0)
    buf[0, 5] = bin_network
    buf[0, 6] = 1.0 if cvv_match else 0.0
    buf[0, 7] = float(age)
    buf[0, 8] = 1.0 if is_vip else 0.0
    buf[0, 9] = 1.0 if is_first_time_device else 0.0
    buf[0, 10] = float(seen)
    buf[0, 11] = float(txns)
    buf[0, 12] = float(max(1, int(distinct_users_5m)))
    buf[0, 13] = float(max(1, int(distinct_bins_5m)))
    buf[0, 14] = float(max(0, int(prior_cvv_failures_5m)))
    buf[0, 15] = min(1.0, max(0.0, float(cvv_failure_rate_5m)))
    buf[0, 16] = float(max(0, int(geo_hops_count_5m)))
    buf[0, 17] = amt / math.log1p(age + 1.0)
    buf[0, 18] = 1.0 if vpn_or_datacenter_asn else 0.0
    buf[0, 19] = 1.0 if ip_type_value == IpType.MOBILE_5G.value else 0.0
    return buf


def extract_features_from_components(
    *,
    transaction: TransactionContext,
    user_context: UserContext,
    permutations: WindowPermutations,
    cold_start_telemetry: ColdStartTelemetry,
    is_first_time_device: bool,
    device_seen_count: Optional[int] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract C-contiguous (1, 20) float32 feature vector from typed model components."""
    buf = (
        out
        if (out is not None and out.shape == (1, NUM_FEATURES) and out.dtype == np.float32)
        else np.empty((1, NUM_FEATURES), dtype=np.float32, order="C")
    )
    resolved_seen = (
        device_seen_count
        if device_seen_count is not None
        else (1 if is_first_time_device else max(2, permutations.txns_count_5m))
    )
    ip_val = (
        cold_start_telemetry.network_pipe.ip_type.value
        if isinstance(cold_start_telemetry.network_pipe.ip_type, IpType)
        else str(cold_start_telemetry.network_pipe.ip_type)
    )
    return _fill_feature_buffer(
        buf,
        amount_usd=transaction.amount_usd,
        category=transaction.category,
        card_bin=transaction.card_bin,
        cvv_match=transaction.cvv_match,
        account_age_days=user_context.account_age_days,
        is_vip=user_context.is_vip,
        is_first_time_device=is_first_time_device,
        device_seen_count=resolved_seen,
        txns_count_5m=permutations.txns_count_5m,
        distinct_users_5m=permutations.device_id_user_id_distinct_count,
        distinct_bins_5m=permutations.card_bin_device_id_distinct_count,
        prior_cvv_failures_5m=permutations.prior_cvv_failures_5m,
        cvv_failure_rate_5m=permutations.cvv_failure_rate_5m,
        geo_hops_count_5m=len(permutations.geo_asn_device_id_hops),
        vpn_or_datacenter_asn=cold_start_telemetry.network_pipe.vpn_or_datacenter_asn,
        ip_type_value=ip_val,
    )


def extract_feature_vector(
    payload: CanonicalFraudPayload | Mapping[str, Any],
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract C-contiguous (1, 20) float32 feature vector from CanonicalFraudPayload or dict."""
    buf = (
        out
        if (out is not None and out.shape == (1, NUM_FEATURES) and out.dtype == np.float32)
        else np.empty((1, NUM_FEATURES), dtype=np.float32, order="C")
    )
    if isinstance(payload, CanonicalFraudPayload):
        return extract_features_from_components(
            transaction=payload.transaction,
            user_context=payload.user_context,
            permutations=payload.dataflow_5m_window_permutations,
            cold_start_telemetry=payload.cold_start_telemetry,
            is_first_time_device=payload.is_first_time_device,
            device_seen_count=payload.device_seen_count,
            out=buf,
        )

    tx = payload["transaction"]
    uc = payload["user_context"]
    perm = payload["dataflow_5m_window_permutations"]
    net = payload["cold_start_telemetry"]["network_pipe"]

    is_first = bool(payload["is_first_time_device"])
    txns_5m = int(perm.get("txns_count_5m", 1))
    seen_raw = payload.get("device_seen_count")
    seen = int(seen_raw) if seen_raw is not None else (1 if is_first else max(2, txns_5m))

    distinct_users = int(
        perm.get(
            "device_id#user_id_distinct_count",
            perm.get("device_id_user_id_distinct_count", 1),
        )
    )
    distinct_bins = int(
        perm.get(
            "card_bin#device_id_distinct_count",
            perm.get("card_bin_device_id_distinct_count", 1),
        )
    )
    prior_cvv = int(perm.get("prior_cvv_failures_5m", 0))
    if "cvv_failure_rate_5m" in perm and perm["cvv_failure_rate_5m"] is not None:
        cvv_rate = float(perm["cvv_failure_rate_5m"])
    else:
        cvv_rate = prior_cvv / max(1, txns_5m)

    geo_hops = perm.get(
        "geo_asn#device_id_hops",
        perm.get("geo_asn_device_id_hops", []),
    )
    ip_type_raw = net["ip_type"]
    ip_type_str = ip_type_raw.value if isinstance(ip_type_raw, IpType) else str(ip_type_raw)

    return _fill_feature_buffer(
        buf,
        amount_usd=float(tx["amount_usd"]),
        category=str(tx.get("category", "RETAIL")),
        card_bin=str(tx["card_bin"]),
        cvv_match=bool(tx.get("cvv_match", True)),
        account_age_days=int(uc.get("account_age_days", 0)),
        is_vip=bool(uc.get("is_vip", False)),
        is_first_time_device=is_first,
        device_seen_count=seen,
        txns_count_5m=txns_5m,
        distinct_users_5m=distinct_users,
        distinct_bins_5m=distinct_bins,
        prior_cvv_failures_5m=prior_cvv,
        cvv_failure_rate_5m=cvv_rate,
        geo_hops_count_5m=len(geo_hops),
        vpn_or_datacenter_asn=bool(net.get("vpn_or_datacenter_asn", False)),
        ip_type_value=ip_type_str,
    )


def to_ieee_cis_row(
    payload: CanonicalFraudPayload | Mapping[str, Any],
    *,
    is_fraud: Optional[int] = None,
) -> dict[str, Any]:
    """Convert a CanonicalFraudPayload or dict into IEEE-CIS-aligned tabular columns."""
    vec = extract_feature_vector(payload)
    row = vec[0]
    if isinstance(payload, CanonicalFraudPayload):
        category = payload.transaction.category.upper()
        card_bin = payload.transaction.card_bin
        ip_type = payload.cold_start_telemetry.network_pipe.ip_type.value
    else:
        category = str(payload["transaction"].get("category", "RETAIL")).upper()
        card_bin = str(payload["transaction"]["card_bin"])
        ip_raw = payload["cold_start_telemetry"]["network_pipe"]["ip_type"]
        ip_type = ip_raw.value if isinstance(ip_raw, IpType) else str(ip_raw)

    card4_map = {"4": "visa", "5": "mastercard", "3": "american express", "6": "discover"}
    result: dict[str, Any] = {
        "TransactionAmt": float(row[0]),
        "ProductCD": _PRODUCT_CD_MAP.get(category, "R"),
        "card1": int(card_bin[:6]) if card_bin[:6].isdigit() else 400000,
        "card4": card4_map.get(card_bin[0], "visa") if card_bin else "visa",
        "C1": int(row[10]),
        "C2": int(row[12]),
        "C5": int(row[13]),
        "C13": int(row[11]),
        "D1": int(row[7]),
        "D15": 0 if int(row[9]) == 1 else int(row[7]),
        "DeviceType": "mobile" if ip_type == IpType.MOBILE_5G.value else "desktop",
        "id_12": "Found" if int(row[18]) == 1 else "NotFound",
    }
    if is_fraud is not None:
        result["isFraud"] = int(is_fraud)
    return result


def generate_synthetic_dataset(
    n_samples: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate N synthetic IEEE-CIS-aligned feature rows across 8 disjoint cohorts.

    Returns:
        X: C-contiguous np.ndarray of shape (n_samples, 20), dtype=np.float32
        y: np.ndarray of shape (n_samples,), dtype=np.int32
        cohorts: list[str] of length n_samples giving cohort identifier per row
    """
    if n_samples < len(COHORT_SPECS):
        raise ValueError(f"n_samples must be >= {len(COHORT_SPECS)}")

    rng = np.random.default_rng(seed)
    counts = [int(round(spec.share * n_samples)) for spec in COHORT_SPECS]
    counts[0] += n_samples - sum(counts)

    X = np.empty((n_samples, NUM_FEATURES), dtype=np.float32, order="C")
    y = np.empty((n_samples,), dtype=np.int32)
    cohorts: list[str] = [""] * n_samples

    bins_pool = np.array([4.0, 5.0, 3.0, 6.0], dtype=np.float32)
    row_buf = np.empty((1, NUM_FEATURES), dtype=np.float32, order="C")
    idx = 0

    for spec, count in zip(COHORT_SPECS, counts):
        for _ in range(count):
            b_net = float(rng.choice(bins_pool, p=[0.55, 0.25, 0.12, 0.08]))
            card_bin = f"{int(b_net)}14720"

            if spec.name == "A_ROUTINE_RETURNING_CLEAN":
                cat = str(
                    rng.choice(
                        ["RETAIL", "ELECTRONICS", "DIGITAL_GIFT_CARD", "OTHER"],
                        p=[0.55, 0.25, 0.10, 0.10],
                    )
                )
                amt = float(rng.uniform(8.0, 320.0))
                cvv_match = bool(rng.random() > 0.015)
                age = int(rng.integers(30, 2200))
                is_vip = bool(rng.random() < 0.18)
                is_first = False
                seen = int(rng.integers(2, 35))
                txns = int(rng.choice([1, 2], p=[0.78, 0.22]))
                users = 1
                bins = 1
                prior_cvv = 0
                cvv_rate = 0.0
                geo_hops = 1
                vpn = False
                ip_type = (
                    IpType.MOBILE_5G.value
                    if rng.random() < 0.35
                    else IpType.RESIDENTIAL_ISP.value
                )

            elif spec.name == "H_RETURNING_HIGH_VALUE_GIFT_CARD":
                cat = "DIGITAL_GIFT_CARD"
                amt = float(rng.uniform(350.0, 1200.0))
                cvv_match = True
                age = int(rng.integers(30, 1800))
                is_vip = bool(rng.random() < 0.20)
                is_first = False
                seen = int(rng.integers(2, 20))
                txns = 1
                users = 1
                bins = 1
                prior_cvv = 0
                cvv_rate = 0.0
                geo_hops = 1
                vpn = False
                ip_type = (
                    IpType.MOBILE_5G.value
                    if rng.random() < 0.30
                    else IpType.RESIDENTIAL_ISP.value
                )

            elif spec.name == "B_OBVIOUS_RETURNING_BOT":
                cat = str(
                    rng.choice(
                        ["RETAIL", "ELECTRONICS", "DIGITAL_GIFT_CARD"],
                        p=[0.25, 0.35, 0.40],
                    )
                )
                amt = float(rng.uniform(15.0, 500.0))
                cvv_match = bool(rng.random() < 0.40)
                age = int(rng.integers(0, 46))
                is_vip = False
                is_first = False
                seen = int(rng.integers(3, 30))
                txns = int(rng.integers(7, 26))
                users = int(rng.integers(1, 6))
                bins = int(rng.integers(3, 9))
                prior_cvv = int(rng.integers(4, max(5, min(16, txns))))
                cvv_rate = float(
                    np.clip(max(0.45, prior_cvv / max(1, txns)), 0.45, 0.95)
                )
                geo_hops = int(rng.integers(1, 5))
                vpn = bool(rng.random() < 0.88)
                ip_type = IpType.DATACENTER_ASN.value if vpn else IpType.RESIDENTIAL_ISP.value

            elif spec.name == "C_MULTI_USER_PROXY_ATO":
                cat = str(
                    rng.choice(
                        ["DIGITAL_GIFT_CARD", "ELECTRONICS", "RETAIL"],
                        p=[0.70, 0.20, 0.10],
                    )
                )
                amt = float(rng.uniform(80.0, 280.0))
                cvv_match = True
                age = int(rng.integers(365, 2001))
                is_vip = bool(rng.random() < 0.65)
                is_first = False
                seen = int(rng.integers(3, 13))
                txns = int(rng.integers(3, 7))
                users = int(rng.integers(2, 5))
                bins = int(rng.integers(1, 4))
                prior_cvv = int(rng.choice([1, 2], p=[0.65, 0.35]))
                cvv_rate = float(prior_cvv / txns)
                geo_hops = int(rng.integers(2, 5))
                vpn = False
                ip_type = IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value

            elif spec.name == "D_FIRST_TIMER_DATACENTER_VPN":
                cat = str(
                    rng.choice(
                        ["RETAIL", "ELECTRONICS", "DIGITAL_GIFT_CARD"],
                        p=[0.40, 0.40, 0.20],
                    )
                )
                amt = float(rng.uniform(40.0, 300.0))
                cvv_match = True
                age = int(rng.integers(0, 30))
                is_vip = False
                is_first = True
                seen = 1
                txns = 1
                users = 1
                bins = 1
                prior_cvv = 0
                cvv_rate = 0.0
                geo_hops = 1
                vpn = True
                ip_type = IpType.DATACENTER_ASN.value

            elif spec.name == "E_CLEAN_FIRST_TIMER_MOBILE_RESIDENTIAL":
                cat = str(rng.choice(["RETAIL", "ELECTRONICS"], p=[0.75, 0.25]))
                amt = float(rng.uniform(20.0, 260.0))
                cvv_match = True
                age = int(rng.integers(0, 30))
                is_vip = False
                is_first = True
                seen = 1
                txns = 1
                users = 1
                bins = 1
                prior_cvv = 0
                cvv_rate = 0.0
                geo_hops = 1
                vpn = False
                ip_type = (
                    IpType.MOBILE_5G.value
                    if rng.random() < 0.55
                    else IpType.RESIDENTIAL_ISP.value
                )

            elif spec.name == "F_SINGLE_CARD_RAPID_BURST":
                cat = str(rng.choice(["RETAIL", "ELECTRONICS"], p=[0.65, 0.35]))
                amt = float(rng.uniform(90.0, 320.0))
                cvv_match = True
                age = int(rng.integers(180, 2001))
                is_vip = bool(rng.random() < 0.75)
                is_first = False
                seen = int(rng.integers(4, 26))
                txns = int(rng.choice([3, 4, 5], p=[0.25, 0.50, 0.25]))
                users = 1
                bins = 1
                prior_cvv = 0
                cvv_rate = 0.0
                geo_hops = 1
                vpn = False
                ip_type = (
                    IpType.MOBILE_5G.value
                    if rng.random() < 0.25
                    else IpType.RESIDENTIAL_ISP.value
                )

            else:  # G_BIN_ENUMERATION_RING
                cat = "MICRO_AUTH"
                amt = float(rng.uniform(1.0, 2.5))
                cvv_match = bool(rng.random() < 0.25)
                age = int(rng.integers(1, 365))
                is_vip = False
                is_first = False
                seen = int(rng.integers(3, 11))
                txns = int(rng.integers(4, 9))
                users = 1
                bins = int(rng.choice([1, 2, 3], p=[0.30, 0.45, 0.25]))
                prior_cvv = int(rng.integers(2, max(3, min(7, txns))))
                cvv_rate = float(rng.uniform(0.55, 0.85))
                geo_hops = 1
                vpn = bool(rng.random() < 0.25)
                ip_type = (
                    IpType.VPN_TUNNEL.value if vpn else IpType.RESIDENTIAL_ISP.value
                )

            _fill_feature_buffer(
                row_buf,
                amount_usd=amt,
                category=cat,
                card_bin=card_bin,
                cvv_match=cvv_match,
                account_age_days=age,
                is_vip=is_vip,
                is_first_time_device=is_first,
                device_seen_count=seen,
                txns_count_5m=txns,
                distinct_users_5m=users,
                distinct_bins_5m=bins,
                prior_cvv_failures_5m=prior_cvv,
                cvv_failure_rate_5m=cvv_rate,
                geo_hops_count_5m=geo_hops,
                vpn_or_datacenter_asn=vpn,
                ip_type_value=ip_type,
            )
            X[idx] = row_buf[0]
            y[idx] = 1 if rng.random() < spec.p_fraud else 0
            cohorts[idx] = spec.name
            idx += 1

    perm = rng.permutation(n_samples)
    X = np.ascontiguousarray(X[perm], dtype=np.float32)
    y = y[perm]
    cohorts = [cohorts[int(i)] for i in perm]
    return X, y, cohorts


def generate_synthetic_payloads(
    n_samples: int = 200,
    seed: int = 42,
) -> list[CanonicalFraudPayload]:
    """Generate sample CanonicalFraudPayload objects aligned with the 8 cohorts."""
    X, _, cohorts = generate_synthetic_dataset(n_samples=n_samples, seed=seed)
    rev_cat = {v: k for k, v in CATEGORY_CODES.items()}
    payloads: list[CanonicalFraudPayload] = []
    base_ts = 1_762_848_000_000

    for i in range(n_samples):
        row = X[i]
        cohort = cohorts[i]
        is_first = bool(round(float(row[9])) == 1)
        seen = max(1, int(round(float(row[10]))))
        if is_first:
            seen = 1
        elif seen == 1:
            seen = 2

        txns = max(1, int(round(float(row[11]))))
        distinct_users = max(1, int(round(float(row[12]))))
        distinct_bins = max(1, int(round(float(row[13]))))
        prior_cvv = max(0, int(round(float(row[14]))))
        cvv_rate = min(1.0, max(0.0, float(row[15])))
        geo_count = max(1, int(round(float(row[16]))))
        vpn = bool(round(float(row[18])) == 1)
        is_mobile = bool(round(float(row[19])) == 1)
        cat = rev_cat.get(float(row[4]), "OTHER")
        bin_digit = max(3, min(6, int(round(float(row[5])))))

        if cohort == "D_FIRST_TIMER_DATACENTER_VPN":
            ip_type = IpType.DATACENTER_ASN
            fp_consistency = FingerprintConsistency.CONTRADICTION
            webgl = "Google SwiftShader (Linux Server)"
            res = "800x600"
            form_ms = 110
            entropy = 0.0
        elif cohort == "C_MULTI_USER_PROXY_ATO":
            ip_type = IpType.RESIDENTIAL_ISP_ROTATING_PROXY
            fp_consistency = FingerprintConsistency.CONSISTENT
            webgl = "ANGLE (NVIDIA GeForce RTX 3060)"
            res = "1920x1080"
            form_ms = 1850
            entropy = 0.21
        else:
            ip_type = (
                IpType.MOBILE_5G
                if is_mobile
                else (IpType.DATACENTER_ASN if vpn else IpType.RESIDENTIAL_ISP)
            )
            fp_consistency = FingerprintConsistency.CONSISTENT
            webgl = "Apple GPU" if is_mobile else "ANGLE (Apple M3)"
            res = "1179x2556" if is_mobile else "1920x1080"
            form_ms = 8500
            entropy = 0.78

        hops = [f"City{h}/ISP_{h}" for h in range(geo_count)]
        payloads.append(
            CanonicalFraudPayload(
                event_id=f"evt_syn_{i:06d}",
                timestamp_epoch_ms=base_ts + i * 1000,
                device_id=f"dev_syn_{i:06d}",
                is_first_time_device=is_first,
                device_seen_count=seen,
                user_context=UserContext(
                    user_id=f"user_syn_{i:06d}",
                    account_age_days=max(0, int(round(float(row[7])))),
                    is_vip=bool(round(float(row[8])) == 1),
                ),
                transaction=TransactionContext(
                    amount_usd=float(row[0]),
                    category=cat,
                    card_bin=f"{bin_digit}14720",
                    cvv_match=bool(round(float(row[6])) == 1),
                ),
                dataflow_5m_window_permutations=WindowPermutations(
                    txns_count_5m=txns,
                    device_id_user_id_distinct_count=distinct_users,
                    card_bin_device_id_distinct_count=distinct_bins,
                    prior_cvv_failures_5m=prior_cvv,
                    cvv_failure_rate_5m=cvv_rate,
                    geo_asn_device_id_hops=hops,
                    session_event_sequence="CHECKOUT",
                ),
                cold_start_telemetry=ColdStartTelemetry(
                    device_fingerprint=DeviceFingerprint(
                        claimed_os_browser="iOS 18.1 / Safari Mobile",
                        webgl_gpu_renderer=webgl,
                        screen_resolution=res,
                        fingerprint_consistency=fp_consistency,
                    ),
                    network_pipe=NetworkPipe(
                        ip_type=ip_type,
                        isp_name="DigitalOcean" if vpn else "Comcast Residential",
                        vpn_or_datacenter_asn=vpn,
                    ),
                    behavioral_biometrics=BehavioralBiometrics(
                        form_fill_duration_ms=form_ms,
                        mouse_movement_entropy=entropy,
                        scroll_count=0 if form_ms < 500 else 4,
                        typing_cadence_wpm=0.0 if form_ms < 500 else 52.0,
                        paste_detected_on_cc=(cohort in {"C_MULTI_USER_PROXY_ATO", "G_BIN_ENUMERATION_RING"}),
                    ),
                ),
                in_worker_lgbm_triage=LGBMTriage(
                    p_fraud_score=0.5,
                    routing_reason="UNSCORED_SYNTHETIC",
                ),
            )
        )
    return payloads
