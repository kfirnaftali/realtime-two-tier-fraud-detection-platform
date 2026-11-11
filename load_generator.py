"""Synthetic IEEE-CIS-aligned behavioral stream & 5-scenario red-team generator.

Produces canonical ``RawBehaviorEvent`` payloads covering all three cold-start
telemetry pillars (device fingerprint consistency, IP/ASN network pipe, and
mouse/keyboard/coercion behavioral biometrics) with a deterministic 250-event
block scheduler calibrated to ~83.6% CPU fast-path offload and ~90.8% cold-archive
routing across both standalone streams and full 11-KPI showcase evaluations.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from fraud_platform.schemas import (
    EventType,
    FingerprintConsistency,
    IpType,
    RawBehaviorEvent,
    TaxonomyCode,
)

DEFAULT_START_TS_MS: int = 1_762_848_000_000

SCENARIO_METADATA: dict[int, dict[str, Any]] = {
    1: {
        "scenario_id": 1,
        "name": "Low-and-Slow Residential-Proxy ATO Kill-Chain",
        "summary": (
            "5-step multi-user residential-proxy ATO sequence (Miami -> Dallas -> Chicago) "
            "escalated by DiffusionGemma to CRITICAL / BLOCK_AND_LOCK / ATO_PROXY_KILL_CHAIN; "
            "Attempt #6 shields on CPU Stage 0 Quarantine."
        ),
        "device_id": "dev_99482_x",
    },
    2: {
        "scenario_id": 2,
        "name": "First-Timer Single-Shot Stealth Bot (velocity == 1)",
        "summary": (
            "First-timer headless bot (iOS/SwiftShader contradiction, DigitalOcean DC ASN, "
            "110ms fill, 0.0 entropy) caught by DiffusionGemma as FIRST_TIMER_STEALTH_BOT."
        ),
        "device_id": "dev_new_8812a",
    },
    3: {
        "scenario_id": 3,
        "name": "Automated Card-Testing & BIN Enumeration Ring",
        "summary": (
            "Rapid $1-$2 micro-auths on BIN 414720 with 75% CVV failures and CC paste "
            "detected as BIN_TESTING_RING -> HOT_GRAPH_QUARANTINE."
        ),
        "device_id": "dev_bin_ring_4147",
    },
    4: {
        "scenario_id": 4,
        "name": "Legitimate VIP Flash-Sale Shopper Rescue",
        "summary": (
            "4 rapid VIP checkouts ($640.00) on consistent Apple M3 + Bezeq residential ISP "
            "with high LightGBM score rescued by DiffusionGemma to LOW / APPROVE / CLEAN_VIP_BURST."
        ),
        "device_id": "dev_vip_flash_01",
    },
    5: {
        "scenario_id": 5,
        "name": "Legitimate First-Time Customer Onboarding",
        "summary": (
            "First-timer guest ($95.00) on real iPhone over 5G with 9.4s natural cadence "
            "approved as LOW / APPROVE / CLEAN_FIRST_TIMER / COLD_DISPUTE_ARCHIVE."
        ),
        "device_id": "dev_first_clean_9901",
    },
}

_CLEAN_DEVICE_PROFILES: tuple[dict[str, str], ...] = (
    {
        "claimed_os_browser": "macOS 15.1 / Safari 18",
        "webgl_gpu_renderer": "ANGLE (Apple M3)",
        "screen_resolution": "2560x1600",
        "timezone": "America/New_York",
    },
    {
        "claimed_os_browser": "iOS 18.1 / Safari Mobile",
        "webgl_gpu_renderer": "Apple GPU",
        "screen_resolution": "1179x2556",
        "timezone": "America/Chicago",
    },
    {
        "claimed_os_browser": "Windows 11 / Chrome 130",
        "webgl_gpu_renderer": "ANGLE (NVIDIA GeForce RTX 3060 Direct3D11)",
        "screen_resolution": "1920x1080",
        "timezone": "America/Los_Angeles",
    },
    {
        "claimed_os_browser": "Android 15 / Chrome Mobile",
        "webgl_gpu_renderer": "Adreno (TM) 740",
        "screen_resolution": "1080x2400",
        "timezone": "Asia/Jerusalem",
    },
)

_CLEAN_NETWORK_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "ip_type": IpType.RESIDENTIAL_ISP.value,
        "isp_name": "Comcast Residential",
        "asn": "AS7922",
        "city": "Boston",
    },
    {
        "ip_type": IpType.RESIDENTIAL_ISP.value,
        "isp_name": "Verizon Fios",
        "asn": "AS701",
        "city": "New York",
    },
    {
        "ip_type": IpType.MOBILE_5G.value,
        "isp_name": "T-Mobile 5G",
        "asn": "AS21928",
        "city": "Austin",
    },
    {
        "ip_type": IpType.RESIDENTIAL_ISP.value,
        "isp_name": "Bezeq",
        "asn": "AS8551",
        "city": "Tel Aviv",
    },
)

_CLEAN_BINS: tuple[str, ...] = ("414720", "453201", "542418", "378282")
_ATTACK_BINS: tuple[str, ...] = (
    "414720",
    "453201",
    "542418",
    "400012",
    "411111",
    "510510",
    "424242",
    "491600",
)


def _make_event(
    *,
    event_id: str,
    timestamp_epoch_ms: int,
    device_id: str,
    event_type: str = EventType.CHECKOUT.value,
    user_id: str,
    account_age_days: int,
    is_vip: bool,
    amount_usd: float,
    category: str,
    card_bin: str,
    cvv_match: bool,
    claimed_os_browser: str,
    webgl_gpu_renderer: str,
    screen_resolution: str,
    fingerprint_consistency: str,
    ip_type: str,
    isp_name: str,
    asn: str,
    vpn_or_datacenter_asn: bool,
    tcp_rtt_contradiction: bool,
    city: Optional[str],
    form_fill_duration_ms: int,
    mouse_movement_entropy: float,
    scroll_count: int,
    typing_cadence_wpm: float,
    cc_field_input_method: str = "TYPED_NATURAL",
    paste_detected_on_cc: bool = False,
    active_call_detected: bool = False,
    timezone: str = "America/New_York",
    is_fraud: bool = False,
    is_vip_burst: bool = False,
    expected_taxonomy: Optional[str] = None,
    scenario_id: Optional[int] = None,
) -> dict[str, Any]:
    gt: dict[str, Any] = {
        "is_fraud": is_fraud,
        "is_vip_burst": is_vip_burst,
    }
    if expected_taxonomy is not None:
        gt["expected_taxonomy"] = expected_taxonomy
    if scenario_id is not None:
        gt["scenario_id"] = scenario_id

    return {
        "event_id": event_id,
        "timestamp_epoch_ms": int(timestamp_epoch_ms),
        "device_id": device_id,
        "event_type": event_type,
        "user_context": {
            "user_id": user_id,
            "account_age_days": int(account_age_days),
            "is_vip": bool(is_vip),
        },
        "transaction": {
            "amount_usd": round(float(amount_usd), 2),
            "category": category,
            "card_bin": card_bin,
            "cvv_match": bool(cvv_match),
        },
        "cold_start_telemetry": {
            "device_fingerprint": {
                "claimed_os_browser": claimed_os_browser,
                "webgl_gpu_renderer": webgl_gpu_renderer,
                "screen_resolution": screen_resolution,
                "system_lang": "en-US",
                "timezone": timezone,
                "fingerprint_consistency": fingerprint_consistency,
            },
            "network_pipe": {
                "ip_type": ip_type,
                "isp_name": isp_name,
                "asn": asn,
                "vpn_or_datacenter_asn": bool(vpn_or_datacenter_asn),
                "tcp_rtt_contradiction": bool(tcp_rtt_contradiction),
                "city": city,
            },
            "behavioral_biometrics": {
                "form_fill_duration_ms": int(form_fill_duration_ms),
                "mouse_movement_entropy": round(float(mouse_movement_entropy), 4),
                "scroll_count": int(scroll_count),
                "typing_cadence_wpm": round(float(typing_cadence_wpm), 2),
                "cc_field_input_method": cc_field_input_method,
                "paste_detected_on_cc": bool(paste_detected_on_cc),
                "active_call_detected": bool(active_call_detected),
            },
        },
        "ground_truth_label": gt,
    }


class BehavioralStreamGenerator:
    """Deterministic 250-event block stream generator calibrated to ~83.6% CPU / ~90.8% Cold.

    Maintains a 20-device returning pool whose per-visit timestamp stride exceeds the
    5-minute (300,000 ms) window so returning visits stay at ``txns_count_5m == 1``
    and resolve on ``LightGBM`` CPU fast-path, while interleaving first-timers,
    gray-zone gift cards, VIP flash-sale bursts, stealth bots + quarantine repeats,
    high-velocity ``LGBM_CPU_BOT`` bursts, and proxy ATO kill-chains.
    """

    BLOCK_SIZE: int = 250
    RET_POOL_SIZE: int = 20

    def __init__(
        self,
        seed: int = 42,
        start_ts_ms: int = DEFAULT_START_TS_MS,
        *,
        stream_tag: str = "stream",
    ) -> None:
        self.seed = int(seed)
        self.start_ts_ms = int(start_ts_ms)
        self.stream_tag = stream_tag
        self.reset(self.seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset generator RNG, counters, and block buffer deterministically."""
        if seed is not None:
            self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._event_counter = 0
        self._block_index = 0
        self._clean_cursor = 0
        self._ts_ms = self.start_ts_ms
        self._ret_seen: set[int] = set()
        self._ret_last_ts: dict[int, int] = {}
        self._buffer: list[dict[str, Any]] = []

    def _next_event_id(self, prefix: str) -> str:
        self._event_counter += 1
        return f"evt_{self.stream_tag}_{self.seed}_{prefix}_{self._event_counter:06d}"

    def _advance_ts(self, delta_ms: int) -> int:
        self._ts_ms += int(delta_ms)
        return self._ts_ms

    def _build_returning_clean(self, slot_idx: int, *, first_visit: bool) -> dict[str, Any]:
        dev_profile = _CLEAN_DEVICE_PROFILES[slot_idx % len(_CLEAN_DEVICE_PROFILES)]
        net_profile = _CLEAN_NETWORK_PROFILES[slot_idx % len(_CLEAN_NETWORK_PROFILES)]
        card_bin = _CLEAN_BINS[slot_idx % len(_CLEAN_BINS)]
        device_id = f"dev_{self.stream_tag}_{self.seed}_ret_{slot_idx:03d}"
        user_id = f"user_{self.stream_tag}_{self.seed}_ret_{slot_idx:03d}"

        min_ts = self._ret_last_ts.get(slot_idx, self._ts_ms - 350_000) + 320_000
        ts = max(self._ts_ms + 16_000, min_ts)
        self._ts_ms = ts
        self._ret_last_ts[slot_idx] = ts
        self._ret_seen.add(slot_idx)

        category = "ELECTRONICS" if self._rng.random() < 0.15 else "RETAIL"
        amount = self._rng.uniform(22.0, 185.0)
        return _make_event(
            event_id=self._next_event_id("ft_warm" if first_visit else "ret_clean"),
            timestamp_epoch_ms=ts,
            device_id=device_id,
            user_id=user_id,
            account_age_days=self._rng.randint(240, 1600),
            is_vip=False,
            amount_usd=amount,
            category=category,
            card_bin=card_bin,
            cvv_match=True,
            claimed_os_browser=dev_profile["claimed_os_browser"],
            webgl_gpu_renderer=dev_profile["webgl_gpu_renderer"],
            screen_resolution=dev_profile["screen_resolution"],
            timezone=dev_profile["timezone"],
            fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
            ip_type=net_profile["ip_type"],
            isp_name=net_profile["isp_name"],
            asn=net_profile["asn"],
            vpn_or_datacenter_asn=False,
            tcp_rtt_contradiction=False,
            city=net_profile["city"],
            form_fill_duration_ms=self._rng.randint(5200, 12500),
            mouse_movement_entropy=self._rng.uniform(0.68, 0.92),
            scroll_count=self._rng.randint(4, 11),
            typing_cadence_wpm=self._rng.uniform(36.0, 68.0),
            is_fraud=False,
            is_vip_burst=False,
            expected_taxonomy=(
                TaxonomyCode.CLEAN_FIRST_TIMER.value
                if first_visit
                else TaxonomyCode.CLEAN_RETURNING.value
            ),
        )

    def _build_fresh_first_timer(self, seq_num: int) -> dict[str, Any]:
        dev_profile = _CLEAN_DEVICE_PROFILES[seq_num % len(_CLEAN_DEVICE_PROFILES)]
        net_profile = _CLEAN_NETWORK_PROFILES[(seq_num + 1) % len(_CLEAN_NETWORK_PROFILES)]
        ts = self._advance_ts(12_000)
        return _make_event(
            event_id=self._next_event_id("ft_clean"),
            timestamp_epoch_ms=ts,
            device_id=f"dev_{self.stream_tag}_{self.seed}_ft_{seq_num:06d}",
            user_id=f"user_{self.stream_tag}_{self.seed}_ft_{seq_num:06d}",
            account_age_days=self._rng.randint(0, 14),
            is_vip=False,
            amount_usd=self._rng.uniform(35.0, 165.0),
            category="RETAIL",
            card_bin=_CLEAN_BINS[seq_num % len(_CLEAN_BINS)],
            cvv_match=True,
            claimed_os_browser=dev_profile["claimed_os_browser"],
            webgl_gpu_renderer=dev_profile["webgl_gpu_renderer"],
            screen_resolution=dev_profile["screen_resolution"],
            timezone=dev_profile["timezone"],
            fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
            ip_type=net_profile["ip_type"],
            isp_name=net_profile["isp_name"],
            asn=net_profile["asn"],
            vpn_or_datacenter_asn=False,
            tcp_rtt_contradiction=False,
            city=net_profile["city"],
            form_fill_duration_ms=self._rng.randint(6000, 13000),
            mouse_movement_entropy=self._rng.uniform(0.70, 0.93),
            scroll_count=self._rng.randint(4, 10),
            typing_cadence_wpm=self._rng.uniform(35.0, 62.0),
            is_fraud=False,
            is_vip_burst=False,
            expected_taxonomy=TaxonomyCode.CLEAN_FIRST_TIMER.value,
        )

    def _build_gray_zone_clean(self, slot_idx: int) -> dict[str, Any]:
        dev_profile = _CLEAN_DEVICE_PROFILES[slot_idx % len(_CLEAN_DEVICE_PROFILES)]
        net_profile = _CLEAN_NETWORK_PROFILES[slot_idx % len(_CLEAN_NETWORK_PROFILES)]
        card_bin = _CLEAN_BINS[slot_idx % len(_CLEAN_BINS)]
        device_id = f"dev_{self.stream_tag}_{self.seed}_ret_{slot_idx:03d}"
        user_id = f"user_{self.stream_tag}_{self.seed}_ret_{slot_idx:03d}"

        min_ts = self._ret_last_ts.get(slot_idx, self._ts_ms - 350_000) + 320_000
        ts = max(self._ts_ms + 16_000, min_ts)
        self._ts_ms = ts
        self._ret_last_ts[slot_idx] = ts

        return _make_event(
            event_id=self._next_event_id("gray_clean"),
            timestamp_epoch_ms=ts,
            device_id=device_id,
            user_id=user_id,
            account_age_days=self._rng.randint(365, 1400),
            is_vip=False,
            amount_usd=self._rng.uniform(420.0, 485.0),
            category="DIGITAL_GIFT_CARD",
            card_bin=card_bin,
            cvv_match=True,
            claimed_os_browser=dev_profile["claimed_os_browser"],
            webgl_gpu_renderer=dev_profile["webgl_gpu_renderer"],
            screen_resolution=dev_profile["screen_resolution"],
            timezone=dev_profile["timezone"],
            fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
            ip_type=net_profile["ip_type"],
            isp_name=net_profile["isp_name"],
            asn=net_profile["asn"],
            vpn_or_datacenter_asn=False,
            tcp_rtt_contradiction=False,
            city=net_profile["city"],
            form_fill_duration_ms=self._rng.randint(6500, 11000),
            mouse_movement_entropy=self._rng.uniform(0.72, 0.90),
            scroll_count=self._rng.randint(4, 9),
            typing_cadence_wpm=self._rng.uniform(40.0, 62.0),
            is_fraud=False,
            is_vip_burst=False,
            expected_taxonomy=TaxonomyCode.CLEAN_RETURNING.value,
        )

    def _build_vip_burst(self, block_id: int) -> list[dict[str, Any]]:
        device_id = f"dev_{self.stream_tag}_{self.seed}_vip_{block_id:04d}"
        user_id = f"user_{self.stream_tag}_{self.seed}_vip_{block_id:04d}"
        events: list[dict[str, Any]] = []
        for i in range(4):
            ts = self._advance_ts(20_000)
            events.append(
                _make_event(
                    event_id=self._next_event_id(f"vip_{i}"),
                    timestamp_epoch_ms=ts,
                    device_id=device_id,
                    user_id=user_id,
                    account_age_days=980,
                    is_vip=True,
                    amount_usd=160.0,
                    category="RETAIL",
                    card_bin="414720",
                    cvv_match=True,
                    claimed_os_browser="macOS 15 / Safari 18",
                    webgl_gpu_renderer="ANGLE (Apple M3)",
                    screen_resolution="2560x1600",
                    timezone="Asia/Jerusalem",
                    fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                    ip_type=IpType.RESIDENTIAL_ISP.value,
                    isp_name="Bezeq",
                    asn="AS8551",
                    vpn_or_datacenter_asn=False,
                    tcp_rtt_contradiction=False,
                    city="Tel Aviv",
                    form_fill_duration_ms=5600 + i * 250,
                    mouse_movement_entropy=0.82,
                    scroll_count=6,
                    typing_cadence_wpm=60.0,
                    is_fraud=False,
                    is_vip_burst=True,
                    expected_taxonomy=(
                        TaxonomyCode.CLEAN_FIRST_TIMER.value
                        if i == 0
                        else TaxonomyCode.CLEAN_VIP_BURST.value
                    ),
                )
            )
        return events

    def _build_stealth_bot_and_repeats(
        self,
        tag: str,
        *,
        repeat_count: int = 3,
    ) -> list[dict[str, Any]]:
        device_id = f"dev_{self.stream_tag}_{self.seed}_sbot_{tag}"
        user_id = f"user_{self.stream_tag}_{self.seed}_sbot_{tag}"
        events: list[dict[str, Any]] = []
        for idx in range(1 + repeat_count):
            ts = self._advance_ts(4_000)
            events.append(
                _make_event(
                    event_id=self._next_event_id(f"sbot_{idx}"),
                    timestamp_epoch_ms=ts,
                    device_id=device_id,
                    user_id=user_id,
                    account_age_days=1,
                    is_vip=False,
                    amount_usd=120.0 + idx * 15.0,
                    category="ELECTRONICS",
                    card_bin="414720",
                    cvv_match=True,
                    claimed_os_browser="iOS 18.1 / Safari Mobile",
                    webgl_gpu_renderer="Google SwiftShader (Linux Server)",
                    screen_resolution="800x600",
                    timezone="UTC",
                    fingerprint_consistency=FingerprintConsistency.CONTRADICTION.value,
                    ip_type=IpType.DATACENTER_ASN.value,
                    isp_name="DigitalOcean",
                    asn="AS14061",
                    vpn_or_datacenter_asn=True,
                    tcp_rtt_contradiction=True,
                    city="Frankfurt",
                    form_fill_duration_ms=110,
                    mouse_movement_entropy=0.0,
                    scroll_count=0,
                    typing_cadence_wpm=0.0,
                    cc_field_input_method="PROGRAMMATIC_AUTOFILL",
                    paste_detected_on_cc=False,
                    is_fraud=True,
                    expected_taxonomy=TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value,
                )
            )
        return events

    def _build_cpu_bot_burst(self, block_id: int) -> list[dict[str, Any]]:
        device_id = f"dev_{self.stream_tag}_{self.seed}_cpubot_{block_id:04d}"
        user_id = f"user_{self.stream_tag}_{self.seed}_cpubot_{block_id:04d}"
        events: list[dict[str, Any]] = []
        for idx in range(8):
            ts = self._advance_ts(3_000)
            is_checkout = idx == 7
            events.append(
                _make_event(
                    event_id=self._next_event_id(f"cpubot_{idx}"),
                    timestamp_epoch_ms=ts,
                    device_id=device_id,
                    event_type=(
                        EventType.CHECKOUT.value if is_checkout else EventType.CVV_FAIL.value
                    ),
                    user_id=user_id,
                    account_age_days=5,
                    is_vip=False,
                    amount_usd=310.0 if is_checkout else 1.25,
                    category="DIGITAL_GIFT_CARD" if is_checkout else "MICRO_AUTH",
                    card_bin=_ATTACK_BINS[idx % len(_ATTACK_BINS)],
                    cvv_match=is_checkout,
                    claimed_os_browser="Windows 11 / Chrome 130",
                    webgl_gpu_renderer="Google SwiftShader (Linux Server)",
                    screen_resolution="1280x720",
                    timezone="UTC",
                    fingerprint_consistency=FingerprintConsistency.INCONSISTENT.value,
                    ip_type=IpType.DATACENTER_ASN.value,
                    isp_name="DigitalOcean",
                    asn="AS14061",
                    vpn_or_datacenter_asn=True,
                    tcp_rtt_contradiction=True,
                    city="Amsterdam",
                    form_fill_duration_ms=180,
                    mouse_movement_entropy=0.02,
                    scroll_count=0,
                    typing_cadence_wpm=0.0,
                    cc_field_input_method="PROGRAMMATIC_AUTOFILL",
                    paste_detected_on_cc=True,
                    is_fraud=True,
                    expected_taxonomy=TaxonomyCode.BIN_TESTING_RING.value,
                )
            )
        return events

    def _build_ato_kill_chain(self, block_id: int) -> list[dict[str, Any]]:
        device_id = f"dev_{self.stream_tag}_{self.seed}_ato_{block_id:04d}"
        steps = (
            (EventType.LOGIN_FAIL.value, "user_ato_104", 0.0, "RETAIL", "414720", True, "Miami", "Comcast Residential", "AS7922", False, 2400, 0.35, "TYPED_NATURAL"),
            (EventType.LOGIN_OK.value, "user_ato_289", 0.0, "RETAIL", "414720", True, "Dallas", "ATT Residential", "AS7018", False, 2100, 0.30, "TYPED_NATURAL"),
            (EventType.CVV_FAIL.value, "user_ato_289", 0.0, "RETAIL", "453201", False, "Dallas", "ATT Residential", "AS7018", True, 1750, 0.24, "COPY_PASTE_DETECTED"),
            (EventType.EMAIL_CHANGE.value, "user_ato_771", 0.0, "RETAIL", "414720", True, "Chicago", "Verizon Residential", "AS701", False, 1950, 0.22, "TYPED_NATURAL"),
            (EventType.CHECKOUT.value, "user_ato_771", 185.0, "DIGITAL_GIFT_CARD", "414720", True, "Chicago", "Verizon Residential", "AS701", True, 1850, 0.21, "COPY_PASTE_DETECTED"),
        )
        offsets = (10_000, 35_000, 45_000, 55_000, 18_000)
        events: list[dict[str, Any]] = []
        for idx, (
            ev_type,
            uid,
            amt,
            cat,
            cbin,
            cvv_ok,
            city,
            isp,
            asn,
            paste_cc,
            fill_ms,
            entropy,
            input_method,
        ) in enumerate(steps):
            ts = self._advance_ts(offsets[idx])
            events.append(
                _make_event(
                    event_id=self._next_event_id(f"ato_{idx}"),
                    timestamp_epoch_ms=ts,
                    device_id=device_id,
                    event_type=ev_type,
                    user_id=uid,
                    account_age_days=1460 if "771" in uid else 180,
                    is_vip=("771" in uid),
                    amount_usd=amt,
                    category=cat,
                    card_bin=cbin,
                    cvv_match=cvv_ok,
                    claimed_os_browser="Windows 11 / Chrome 130",
                    webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                    screen_resolution="1920x1080",
                    timezone="America/Chicago",
                    fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                    ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                    isp_name=isp,
                    asn=asn,
                    vpn_or_datacenter_asn=False,
                    tcp_rtt_contradiction=False,
                    city=city,
                    form_fill_duration_ms=fill_ms,
                    mouse_movement_entropy=entropy,
                    scroll_count=2,
                    typing_cadence_wpm=42.0,
                    cc_field_input_method=input_method,
                    paste_detected_on_cc=paste_cc,
                    is_fraud=True,
                    expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                )
            )
        return events

    def _fill_next_block(self) -> None:
        b = self._block_index
        self._block_index += 1

        def _emit_warmup_or_first_timer(idx: int) -> dict[str, Any]:
            if b == 0 and idx not in self._ret_seen:
                return self._build_returning_clean(idx, first_visit=True)
            return self._build_fresh_first_timer(b * 20 + idx)

        def _next_ret_clean() -> dict[str, Any]:
            slot = self._clean_cursor % self.RET_POOL_SIZE
            self._clean_cursor += 1
            first = b == 0 and slot not in self._ret_seen
            return self._build_returning_clean(slot, first_visit=first)

        # Emit strictly in chronological generation order (zero timestamp inversions).
        # Warm all 20 returning-pool devices (0..9, then 10..19) before any ret_clean
        # visit so every ft_warm precedes ret_clean on the same device_id.
        slots: list[dict[str, Any]] = []
        for idx in range(10):
            slots.append(_emit_warmup_or_first_timer(idx))
        slots.extend(self._build_stealth_bot_and_repeats(f"{b}_a", repeat_count=3))
        for idx in range(10, 20):
            slots.append(_emit_warmup_or_first_timer(idx))

        slots.extend(_next_ret_clean() for _ in range(12))
        slots.extend(self._build_vip_burst(b))
        slots.extend(_next_ret_clean() for _ in range(63))
        slots.extend(self._build_gray_zone_clean(i) for i in range(2))
        slots.extend(self._build_cpu_bot_burst(b))
        slots.extend(_next_ret_clean() for _ in range(45))
        slots.extend(self._build_stealth_bot_and_repeats(f"{b}_b", repeat_count=3))
        slots.extend(_next_ret_clean() for _ in range(40))
        slots.extend(self._build_ato_kill_chain(b))
        slots.extend(self._build_gray_zone_clean(i) for i in range(2, 4))
        slots.extend(self._build_stealth_bot_and_repeats(f"{b}_s1", repeat_count=0))
        slots.extend(_next_ret_clean() for _ in range(30))
        slots.extend(self._build_stealth_bot_and_repeats(f"{b}_s2", repeat_count=0))
        slots.extend(_next_ret_clean() for _ in range(9))

        self._buffer.extend(slots)

    def next_event(self) -> dict[str, Any]:
        """Generate the next synthetic behavioral event dict."""
        if not self._buffer:
            self._fill_next_block()
        return self._buffer.pop(0)

    def generate_batch(self, count: int) -> list[dict[str, Any]]:
        """Generate ``count`` synthetic behavioral events deterministically."""
        n = int(count)
        if n < 0:
            raise ValueError("count must be >= 0")
        if n == 0:
            return []
        return [self.next_event() for _ in range(n)]


def generate_stream_batch(
    count: int = 500,
    seed: int = 42,
    *,
    start_ts_ms: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Generate a deterministic batch of synthetic behavioral stream events."""
    n = int(count)
    if n < 0:
        raise ValueError("count must be >= 0")
    if n == 0:
        return []
    gen = BehavioralStreamGenerator(
        seed=seed,
        start_ts_ms=DEFAULT_START_TS_MS if start_ts_ms is None else int(start_ts_ms),
    )
    return gen.generate_batch(n)


def build_scenario_events(
    scenario_id: int,
    *,
    include_followup: bool = False,
    followup_only: bool = False,
    base_ts_ms: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Build exact deterministic Red-Team / Showcase Scenario events for Scenarios 1-5."""
    sid = int(scenario_id)
    if sid not in SCENARIO_METADATA:
        raise ValueError(f"Unknown scenario_id={scenario_id}; expected 1..5")

    t0 = DEFAULT_START_TS_MS if base_ts_ms is None else int(base_ts_ms)

    if sid == 1:
        attempt_6 = _make_event(
            event_id="evt_sc1_attempt_6",
            timestamp_epoch_ms=t0 + 178_000,
            device_id="dev_99482_x",
            event_type=EventType.CHECKOUT.value,
            user_id="user_771",
            account_age_days=1460,
            is_vip=True,
            amount_usd=12.0,
            category="RETAIL",
            card_bin="414720",
            cvv_match=True,
            claimed_os_browser="Windows 11 / Chrome 130",
            webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
            screen_resolution="1920x1080",
            timezone="America/Chicago",
            fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
            ip_type=IpType.RESIDENTIAL_ISP.value,
            isp_name="Verizon Residential",
            asn="AS701",
            vpn_or_datacenter_asn=False,
            tcp_rtt_contradiction=False,
            city="Chicago",
            form_fill_duration_ms=4800,
            mouse_movement_entropy=0.72,
            scroll_count=4,
            typing_cadence_wpm=48.0,
            is_fraud=True,
            expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
            scenario_id=1,
        )
        if followup_only:
            return [attempt_6]

        base_events = [
            _make_event(
                event_id="evt_sc1_1_login_fail",
                timestamp_epoch_ms=t0,
                device_id="dev_99482_x",
                event_type=EventType.LOGIN_FAIL.value,
                user_id="user_104",
                account_age_days=220,
                is_vip=False,
                amount_usd=0.0,
                category="RETAIL",
                card_bin="414720",
                cvv_match=True,
                claimed_os_browser="Windows 11 / Chrome 130",
                webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                screen_resolution="1920x1080",
                timezone="America/New_York",
                fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                isp_name="Comcast Residential",
                asn="AS7922",
                vpn_or_datacenter_asn=False,
                tcp_rtt_contradiction=False,
                city="Miami",
                form_fill_duration_ms=2600,
                mouse_movement_entropy=0.38,
                scroll_count=2,
                typing_cadence_wpm=44.0,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                scenario_id=1,
            ),
            _make_event(
                event_id="evt_sc1_2_login_ok",
                timestamp_epoch_ms=t0 + 40_000,
                device_id="dev_99482_x",
                event_type=EventType.LOGIN_OK.value,
                user_id="user_289",
                account_age_days=310,
                is_vip=False,
                amount_usd=0.0,
                category="RETAIL",
                card_bin="414720",
                cvv_match=True,
                claimed_os_browser="Windows 11 / Chrome 130",
                webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                screen_resolution="1920x1080",
                timezone="America/Chicago",
                fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                isp_name="ATT Residential",
                asn="AS7018",
                vpn_or_datacenter_asn=False,
                tcp_rtt_contradiction=False,
                city="Dallas",
                form_fill_duration_ms=2200,
                mouse_movement_entropy=0.32,
                scroll_count=2,
                typing_cadence_wpm=46.0,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                scenario_id=1,
            ),
            _make_event(
                event_id="evt_sc1_3_cvv_fail",
                timestamp_epoch_ms=t0 + 90_000,
                device_id="dev_99482_x",
                event_type=EventType.CVV_FAIL.value,
                user_id="user_289",
                account_age_days=310,
                is_vip=False,
                amount_usd=0.0,
                category="RETAIL",
                card_bin="453201",
                cvv_match=False,
                claimed_os_browser="Windows 11 / Chrome 130",
                webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                screen_resolution="1920x1080",
                timezone="America/Chicago",
                fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                isp_name="ATT Residential",
                asn="AS7018",
                vpn_or_datacenter_asn=False,
                tcp_rtt_contradiction=False,
                city="Dallas",
                form_fill_duration_ms=1700,
                mouse_movement_entropy=0.25,
                scroll_count=1,
                typing_cadence_wpm=40.0,
                cc_field_input_method="COPY_PASTE_DETECTED",
                paste_detected_on_cc=True,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                scenario_id=1,
            ),
            _make_event(
                event_id="evt_sc1_4_email_change",
                timestamp_epoch_ms=t0 + 150_000,
                device_id="dev_99482_x",
                event_type=EventType.EMAIL_CHANGE.value,
                user_id="user_771",
                account_age_days=1460,
                is_vip=True,
                amount_usd=0.0,
                category="RETAIL",
                card_bin="414720",
                cvv_match=True,
                claimed_os_browser="Windows 11 / Chrome 130",
                webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                screen_resolution="1920x1080",
                timezone="America/Chicago",
                fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                isp_name="Verizon Residential",
                asn="AS701",
                vpn_or_datacenter_asn=False,
                tcp_rtt_contradiction=False,
                city="Chicago",
                form_fill_duration_ms=1950,
                mouse_movement_entropy=0.23,
                scroll_count=2,
                typing_cadence_wpm=42.0,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                scenario_id=1,
            ),
            _make_event(
                event_id="evt_sc1_5_checkout",
                timestamp_epoch_ms=t0 + 168_000,
                device_id="dev_99482_x",
                event_type=EventType.CHECKOUT.value,
                user_id="user_771",
                account_age_days=1460,
                is_vip=True,
                amount_usd=185.0,
                category="DIGITAL_GIFT_CARD",
                card_bin="414720",
                cvv_match=True,
                claimed_os_browser="Windows 11 / Chrome 130",
                webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                screen_resolution="1920x1080",
                timezone="America/Chicago",
                fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY.value,
                isp_name="Verizon Residential",
                asn="AS701",
                vpn_or_datacenter_asn=False,
                tcp_rtt_contradiction=False,
                city="Chicago",
                form_fill_duration_ms=1850,
                mouse_movement_entropy=0.21,
                scroll_count=2,
                typing_cadence_wpm=42.0,
                cc_field_input_method="COPY_PASTE_DETECTED",
                paste_detected_on_cc=True,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
                scenario_id=1,
            ),
        ]
        if include_followup:
            base_events.append(attempt_6)
        return base_events

    if sid == 2:
        return [
            _make_event(
                event_id="evt_sc2_1_stealth_bot",
                timestamp_epoch_ms=t0,
                device_id="dev_new_8812a",
                event_type=EventType.CHECKOUT.value,
                user_id="user_new_bot_8812a",
                account_age_days=1,
                is_vip=False,
                amount_usd=120.0,
                category="ELECTRONICS",
                card_bin="414720",
                cvv_match=True,
                claimed_os_browser="iOS 18.1 / Safari Mobile",
                webgl_gpu_renderer="Google SwiftShader (Linux Server)",
                screen_resolution="800x600",
                timezone="UTC",
                fingerprint_consistency=FingerprintConsistency.CONTRADICTION.value,
                ip_type=IpType.DATACENTER_ASN.value,
                isp_name="DigitalOcean",
                asn="AS14061",
                vpn_or_datacenter_asn=True,
                tcp_rtt_contradiction=True,
                city="Frankfurt",
                form_fill_duration_ms=110,
                mouse_movement_entropy=0.0,
                scroll_count=0,
                typing_cadence_wpm=0.0,
                cc_field_input_method="PROGRAMMATIC_AUTOFILL",
                paste_detected_on_cc=False,
                is_fraud=True,
                expected_taxonomy=TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value,
                scenario_id=2,
            )
        ]

    if sid == 3:
        amounts = (1.00, 1.25, 1.50, 2.00)
        events: list[dict[str, Any]] = []
        for idx, amt in enumerate(amounts):
            is_checkout = idx == 3
            events.append(
                _make_event(
                    event_id=f"evt_sc3_{idx + 1}",
                    timestamp_epoch_ms=t0 + idx * 4_000,
                    device_id="dev_bin_ring_4147",
                    event_type=(
                        EventType.CHECKOUT.value if is_checkout else EventType.CVV_FAIL.value
                    ),
                    user_id="user_bin_ring_1",
                    account_age_days=30,
                    is_vip=False,
                    amount_usd=amt,
                    category="MICRO_AUTH",
                    card_bin="414720",
                    cvv_match=is_checkout,
                    claimed_os_browser="Windows 11 / Chrome 130",
                    webgl_gpu_renderer="ANGLE (Intel UHD Graphics)",
                    screen_resolution="1920x1080",
                    timezone="America/New_York",
                    fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                    ip_type=IpType.DATACENTER_ASN.value,
                    isp_name="OVHcloud",
                    asn="AS16276",
                    vpn_or_datacenter_asn=True,
                    tcp_rtt_contradiction=False,
                    city="Newark",
                    form_fill_duration_ms=750,
                    mouse_movement_entropy=0.14,
                    scroll_count=1,
                    typing_cadence_wpm=32.0,
                    cc_field_input_method="COPY_PASTE_DETECTED",
                    paste_detected_on_cc=True,
                    is_fraud=True,
                    expected_taxonomy=TaxonomyCode.BIN_TESTING_RING.value,
                    scenario_id=3,
                )
            )
        return events

    if sid == 4:
        events = []
        for idx in range(4):
            events.append(
                _make_event(
                    event_id=f"evt_sc4_{idx + 1}_vip",
                    timestamp_epoch_ms=t0 + idx * 25_000,
                    device_id="dev_vip_flash_01",
                    event_type=EventType.CHECKOUT.value,
                    user_id="user_vip_flash_01",
                    account_age_days=980,
                    is_vip=True,
                    amount_usd=160.0,
                    category="RETAIL",
                    card_bin="414720",
                    cvv_match=True,
                    claimed_os_browser="macOS 15 / Safari 18",
                    webgl_gpu_renderer="ANGLE (Apple M3)",
                    screen_resolution="2560x1600",
                    timezone="Asia/Jerusalem",
                    fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
                    ip_type=IpType.RESIDENTIAL_ISP.value,
                    isp_name="Bezeq",
                    asn="AS8551",
                    vpn_or_datacenter_asn=False,
                    tcp_rtt_contradiction=False,
                    city="Tel Aviv",
                    form_fill_duration_ms=5800,
                    mouse_movement_entropy=0.84,
                    scroll_count=6,
                    typing_cadence_wpm=62.0,
                    is_fraud=False,
                    is_vip_burst=True,
                    expected_taxonomy=(
                        TaxonomyCode.CLEAN_FIRST_TIMER.value
                        if idx == 0
                        else TaxonomyCode.CLEAN_VIP_BURST.value
                    ),
                    scenario_id=4,
                )
            )
        return events

    # Scenario 5: Legitimate First-Time Customer
    return [
        _make_event(
            event_id="evt_sc5_1_clean_ft",
            timestamp_epoch_ms=t0,
            device_id="dev_first_clean_9901",
            event_type=EventType.CHECKOUT.value,
            user_id="user_first_clean_9901",
            account_age_days=0,
            is_vip=False,
            amount_usd=95.0,
            category="RETAIL",
            card_bin="414720",
            cvv_match=True,
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Apple GPU",
            screen_resolution="1179x2556",
            timezone="Asia/Jerusalem",
            fingerprint_consistency=FingerprintConsistency.CONSISTENT.value,
            ip_type=IpType.MOBILE_5G.value,
            isp_name="Cellcom 5G",
            asn="AS1680",
            vpn_or_datacenter_asn=False,
            tcp_rtt_contradiction=False,
            city="Tel Aviv",
            form_fill_duration_ms=9400,
            mouse_movement_entropy=0.86,
            scroll_count=7,
            typing_cadence_wpm=44.0,
            is_fraud=False,
            is_vip_burst=False,
            expected_taxonomy=TaxonomyCode.CLEAN_FIRST_TIMER.value,
            scenario_id=5,
        )
    ]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic Behavioral Fraud Stream & 5-Scenario Red-Team Generator",
    )
    parser.add_argument("--count", type=int, default=100, help="Number of stream events to generate")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate events locally without sending HTTP requests",
    )
    parser.add_argument(
        "--output_file",
        "--output-file",
        dest="output_file",
        type=str,
        default=None,
        help="Optional NDJSON output file path",
    )
    parser.add_argument(
        "--endpoint",
        "--api-url",
        dest="endpoint",
        type=str,
        default=None,
        help="Optional FastAPI /api/events/ingest endpoint URL",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.0,
        help="Optional events-per-second pacing when posting to --endpoint",
    )
    parser.add_argument(
        "--scenario",
        type=int,
        choices=(1, 2, 3, 4, 5),
        default=None,
        help="Optional Showcase Scenario ID (1..5) instead of synthetic stream",
    )
    parser.add_argument(
        "--followup",
        action="store_true",
        help="Include Scenario 1 Attempt #6 follow-up event",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for stream generation, dry-run validation, and HTTP replay."""
    args = _parse_args(argv)
    if args.scenario is not None:
        events = build_scenario_events(
            args.scenario,
            include_followup=bool(args.followup),
        )
    else:
        events = generate_stream_batch(count=args.count, seed=args.seed)

    # Validate every emitted event against canonical RawBehaviorEvent schema
    for ev in events:
        RawBehaviorEvent.model_validate(ev)

    ndjson_lines = [json.dumps(ev, separators=(",", ":")) for ev in events]

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(ndjson_lines) + ("\n" if ndjson_lines else ""), encoding="utf-8")

    if args.dry_run or not args.endpoint:
        if not args.output_file:
            for line in ndjson_lines:
                sys.stdout.write(line + "\n")
        return 0

    import httpx

    with httpx.Client(timeout=10.0) as client:
        if args.eps and args.eps > 0:
            interval = 1.0 / float(args.eps)
            for ev in events:
                resp = client.post(args.endpoint, json=ev)
                resp.raise_for_status()
                time.sleep(interval)
        else:
            resp = client.post(args.endpoint, json=events)
            resp.raise_for_status()
    return 0


__all__ = [
    "BehavioralStreamGenerator",
    "DEFAULT_START_TS_MS",
    "SCENARIO_METADATA",
    "build_scenario_events",
    "generate_stream_batch",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
