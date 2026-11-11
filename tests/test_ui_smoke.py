"""Offline UI smoke, parity, XSS-safety, and Node VM behavioral tests for Milestone M4."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import FileResponse
from starlette.routing import Route
from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
DIST_HTML = FRONTEND_DIR / "dist" / "index.html"
SRC_CSS = FRONTEND_DIR / "src" / "styles.css"
SRC_JS = FRONTEND_DIR / "src" / "app.js"
GITKEEP = REPO_ROOT / "monitoring_app" / "static" / ".gitkeep"


class _StructureParser(HTMLParser):
    """Collect element IDs, data-testids, tags, and inline style/script blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ids: set[str] = set()
        self.testids: set[str] = set()
        self.forms: dict[str, dict[str, str]] = {}
        self.inputs: dict[str, dict[str, str]] = {}
        self.external_urls: list[str] = []
        self._capture_tag: str | None = None
        self._capture_id: str | None = None
        self._buf: list[str] = []
        self.inline_styles: dict[str, str] = {}
        self.inline_scripts: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: ("" if v is None else v) for k, v in attrs}
        if "id" in attr_map:
            self.ids.add(attr_map["id"])
        if "data-testid" in attr_map:
            self.testids.add(attr_map["data-testid"])
        if tag == "form" and "id" in attr_map:
            self.forms[attr_map["id"]] = attr_map
        if tag in {"input", "textarea", "select"} and "id" in attr_map:
            self.inputs[attr_map["id"]] = attr_map
        for key in ("src", "href"):
            val = attr_map.get(key, "")
            if val.startswith(("http://", "https://", "//")):
                self.external_urls.append(val)
        if tag in {"style", "script"}:
            self._capture_tag = tag
            self._capture_id = attr_map.get("id", "")
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._capture_tag is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._capture_tag == tag:
            content = "".join(self._buf)
            key = self._capture_id or "<unnamed>"
            if tag == "style":
                self.inline_styles[key] = content
            elif tag == "script":
                self.inline_scripts[key] = content
            self._capture_tag = None
            self._capture_id = None
            self._buf = []


def _extract_inline_assets(html_text: str) -> tuple[str, str]:
    style_match = re.search(
        r'<style id="app-styles">\n?(.*?)</style>', html_text, flags=re.DOTALL
    )
    script_match = re.search(
        r'<script id="app-script">\n?(.*?)</script>', html_text, flags=re.DOTALL
    )
    assert style_match is not None, "Missing <style id='app-styles'> in dist/index.html"
    assert script_match is not None, "Missing <script id='app-script'> in dist/index.html"
    return style_match.group(1), script_match.group(1)


def test_frontend_files_exist_and_parity_matches() -> None:
    """Verify required UI files exist and dist/index.html matches src/styles.css & src/app.js."""
    assert DIST_HTML.is_file() and DIST_HTML.stat().st_size > 200
    assert SRC_CSS.is_file() and SRC_CSS.stat().st_size > 100
    assert SRC_JS.is_file() and SRC_JS.stat().st_size > 200
    assert GITKEEP.is_file()

    css_text = SRC_CSS.read_text(encoding="utf-8")
    js_text = SRC_JS.read_text(encoding="utf-8")
    html_text = DIST_HTML.read_text(encoding="utf-8")

    assert "</script>" not in js_text.lower(), "app.js must never contain literal </script>"
    assert "</style>" not in css_text.lower(), "styles.css must never contain literal </style>"

    inline_css, inline_js = _extract_inline_assets(html_text)
    assert inline_css == css_text, "dist/index.html <style> drifted from src/styles.css"
    assert inline_js == js_text, "dist/index.html <script> drifted from src/app.js"


def test_zero_external_cdns_and_strict_zero_innerhtml_policy() -> None:
    """Verify zero external CDNs and zero unsafe DOM sinks (innerHTML/eval/document.write)."""
    css_text = SRC_CSS.read_text(encoding="utf-8")
    js_text = SRC_JS.read_text(encoding="utf-8")
    html_text = DIST_HTML.read_text(encoding="utf-8")

    parser = _StructureParser()
    parser.feed(html_text)
    assert parser.external_urls == [], f"Unexpected external CDN URLs: {parser.external_urls}"
    assert not re.search(r"@import\s+url\(|url\(\s*['\"]?https?:", css_text, re.I)

    for forbidden in (
        ".innerHTML",
        ".outerHTML",
        ".insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function(",
    ):
        assert forbidden not in js_text, f"Forbidden unsafe DOM/eval sink found: {forbidden}"


def test_html_structure_ids_testids_and_e2e_markers() -> None:
    """Verify all canonical IDs, data-testids, form attributes, and E2E tokens exist."""
    html_text = DIST_HTML.read_text(encoding="utf-8")
    js_text = SRC_JS.read_text(encoding="utf-8")

    parser = _StructureParser()
    parser.feed(html_text)

    required_ids = {
        "connection-banner",
        "health-status-badge",
        "stream-status-badge",
        "btn-scenario-1",
        "btn-scenario-1-followup",
        "btn-scenario-2",
        "btn-scenario-3",
        "btn-scenario-4",
        "btn-scenario-5",
        "stream-eps-input",
        "btn-stream-start",
        "btn-stream-stop",
        "btn-reset",
        "telemetry-inspector",
        "inspector-empty-state",
        "toggle-isolated-view",
        "toggle-permutations-view",
        "inspector-isolated-pane",
        "inspector-permutations-pane",
        "recent-events-list",
        "comparison-card",
        "comparison-empty-state",
        "comparison-outcome-badge",
        "lgbm-score-value",
        "lgbm-naive-action",
        "lgbm-routing-reason",
        "dgem-slot-q0",
        "dgem-slot-q1",
        "dgem-slot-q2",
        "dgem-slot-q3",
        "comparison-latency-split",
        "comparison-policy-tags",
        "kpi-finops-scorecard",
        "kpi-grid",
        "latency-waterfall",
        "sla-20ms-badge",
        "finops-gpu-saved-pct",
        "finops-gpu-cost-saved",
        "finops-vip-rescued",
        "finops-fraud-blocked",
        "finops-cold-routed-pct",
        "policy-editor-panel",
        "policy-form",
        "policy-rule-input",
        "policy-action-select",
        "policy-submit-btn",
        "policy-error-banner",
        "policy-ttl-badge",
        "active-policies-list",
    }
    missing_ids = sorted(required_ids - parser.ids)
    assert not missing_ids, f"Missing required DOM IDs: {missing_ids}"

    required_testids = {
        "connection-banner",
        "health-status-badge",
        "stream-status-badge",
        "scenario-1-btn",
        "scenario-1-followup-btn",
        "scenario-2-btn",
        "scenario-3-btn",
        "scenario-4-btn",
        "scenario-5-btn",
        "stream-eps-input",
        "stream-start-btn",
        "stream-stop-btn",
        "reset-btn",
        "telemetry-inspector",
        "inspector-empty-state",
        "toggle-isolated-view",
        "toggle-permutations-view",
        "inspector-isolated-pane",
        "inspector-permutations-pane",
        "recent-events-list",
        "comparison-card",
        "comparison-empty-state",
        "comparison-outcome-badge",
        "lgbm-score-value",
        "lgbm-naive-action",
        "lgbm-routing-reason",
        "slot-q0",
        "slot-q1",
        "slot-q2",
        "slot-q3",
        "kpi-finops-scorecard",
        "kpi-grid",
        "latency-waterfall",
        "sla-20ms-badge",
        "policy-editor-panel",
        "policy-form",
        "policy-rule-input",
        "policy-action-select",
        "policy-submit-btn",
        "policy-error-banner",
        "policy-ttl-badge",
        "active-policies-list",
    }
    missing_testids = sorted(required_testids - parser.testids)
    assert not missing_testids, f"Missing required data-testids: {missing_testids}"

    assert "policy-form" in parser.forms
    assert "required" in parser.inputs.get("policy-rule-input", {})

    combined = html_text + "\n" + js_text
    low = combined.lower()
    for token in (
        "inspector",
        "telemetry",
        "permutation",
        "isolated",
        "lightgbm",
        "diffusiongemma",
        "p_fraud_score",
        "routing_reason",
        "q0",
        "q1",
        "q2",
        "q3",
        "rescue",
        "approve",
        "caught",
        "block_and_lock",
        "skipped",
        "$0",
        "step_up_3ds_bio",
        "manual_review",
        "coerced_app_scam",
        "/api/kpis",
        "waterfall",
        "20ms",
        "20 ms",
        "gpu_saved_pct",
        "vip_revenue_rescued_usd",
        "fraud_blocked_usd",
        "cold_routed_pct",
        "/api/policies",
        "propagation_ttl_ms",
        "delete",
        "/api/scenarios/",
        "followup=true",
        "attempt #6",
        "/api/stream/start",
        "/api/stream/stop",
        "/api/reset",
        "trim()",
        "catch",
    ):
        assert token in low, f"Missing required UI marker: {token}"


def test_node_syntax_check_src_and_dist(tmp_path: Path) -> None:
    """Verify node --check passes on both frontend/src/app.js and extracted dist inline script."""
    node = shutil.which("node")
    assert node is not None, "node binary must be available for JS syntax check"

    proc_src = subprocess.run(
        [node, "--check", str(SRC_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_src.returncode == 0, proc_src.stderr

    _, inline_js = _extract_inline_assets(DIST_HTML.read_text(encoding="utf-8"))
    extracted = tmp_path / "dist_inline.js"
    extracted.write_text(inline_js, encoding="utf-8")
    proc_dist = subprocess.run(
        [node, "--check", str(extracted)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dist.returncode == 0, proc_dist.stderr


def test_node_vm_dom_behavioral_smoke(tmp_path: Path) -> None:
    """Execute app.js in a Node VM DOM/fetch harness covering all 4 panels, strict real IDs, zero-biometrics, null/empty KPIs, XSS, concurrency, and resetEpoch races."""
    node = shutil.which("node")
    assert node is not None

    parser = _StructureParser()
    parser.feed(DIST_HTML.read_text(encoding="utf-8"))
    html_ids_path = tmp_path / "html_ids.json"
    html_ids_path.write_text(json.dumps(sorted(parser.ids)), encoding="utf-8")

    harness_js = tmp_path / "vm_smoke.js"
    harness_js.write_text(
        r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const appCode = fs.readFileSync(process.argv[2], "utf8");
const htmlIds = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

class MockElement {
  constructor(tagName) {
    this.tagName = tagName.toUpperCase();
    this._id = "";
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {};
    this.attributes = {};
    this.children = [];
    this.listeners = {};
    this._textContent = "";
    this._ownerDoc = null;
  }
  set id(val) {
    this._id = String(val);
    if (this._ownerDoc && this._id) {
      this._ownerDoc.byId.set(this._id, this);
    }
  }
  get id() {
    return this._id;
  }
  set innerHTML(_v) {
    throw new Error("SECURITY VIOLATION: innerHTML write attempted!");
  }
  set outerHTML(_v) {
    throw new Error("SECURITY VIOLATION: outerHTML write attempted!");
  }
  insertAdjacentHTML() {
    throw new Error("SECURITY VIOLATION: insertAdjacentHTML called!");
  }
  set textContent(val) {
    this._textContent = val === null || val === undefined ? "" : String(val);
    this.children = [];
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join("");
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === "id" && this._ownerDoc) {
      this.id = String(v);
      this._ownerDoc.byId.set(this.id, this);
    }
  }
  getAttribute(k) {
    return Object.prototype.hasOwnProperty.call(this.attributes, k)
      ? this.attributes[k]
      : null;
  }
  appendChild(node) {
    this.children.push(node);
    return node;
  }
  replaceChildren(...nodes) {
    this._textContent = "";
    this.children = [];
    for (const n of nodes) {
      this.appendChild(n);
    }
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  async dispatch(type, evt = { preventDefault() {} }) {
    for (const fn of this.listeners[type] || []) {
      await fn(evt);
    }
  }
}

class MockDocument {
  constructor(initialIds = []) {
    this.readyState = "complete";
    this.byId = new Map();
    this.missingLookups = new Set();
    this.listeners = {};
    for (const id of initialIds) {
      const el = this.createElement("div");
      el.id = id;
      this.byId.set(id, el);
    }
  }
  createElement(tag) {
    const el = new MockElement(tag);
    el._ownerDoc = this;
    return el;
  }
  createTextNode(txt) {
    const el = new MockElement("#text");
    el._textContent = String(txt);
    return el;
  }
  getElementById(id) {
    if (!this.byId.has(id)) {
      this.missingLookups.add(id);
      return null;
    }
    return this.byId.get(id);
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const doc = new MockDocument(htmlIds);

let mockMode = "cold";
let fetchCalls = [];
let shouldFailFetch = false;
let customKpisOverride = null;
let customFetchHandler = null;

const vipRescueEvent = {
  event_id: "evt_vip_4",
  timestamp_epoch_ms: 1700000000000,
  device_id: "dev_vip_4",
  path_taken: "DIFFUSION_GEMMA_SMART_PATH",
  cpu_offloaded: false,
  quarantine_hit: false,
  decision_slots: {
    q0: "LOW",
    q1: "APPROVE",
    q2: "CLEAN_VIP_BURST",
    q3: "COLD_DISPUTE_ARCHIVE"
  },
  latency_breakdown_ms: {
    window_read_ms: 0.4,
    quarantine_lookup_ms: 0.2,
    lgbm_cpu_ms: 0.6,
    psc_hop_ms: 1.5,
    diffusion_unmask_ms: 11.2,
    total_ms: 13.9
  },
  policy_version_applied: 1,
  matched_policy_ids: [],
  reasoning_summary: "VIP flash-sale burst rescued from false positive.",
  canonical_payload: {
    event_id: "evt_vip_4",
    timestamp_epoch_ms: 1700000000000,
    device_id: "dev_vip_4",
    is_first_time_device: false,
    device_seen_count: 10,
    user_context: { user_id: "<script>alert(1)</script>", account_age_days: 900, is_vip: true },
    transaction: { amount_usd: 640.0, category: "APPAREL", card_bin: "411111", cvv_match: true },
    dataflow_5m_window_permutations: {
      txns_count_5m: 4,
      "device_id#user_id_distinct_count": 1,
      "card_bin#device_id_distinct_count": 1,
      prior_cvv_failures_5m: 0,
      cvv_failure_rate_5m: 0.0,
      "geo_asn#device_id_hops": ["AS7018"],
      session_event_sequence: "LOGIN_OK -> CHECKOUT"
    },
    cold_start_telemetry: {
      device_fingerprint: {
        claimed_os_browser: "iOS 18.1 Safari",
        webgl_gpu_renderer: "Apple GPU",
        screen_resolution: "1179x2556",
        system_lang: "en-US",
        timezone: "America/New_York",
        fingerprint_consistency: "CONSISTENT"
      },
      network_pipe: {
        ip_type: "MOBILE_5G",
        isp_name: "ISP <Test> & \"Co\"",
        asn: "AS7018",
        vpn_or_datacenter_asn: false,
        tcp_rtt_contradiction: false,
        city: "New York"
      },
      behavioral_biometrics: {
        form_fill_duration_ms: 9400,
        mouse_movement_entropy: 0.0,
        scroll_count: 0,
        typing_cadence_wpm: 0.0,
        cc_field_input_method: "TYPED_NATURAL",
        paste_detected_on_cc: false,
        active_call_detected: false
      }
    },
    in_worker_lgbm_triage: { p_fraud_score: 0.78, routing_reason: "GRAY_ZONE_VELOCITY" }
  }
};

const cpuQuarantineEvent = {
  ...vipRescueEvent,
  event_id: "evt_quar_6",
  path_taken: "QUARANTINE_CPU_BLOCK",
  cpu_offloaded: true,
  quarantine_hit: true,
  decision_slots: {
    q0: "CRITICAL",
    q1: "BLOCK_AND_LOCK",
    q2: "ATO_PROXY_KILL_CHAIN",
    q3: "HOT_GRAPH_QUARANTINE"
  },
  latency_breakdown_ms: {
    window_read_ms: 0.1,
    quarantine_lookup_ms: 0.3,
    lgbm_cpu_ms: 0.0,
    psc_hop_ms: 0.0,
    diffusion_unmask_ms: 0.0,
    total_ms: 0.4
  },
  canonical_payload: {
    ...vipRescueEvent.canonical_payload,
    in_worker_lgbm_triage: { p_fraud_score: 0.52, routing_reason: "STAGE_0_QUARANTINE_HIT" }
  }
};

const policiesStore = [
  {
    policy_id: "pol_xss",
    rule_text: "Block <script>alert(1)</script> over $100",
    action: "BLOCK_AND_LOCK",
    severity: "CRITICAL",
    propagation_ttl_ms: 0.42,
    version: 1
  }
];

function jsonResp(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => JSON.stringify(payload),
  };
}

const sandbox = {
  window: { location: { protocol: "http:" } },
  document: doc,
  setTimeout: () => 1,
  clearTimeout: () => {},
  Number,
  String,
  Boolean,
  Array,
  Object,
  Set,
  Map,
  Math,
  Date,
  JSON,
  Error,
  encodeURIComponent,
  fetch: async (url, opts = {}) => {
    fetchCalls.push({ url, method: opts.method || "GET", body: opts.body });
    if (customFetchHandler) {
      const handled = await customFetchHandler(url, opts, jsonResp);
      if (handled !== undefined) return handled;
    }
    if (shouldFailFetch) {
      throw new Error("Simulated ECONNREFUSED");
    }
    if (url.endsWith("/health")) {
      return jsonResp({ status: "ok", mode: "local_harness", model_id: "nvidia/diffusiongemma-26B-A4B-it-NVFP4", policy_version: 1 });
    }
    if (url.endsWith("/api/stream/status")) {
      return jsonResp({ running: false, eps: 20 });
    }
    if (url.includes("/api/telemetry/recent")) {
      if (mockMode === "cold") return jsonResp({ items: [] });
      if (mockMode === "quarantine") return jsonResp({ items: [cpuQuarantineEvent] });
      return jsonResp({ items: [vipRescueEvent] });
    }
    if (url.endsWith("/api/kpis")) {
      if (customKpisOverride !== null) {
        return jsonResp(customKpisOverride);
      }
      if (mockMode === "cold") {
        const kpis = {};
        for (let i = 1; i <= 11; i++) {
          kpis[String(i)] = {
            kpi_id: i, key: "k_" + i, name: "KPI " + i, pillar: "Latency",
            value: null, secondary_value: null, unit: "%", target_description: "target",
            passing: null, sample_count: 0
          };
        }
        return jsonResp({
          kpis,
          finops: { gpu_cost_saved_usd: 0, gpu_saved_pct: 0, vip_revenue_rescued_usd: 0, fraud_blocked_usd: 0, cold_routed_pct: 0 },
          total_events: 0, cpu_events: 0, gpu_events: 0, quarantine_hits: 0
        });
      }
      const kpis = {
        "1": { kpi_id: 1, value: 0.8, secondary_value: 1.4, unit: "ms", target_description: "<= 1.5", passing: true, sample_count: 5 },
        "2": { kpi_id: 2, value: 11.2, secondary_value: 14.5, unit: "ms", target_description: "<= 13.0", passing: true, sample_count: 1 },
        "3": { kpi_id: 3, value: 4.5, secondary_value: 13.9, unit: "ms", target_description: "< 20.0", passing: true, sample_count: 6 },
        "4": { kpi_id: 4, value: 0.42, unit: "ms", target_description: "< 5.0 s", passing: true, sample_count: 1 },
        "9": { kpi_id: 9, value: 50.0, unit: "%", target_description: "80-85%", passing: false, sample_count: 2 }
      };
      return jsonResp({
        kpis,
        finops: { gpu_cost_saved_usd: 1.25, gpu_saved_pct: 82.5, vip_revenue_rescued_usd: 640.0, fraud_blocked_usd: 250.0, cold_routed_pct: 90.0 },
        total_events: 10, cpu_events: 8, gpu_events: 2, quarantine_hits: 1
      });
    }
    if (url.endsWith("/api/policies") && (opts.method || "GET") === "GET") {
      return jsonResp({ policies: policiesStore, version: 1 });
    }
    if (url.endsWith("/api/policies") && opts.method === "POST") {
      const parsed = JSON.parse(opts.body);
      return jsonResp({
        policy: { policy_id: "pol_new", rule_text: parsed.rule_text, action: parsed.action || "BLOCK_AND_LOCK", severity: "HIGH", propagation_ttl_ms: 0.35, version: 2 },
        propagation_ttl_ms: 0.35,
        version: 2
      }, 201);
    }
    if (url.includes("/api/policies/") && opts.method === "DELETE") {
      return jsonResp({ deleted: true });
    }
    if (url.includes("/api/scenarios/")) {
      return jsonResp({ scenario_id: 4, events_processed: 4, decisions: [vipRescueEvent], summary: "VIP burst rescued" });
    }
    if (url.endsWith("/api/quarantine")) {
      return jsonResp({ entries: [{ device_id: "dev_99482_x" }] });
    }
    return jsonResp({});
  },
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(appCode, sandbox);

(async () => {
  const cc = sandbox.window.__fraudCommandCenter;
  assert.ok(cc, "__fraudCommandCenter exposed");

  // 1. Cold start: null KPIs must render "--" & "N/A", never "NaN%"
  await cc.refreshAll();
  const kpiGridText = doc.getElementById("kpi-grid").textContent;
  assert.ok(!kpiGridText.includes("NaN"), "Cold start KPI grid contained NaN");
  assert.ok(!kpiGridText.includes("undefined"), "Cold start KPI grid contained undefined");
  assert.ok(kpiGridText.includes("--") && kpiGridText.includes("N/A"), "Cold start KPIs must show -- and N/A");
  assert.strictEqual(doc.getElementById("kpi-grid").children.length, 11, "All 11 KPI cards rendered");

  // 2. VIP Rescue + Zero-valued biometrics + XSS escaping + KPI #9 FAIL breach flip
  mockMode = "vip";
  await cc.refreshAll();
  assert.ok(doc.getElementById("comparison-outcome-badge").textContent.includes("RESCUED"), "VIP rescue badge expected");
  assert.strictEqual(doc.getElementById("finops-vip-rescued").textContent, "$640.00");
  assert.ok(doc.getElementById("kpi-card-9").textContent.includes("FAIL"), "KPI #9 breach should show FAIL");

  const permPaneText = doc.getElementById("inspector-permutations-pane").textContent;
  assert.ok(permPaneText.includes("mouse_movement_entropy0.00"), "Zero entropy must render 0.00");
  assert.ok(permPaneText.includes("scroll_count0"), "Zero scroll_count must render 0");
  assert.ok(permPaneText.includes("typing_cadence_wpm0.0 wpm"), "Zero wpm must render 0.0 wpm");
  assert.ok(permPaneText.includes('ISP <Test> & "Co"'), "Special isp_name chars preserved in textContent");

  // Toggle to Isolated Single Event mode and back
  await doc.getElementById("toggle-isolated-view").dispatch("click");
  assert.strictEqual(doc.getElementById("inspector-isolated-pane").hidden, false);
  assert.ok(doc.getElementById("inspector-isolated-pane").textContent.includes("<script>alert(1)</script>"));
  await doc.getElementById("toggle-permutations-view").dispatch("click");
  assert.strictEqual(doc.getElementById("inspector-permutations-pane").hidden, false);

  // 3. Stage 0 CPU Quarantine / Skipped GPU indicator
  mockMode = "quarantine";
  await cc.refreshAll();
  assert.ok(doc.getElementById("comparison-outcome-badge").textContent.includes("$0 GPU"));
  assert.strictEqual(doc.getElementById("dgem-skipped-banner").hidden, false);

  // 4. COERCED_APP_SCAM + STEP_UP_3DS_BIO CAUGHT branch
  const coercedRes = cc.classifyComparisonOutcome({
    cpu_offloaded: false,
    quarantine_hit: false,
    decision_slots: { q0: "HIGH", q1: "STEP_UP_3DS_BIO", q2: "COERCED_APP_SCAM", q3: "HOT_GRAPH_WATCH" },
    canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: 0.41 } }
  });
  assert.strictEqual(coercedRes.code, "CAUGHT");
  assert.ok(coercedRes.badgeText.includes("CAUGHT"));

  // 5. Event feed row click pins selection & Resume Live restores autoFollowLatest
  mockMode = "vip";
  await cc.refreshAll();
  const feedItems = doc.getElementById("recent-events-list").children;
  assert.ok(feedItems.length > 0);
  await feedItems[0].dispatch("click");
  assert.strictEqual(cc.state.autoFollowLatest, false);
  assert.strictEqual(doc.getElementById("btn-resume-live").hidden, false);
  await doc.getElementById("btn-resume-live").dispatch("click");
  assert.strictEqual(cc.state.autoFollowLatest, true);

  // 6. Red-team scenario followup + stream controls + reset
  await doc.getElementById("btn-scenario-1-followup").dispatch("click");
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/scenarios/1/trigger?followup=true") && c.method === "POST"));
  await doc.getElementById("btn-stream-start").dispatch("click");
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/stream/start") && c.method === "POST"));
  await doc.getElementById("btn-stream-stop").dispatch("click");
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/stream/stop") && c.method === "POST"));
  await doc.getElementById("btn-reset").dispatch("click");
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/reset") && c.method === "POST"));

  // 7. Empty policy client trim() guard + valid POST + DELETE
  const callsBefore = fetchCalls.length;
  doc.getElementById("policy-rule-input").value = "   ";
  await cc.handlePolicySubmit({ preventDefault() {} });
  assert.strictEqual(fetchCalls.length, callsBefore, "Whitespace rule must not POST");
  assert.strictEqual(doc.getElementById("policy-error-banner").hidden, false);

  doc.getElementById("policy-rule-input").value = "Block DIGITAL_GIFT_CARD over $150";
  doc.getElementById("policy-action-select").value = "STEP_UP_3DS_BIO";
  await cc.handlePolicySubmit({ preventDefault() {} });
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/policies") && c.method === "POST"));
  assert.strictEqual(doc.getElementById("policy-error-banner").hidden, true);
  assert.ok(doc.getElementById("policy-ttl-badge").textContent.includes("0.35 ms"));
  await cc.deletePolicy("pol_xss");
  assert.ok(fetchCalls.some((c) => c.url.endsWith("/api/policies/pol_xss") && c.method === "DELETE"));

  // 8. Disconnect error handling updates banner and header badges
  shouldFailFetch = true;
  await cc.refreshAll();
  assert.strictEqual(doc.getElementById("connection-banner").hidden, false);
  assert.strictEqual(doc.getElementById("health-status-badge").textContent, "DISCONNECTED");
  assert.strictEqual(doc.getElementById("stream-status-badge").textContent, "RECONNECTING");
  shouldFailFetch = false;

  // 9. Regression A: Concurrent HTTP 500 on /api/kpis not clobbered by delayed 200 /health
  const healthGate = deferred();
  customFetchHandler = async (url) => {
    if (url.endsWith("/api/kpis")) {
      return jsonResp({ detail: "KPI store error" }, 500);
    }
    if (url.endsWith("/health")) {
      await healthGate.promise;
      return jsonResp({ status: "ok", mode: "local_harness", model_id: "DiffusionGemma", policy_version: 1 });
    }
    return undefined;
  };
  const refreshWith500 = cc.refreshAll();
  await new Promise((r) => setImmediate(r));
  healthGate.resolve();
  await refreshWith500;
  customFetchHandler = null;
  assert.ok(cc.state.connectionError && cc.state.connectionError.includes("500") && cc.state.connectionError.includes("/api/kpis"));
  assert.strictEqual(doc.getElementById("connection-banner").hidden, false);
  assert.ok(doc.getElementById("connection-banner").textContent.includes("500"));
  assert.strictEqual(doc.getElementById("health-status-badge").textContent, "DISCONNECTED");

  await cc.refreshAll();
  assert.strictEqual(cc.state.connectionError, null);
  assert.strictEqual(doc.getElementById("connection-banner").hidden, true);
  assert.ok(doc.getElementById("health-status-badge").textContent.startsWith("ONLINE"));

  // 10. Regression B: resetAll() clears state.kpiSnapshot even if post-reset refresh fails
  mockMode = "vip";
  await cc.refreshAll();
  assert.strictEqual(doc.getElementById("finops-vip-rescued").textContent, "$640.00");
  customFetchHandler = async (url, opts) => {
    if (url.endsWith("/api/reset") && opts.method === "POST") {
      mockMode = "cold";
      return jsonResp({ reset: true });
    }
    if (url.endsWith("/api/kpis")) {
      return jsonResp({ detail: "Post-reset unavailable" }, 500);
    }
    return undefined;
  };
  await cc.resetAll();
  customFetchHandler = null;
  assert.strictEqual(cc.state.kpiSnapshot, null);
  assert.strictEqual(doc.getElementById("finops-vip-rescued").textContent, "--");
  assert.strictEqual(doc.getElementById("finops-gpu-saved-pct").textContent, "--");
  assert.ok(doc.getElementById("kpi-card-1").textContent.includes("N/A") && doc.getElementById("kpi-card-1").textContent.includes("--"));
  assert.strictEqual(doc.getElementById("connection-banner").hidden, false);
  await cc.refreshAll();

  // 11. Regression C: triggerScenario() resetEpoch race (resolve & reject) + policySubmitting balance
  let scenarioGate = deferred();
  customFetchHandler = async (url, opts) => {
    if (url.includes("/api/scenarios/4/trigger") && opts.method === "POST") {
      return scenarioGate.promise;
    }
    if (url.endsWith("/api/reset") && opts.method === "POST") {
      mockMode = "cold";
      return jsonResp({ reset: true });
    }
    return undefined;
  };
  const pScenarioResolve = cc.triggerScenario(4, false);
  await cc.resetAll();
  scenarioGate.resolve(jsonResp({ scenario_id: 4, events_processed: 4, decisions: [vipRescueEvent], summary: "VIP burst rescued" }));
  await pScenarioResolve;
  assert.strictEqual(cc.state.lastScenarioFeedback, null);
  assert.strictEqual(doc.getElementById("scenario-feedback-banner").hidden, true);
  assert.strictEqual(cc.state.selectedEventId, null);
  assert.strictEqual(cc.state.recentEvents.length, 0);
  assert.strictEqual(cc.state.activeScenarioRequests, 0);

  scenarioGate = deferred();
  const pScenarioReject = cc.triggerScenario(4, false);
  await cc.resetAll();
  scenarioGate.reject(new Error("Scenario boom"));
  await pScenarioReject;
  customFetchHandler = null;
  assert.strictEqual(cc.state.lastScenarioFeedback, null);
  assert.strictEqual(doc.getElementById("scenario-feedback-banner").hidden, true);
  assert.strictEqual(cc.state.connectionError, null);
  assert.strictEqual(cc.state.activeScenarioRequests, 0);

  // Sibling action race: policySubmitting unlocked on resetAll without stale leak
  const policyGate = deferred();
  customFetchHandler = async (url, opts) => {
    if (url.endsWith("/api/policies") && opts.method === "POST") {
      return policyGate.promise;
    }
    return undefined;
  };
  doc.getElementById("policy-rule-input").value = "Block concurrent stale policy test";
  const pPolicy = cc.handlePolicySubmit({ preventDefault() {} });
  assert.strictEqual(cc.state.policySubmitting, true);
  await cc.resetAll();
  assert.strictEqual(cc.state.policySubmitting, false);
  policyGate.resolve(jsonResp({ version: 9, propagation_ttl_ms: 0.25 }, 201));
  await pPolicy;
  customFetchHandler = null;
  assert.strictEqual(cc.state.policySuccessMsg, null);

  // 12. Regression D: sample_count === undefined in #latency-waterfall vs #kpi-card-3 / #sla-20ms-badge
  customKpisOverride = {
    kpis: {
      "1": { kpi_id: 1, value: 0.95, secondary_value: 1.80, unit: "ms", passing: true },
      "2": { kpi_id: 2, value: 12.10, secondary_value: 16.40, unit: "ms", passing: true },
      "3": { kpi_id: 3, value: 7.20, secondary_value: 21.50, unit: "ms", passing: false },
    },
    finops: { gpu_cost_saved_usd: 1.0, gpu_saved_pct: 82.0, vip_revenue_rescued_usd: 0, fraud_blocked_usd: 0, cold_routed_pct: 90.0 },
    total_events: 5, cpu_events: 4, gpu_events: 1, quarantine_hits: 0,
  };
  await cc.refreshAll();
  assert.ok(doc.getElementById("sla-20ms-badge").textContent.includes("SLA BREACH"));
  assert.ok(doc.getElementById("kpi-card-3").textContent.includes("FAIL"));
  const wfText = doc.getElementById("latency-waterfall").textContent;
  assert.ok(wfText.includes("p50 0.95 ms / p99 1.80 ms"));
  assert.ok(wfText.includes("p50 12.10 ms / p99 16.40 ms"));
  assert.ok(wfText.includes("p95 7.20 ms / p99 21.50 ms"));
  assert.ok(!wfText.includes("-- / --"));

  customKpisOverride = {
    kpis: {
      "1": { kpi_id: 1, value: 0, secondary_value: 0, unit: "ms", passing: true, sample_count: 0 },
      "2": { kpi_id: 2, value: 0, secondary_value: 0, unit: "ms", passing: true, sample_count: 0 },
      "3": { kpi_id: 3, value: 0, secondary_value: 0, unit: "ms", passing: true, sample_count: 0 },
    },
    finops: { gpu_cost_saved_usd: 0, gpu_saved_pct: 0, vip_revenue_rescued_usd: 0, fraud_blocked_usd: 0, cold_routed_pct: 0 },
    total_events: 0, cpu_events: 0, gpu_events: 0, quarantine_hits: 0,
  };
  await cc.refreshAll();
  assert.ok(doc.getElementById("latency-waterfall").textContent.includes("-- / --"));
  assert.ok(doc.getElementById("sla-20ms-badge").textContent.includes("AWAITING EVENTS"));
  assert.ok(doc.getElementById("kpi-card-1").textContent.includes("N/A"));

  // 13. Regression E: Empty string "" / whitespace "   " KPI values render "N/A" and "--"
  customKpisOverride = {
    kpis: {
      "1": { kpi_id: 1, value: "", secondary_value: "", unit: "ms", passing: true, sample_count: 3 },
      "4": { kpi_id: 4, value: "", unit: "ms", passing: true, sample_count: 1 },
      "5": { kpi_id: 5, value: "   ", unit: "%", passing: true, sample_count: 3 },
    },
    finops: { gpu_cost_saved_usd: 0, gpu_saved_pct: 0, vip_revenue_rescued_usd: 0, fraud_blocked_usd: 0, cold_routed_pct: 0 },
    total_events: 3, cpu_events: 2, gpu_events: 1, quarantine_hits: 0,
  };
  await cc.refreshAll();
  customKpisOverride = null;
  for (const cardId of ["kpi-card-1", "kpi-card-4", "kpi-card-5"]) {
    const txt = doc.getElementById(cardId).textContent;
    assert.ok(txt.includes("N/A") && txt.includes("--"), `${cardId} must render N/A and --, got ${txt}`);
    assert.ok(!txt.includes("0.00 ms") && !txt.includes("0.0%") && !txt.includes("PASS"), `${cardId} coerced empty string: ${txt}`);
  }
  assert.strictEqual(
    cc.formatKpiValue({ value: 1.0, secondary_value: "", sample_count: 3 }, cc.KPI_CATALOG[0]).secondary,
    ""
  );
  assert.ok(
    cc.classifyComparisonOutcome({
      cpu_offloaded: false,
      quarantine_hit: false,
      decision_slots: { q1: "BLOCK_AND_LOCK" },
      canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: "" } },
    }).naiveActionText.includes("--")
  );

  // Strict real-HTML-ID invariant: zero missing DOM ID lookups
  assert.deepStrictEqual([...doc.missingLookups], [], "Unexpected missing DOM ID lookups");
  console.log("NODE_VM_SMOKE_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [node, str(harness_js), str(SRC_JS), str(html_ids_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "NODE_VM_SMOKE_OK" in proc.stdout


def test_starlette_static_serving_and_xss_non_reflection() -> None:
    """Verify static asset serving over HTTP TestClient without external network calls."""
    async def serve_root(_request):
        return FileResponse(DIST_HTML, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    async def serve_css(_request):
        return FileResponse(SRC_CSS, media_type="text/css; charset=utf-8")

    async def serve_js(_request):
        return FileResponse(SRC_JS, media_type="application/javascript; charset=utf-8")

    static_app = Starlette(
        routes=[
            Route("/", serve_root),
            Route("/static/styles.css", serve_css),
            Route("/static/app.js", serve_js),
            Route("/assets/app.js", serve_js),
        ]
    )
    with TestClient(static_app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "text/html" in r_root.headers.get("content-type", "")
        assert r_root.headers.get("cache-control") == "no-store"
        assert "<script>alert(1)</script>" not in r_root.text

        r_css = client.get("/static/styles.css")
        assert r_css.status_code == 200 and len(r_css.text) > 100

        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200 and len(r_js.text) > 200

        r_assets = client.get("/assets/app.js")
        assert r_assets.status_code == 200 and r_assets.text == r_js.text


def test_optional_backend_and_monitoring_app_serving_and_xss() -> None:
    """When M3 backend.main & monitoring_app.app exist, verify live FastAPI serving & XSS protection."""
    if (
        importlib.util.find_spec("backend.main") is None
        or importlib.util.find_spec("monitoring_app.app") is None
    ):
        pytest.skip("backend.main / monitoring_app.app not yet present (M3 pending)")

    from backend.main import app as backend_app
    from monitoring_app.app import app as mon_app

    assert mon_app is not None
    with TestClient(backend_app) as client:
        client.post("/api/stream/stop")
        client.post("/api/reset")
        assert client.get("/").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        client.post(
            "/api/policies",
            json={"rule_text": "Block <script>alert(1)</script> over $50"},
        )
        assert "<script>alert(1)</script>" not in client.get("/").text
        client.post("/api/reset")
