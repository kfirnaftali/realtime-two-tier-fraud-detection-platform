(() => {
  "use strict";

  const API_BASE =
    typeof window !== "undefined" &&
    window.location &&
    window.location.protocol === "file:"
      ? "http://127.0.0.1:8000"
      : "";

  const KPI_CATALOG = [
    {
      kpi_id: 1,
      key: "cpu_fast_path_latency_ms",
      pillar: "Latency & SLA",
      name: "CPU Fast-Path Latency",
      target_description: "p50 <= 1.5 ms, p99 <= 2.5 ms",
      formatType: "latency_pair",
      p1Label: "p50",
      p2Label: "p99",
      isWarn: (m) => Number(m.value) > 1.2 || (!isMissingValue(m.secondary_value) && Number(m.secondary_value) > 2.0),
    },
    {
      kpi_id: 2,
      key: "gpu_smart_path_latency_ms",
      pillar: "Latency & SLA",
      name: "GPU Smart-Path Latency",
      target_description: "p50 <= 13.0 ms, p99 <= 18.5 ms",
      formatType: "latency_pair",
      p1Label: "p50",
      p2Label: "p99",
      isWarn: (m) => Number(m.value) > 11.0 || (!isMissingValue(m.secondary_value) && Number(m.secondary_value) > 16.0),
    },
    {
      kpi_id: 3,
      key: "blended_pipeline_sla_ms",
      pillar: "Latency & SLA",
      name: "Blended End-to-End Pipeline SLA",
      target_description: "p95 <= 6.0 ms, p99 < 20.0 ms",
      formatType: "latency_pair",
      p1Label: "p95",
      p2Label: "p99",
      isWarn: (m) => Number(m.value) > 5.0 || (!isMissingValue(m.secondary_value) && Number(m.secondary_value) >= 17.0),
    },
    {
      kpi_id: 4,
      key: "zero_day_policy_ttl",
      pillar: "Latency & SLA",
      name: "Zero-Day Policy Deployment TTL",
      target_description: "< 5.0 seconds",
      formatType: "ttl",
      isWarn: (m) => {
        const isMs = String(m.unit || "").toLowerCase().includes("ms");
        return isMs ? m.value >= 3500 : m.value >= 3.5;
      },
    },
    {
      kpi_id: 5,
      key: "fraud_detection_rate_pct",
      pillar: "Fraud Efficacy",
      name: "Fraud Detection Rate (Value Recall)",
      target_description: ">= 96.5%",
      formatType: "pct1",
      isWarn: (m) => m.value >= 96.5 && m.value < 97.5,
    },
    {
      kpi_id: 6,
      key: "false_positive_rate_pct",
      pillar: "Fraud Efficacy",
      name: "False Positive Rate (Insult Rate)",
      target_description: "<= 0.40%",
      formatType: "pct2",
      isWarn: (m) => m.value > 0.25 && m.value <= 0.4,
    },
    {
      kpi_id: 7,
      key: "vip_rescue_rate_pct",
      pillar: "Fraud Efficacy",
      name: "VIP High-Velocity Rescue Rate",
      target_description: "100% Demo (>= 95.0% Prod)",
      formatType: "pct1",
      isWarn: (m) => m.value >= 95.0 && m.value < 100.0,
    },
    {
      kpi_id: 8,
      key: "first_timer_precision_pct",
      pillar: "Fraud Efficacy",
      name: "First-Timer Cold-Start Precision",
      target_description: ">= 94.0%",
      formatType: "pct1",
      isWarn: (m) => m.value >= 94.0 && m.value < 96.0,
    },
    {
      kpi_id: 9,
      key: "cpu_offload_ratio_pct",
      pillar: "Infra & FinOps",
      name: "CPU Fast-Path Offload (GPU Saved)",
      target_description: "80.0% - 85.0%",
      formatType: "pct1",
      isWarn: (m) => (m.value >= 80.0 && m.value <= 80.8) || (m.value >= 84.2 && m.value <= 85.0),
    },
    {
      kpi_id: 10,
      key: "repeat_quarantine_shielding_pct",
      pillar: "Infra & FinOps",
      name: "Repeat-Attack Quarantine Shielding",
      target_description: "100% after Txn #1",
      formatType: "pct1",
      isWarn: (m) => m.value >= 98.0 && m.value < 100.0,
    },
    {
      kpi_id: 11,
      key: "hot_graph_memory_efficiency_pct",
      pillar: "Infra & FinOps",
      name: "Hot-Graph Memory Efficiency (q3)",
      target_description: "88.0% - 92.0% Cold Routed",
      formatType: "pct1",
      isWarn: (m) => (m.value >= 88.0 && m.value <= 88.6) || (m.value >= 91.4 && m.value <= 92.0),
    },
  ];

  const POLICY_PRESETS = [
    {
      label: "Gift Card + Proxy/DC > $150",
      rule_text:
        "Block all DIGITAL_GIFT_CARD transactions over $150 from DATACENTER_ASN or RESIDENTIAL_ISP_ROTATING_PROXY",
      action: "",
    },
    {
      label: "Active Call + CC Paste Coercion",
      rule_text:
        "Step up transactions with active_call_detected and paste_detected_on_cc",
      action: "STEP_UP_3DS_BIO",
    },
    {
      label: "First-Timer Fast Bot (<250ms, 0 entropy)",
      rule_text:
        "Block first-time devices with form_fill_duration_ms < 250 and mouse_movement_entropy == 0",
      action: "BLOCK_AND_LOCK",
    },
    {
      label: "Electronics > $500 over Tor/VPN",
      rule_text:
        "Manual review ELECTRONICS over $500 from TOR_EXIT or VPN_TUNNEL",
      action: "MANUAL_REVIEW",
    },
  ];

  const state = {
    health: null,
    streamRunning: false,
    streamEps: 20,
    connectionError: null,
    lastSyncEpochMs: 0,

    recentEvents: [],
    selectedEventId: null,
    autoFollowLatest: true,
    inspectorMode: "permutations", // "permutations" (5-min + 3-pillar) | "isolated"

    kpiSnapshot: null,
    policies: [],
    policyVersion: 0,
    lastPropagationTtlMs: null,
    policySubmitting: false,
    policyError: null,
    policySuccessMsg: null,

    quarantineEntries: [],
    quarantineDeviceIds: new Set(),
    activeScenarioRequests: 0,
    lastScenarioFeedback: null,

    pollTimerId: null,
    pollInFlight: false,
    resetEpoch: 0,
  };

  // -------------------------------------------------------------------------
  // Safe DOM & Formatting Helpers (Strict zero-innerHTML policy)
  // -------------------------------------------------------------------------

  function $(id) {
    return typeof document !== "undefined" ? document.getElementById(id) : null;
  }

  function createEl(tag, opts = {}, children = []) {
    const node = document.createElement(tag);
    if (opts.className) node.className = opts.className;
    if (opts.id) node.id = opts.id;
    if (opts.text !== undefined && opts.text !== null) {
      node.textContent = String(opts.text);
    }
    if (opts.attrs) {
      for (const [k, v] of Object.entries(opts.attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const child of children) {
      if (child !== null && child !== undefined) {
        node.appendChild(
          typeof child === "string" ? document.createTextNode(child) : child
        );
      }
    }
    return node;
  }

  function isMissingValue(val) {
    if (val === null || val === undefined || typeof val === "boolean") {
      return true;
    }
    if (typeof val === "string" && val.trim() === "") {
      return true;
    }
    return !Number.isFinite(Number(val));
  }

  function formatNumber(val, decimals = 2, suffix = "") {
    if (isMissingValue(val)) return "--";
    return `${Number(val).toFixed(decimals)}${suffix}`;
  }

  function formatInt(val, suffix = "") {
    if (isMissingValue(val)) return "--";
    return `${Math.round(Number(val))}${suffix}`;
  }

  function formatUsd(val) {
    if (isMissingValue(val)) return "--";
    return `$${Number(val).toFixed(2)}`;
  }

  function formatPct(val, decimals = 1) {
    if (isMissingValue(val)) return "--";
    return `${Number(val).toFixed(decimals)}%`;
  }

  function formatMs(val) {
    if (isMissingValue(val)) return "--";
    return `${Number(val).toFixed(2)} ms`;
  }

  function getPermField(perms, primaryKey, aliasKey) {
    if (!perms || typeof perms !== "object") return undefined;
    if (Object.prototype.hasOwnProperty.call(perms, primaryKey)) {
      return perms[primaryKey];
    }
    if (aliasKey && Object.prototype.hasOwnProperty.call(perms, aliasKey)) {
      return perms[aliasKey];
    }
    return undefined;
  }

  function getBioField(bio, primaryKey, aliasKey) {
    if (!bio || typeof bio !== "object") return undefined;
    if (Object.prototype.hasOwnProperty.call(bio, primaryKey)) {
      return bio[primaryKey];
    }
    if (aliasKey && Object.prototype.hasOwnProperty.call(bio, aliasKey)) {
      return bio[aliasKey];
    }
    return undefined;
  }

  function getSelectedEvent() {
    if (!Array.isArray(state.recentEvents) || state.recentEvents.length === 0) {
      return null;
    }
    if (state.selectedEventId) {
      const found = state.recentEvents.find(
        (ev) => ev && ev.event_id === state.selectedEventId
      );
      if (found) return found;
    }
    return state.recentEvents[0] || null;
  }

  function pillClassForSeverity(q0) {
    const v = String(q0 || "").toUpperCase();
    if (v === "CRITICAL") return "pill pill-critical";
    if (v === "HIGH") return "pill pill-high";
    if (v === "MEDIUM") return "pill pill-medium";
    if (v === "LOW") return "pill pill-low";
    return "pill";
  }

  function pillClassForAction(q1) {
    const v = String(q1 || "").toUpperCase();
    if (v === "APPROVE") return "pill pill-approve";
    if (v === "STEP_UP_3DS_BIO") return "pill pill-step-up";
    if (v === "MANUAL_REVIEW") return "pill pill-manual";
    if (v === "BLOCK_AND_LOCK") return "pill pill-block";
    return "pill";
  }

  function pillClassForRouting(q3) {
    const v = String(q3 || "").toUpperCase();
    if (v === "HOT_GRAPH_QUARANTINE") return "pill pill-danger";
    if (v === "HOT_GRAPH_WATCH") return "pill pill-warn";
    if (v === "COLD_DISPUTE_ARCHIVE") return "pill pill-info";
    return "pill";
  }

  function pillClassForTaxonomy(q2) {
    const v = String(q2 || "").toUpperCase();
    if (
      v === "ATO_PROXY_KILL_CHAIN" ||
      v === "BIN_TESTING_RING" ||
      v === "FIRST_TIMER_STEALTH_BOT"
    ) {
      return "pill pill-danger";
    }
    if (v === "COERCED_APP_SCAM") {
      return "pill pill-warn";
    }
    if (
      v === "CLEAN_RETURNING" ||
      v === "CLEAN_VIP_BURST" ||
      v === "CLEAN_FIRST_TIMER"
    ) {
      return "pill pill-ok";
    }
    return "pill pill-gpu";
  }

  function pillClassForPath(pathTaken) {
    const v = String(pathTaken || "").toUpperCase();
    if (v === "QUARANTINE_CPU_BLOCK") return "pill pill-danger";
    if (v === "LGBM_CPU_CLEAN") return "pill pill-cpu";
    if (v === "LGBM_CPU_BOT") return "pill pill-danger";
    if (v === "DIFFUSION_GEMMA_SMART_PATH") return "pill pill-gpu";
    return "pill";
  }

  function shortPathLabel(pathTaken) {
    const v = String(pathTaken || "").toUpperCase();
    if (v === "QUARANTINE_CPU_BLOCK") return "QUARANTINE CPU";
    if (v === "LGBM_CPU_CLEAN") return "CPU CLEAN";
    if (v === "LGBM_CPU_BOT") return "CPU BOT";
    if (v === "DIFFUSION_GEMMA_SMART_PATH") return "GPU SMART-PATH";
    return v || "--";
  }

  // -------------------------------------------------------------------------
  // Classification & KPI Evaluation Logic
  // -------------------------------------------------------------------------

  function classifyComparisonOutcome(event) {
    const triage =
      (event &&
        event.canonical_payload &&
        event.canonical_payload.in_worker_lgbm_triage) ||
      {};
    const slots = (event && event.decision_slots) || {};
    const hasScore = !isMissingValue(triage.p_fraud_score);
    const pFraud = hasScore ? Number(triage.p_fraud_score) : NaN;
    const cpuOffloaded = Boolean(event && event.cpu_offloaded);
    const quarantineHit = Boolean(event && event.quarantine_hit);
    const q1 = String(slots.q1 || "");

    if (quarantineHit) {
      return {
        code: "QUARANTINE_CPU_BLOCK",
        badgeText: "CPU OFFLOADED ($0 GPU) — STAGE 0 QUARANTINE BLOCK",
        badgeClass: "pill pill-danger",
        naiveActionText: "Stage 0 Quarantine Hit (LightGBM Bypassed -> BLOCK_AND_LOCK)",
        skippedGpu: true,
      };
    }

    if (cpuOffloaded) {
      const naiveText =
        hasScore && pFraud > 0.95
          ? `Obvious Bot (p_fraud ${pFraud.toFixed(3)} > 0.95 -> BLOCK_AND_LOCK)`
          : `Routine Returning Clean (p_fraud ${hasScore ? pFraud.toFixed(3) : "--"} < 0.05 -> APPROVE)`;
      return {
        code: "CPU_FAST_PATH",
        badgeText: "CPU OFFLOADED ($0 GPU) — FAST-PATH CONFIRMED",
        badgeClass: "pill pill-cpu",
        naiveActionText: naiveText,
        skippedGpu: true,
      };
    }

    if (hasScore && pFraud > 0.65 && q1 === "APPROVE") {
      return {
        code: "RESCUED",
        badgeText: "RESCUED — VIP False Positive Overridden to APPROVE",
        badgeClass: "pill pill-ok",
        naiveActionText: `NAIVE FALSE DECLINE (p_fraud ${pFraud.toFixed(3)} > 0.65)`,
        skippedGpu: false,
      };
    }

    if ((!hasScore || pFraud <= 0.65) && q1 !== "APPROVE") {
      return {
        code: "CAUGHT",
        badgeText: "CAUGHT — Smart-Path Semantic / Zero-Day Catch",
        badgeClass: q1 === "BLOCK_AND_LOCK" ? "pill pill-danger" : "pill pill-warn",
        naiveActionText: `GRAY ZONE / BLIND SPOT (p_fraud ${hasScore ? pFraud.toFixed(3) : "--"} <= 0.65)`,
        skippedGpu: false,
      };
    }

    return {
      code: "CONFIRMED",
      badgeText:
        q1 === "APPROVE"
          ? "CONFIRMED — Frictionless Smart-Path APPROVE"
          : "CONFIRMED — Smart-Path Escalation",
      badgeClass: q1 === "APPROVE" ? "pill pill-ok" : "pill pill-warn",
      naiveActionText: `Smart-Path Triage (p_fraud ${hasScore ? pFraud.toFixed(3) : "--"})`,
      skippedGpu: false,
    };
  }

  function computeKpiStatus(metric, def) {
    if (!metric || isMissingValue(metric.value) || metric.sample_count === 0) {
      return { status: "pending", label: "N/A", pillClass: "pill pill-pending" };
    }
    if (metric.passing === false) {
      return { status: "fail", label: "FAIL", pillClass: "pill pill-fail" };
    }
    if (def && typeof def.isWarn === "function" && def.isWarn(metric)) {
      return { status: "warn", label: "WARN", pillClass: "pill pill-warn" };
    }
    return { status: "pass", label: "PASS", pillClass: "pill pill-pass" };
  }

  function formatKpi4Value(metric) {
    if (!metric || isMissingValue(metric.value) || metric.sample_count === 0) {
      return "--";
    }
    const v = Number(metric.value);
    const isMs = String(metric.unit || "").toLowerCase().includes("ms");
    if (isMs) {
      return `${v.toFixed(2)} ms (${(v / 1000).toFixed(3)} s)`;
    }
    return `${v.toFixed(3)} s`;
  }

  function formatKpiValue(metric, def) {
    if (!metric || isMissingValue(metric.value) || metric.sample_count === 0) {
      return { primary: "--", secondary: "" };
    }
    const v = Number(metric.value);
    const sec = !isMissingValue(metric.secondary_value)
      ? Number(metric.secondary_value)
      : null;

    if (def.formatType === "latency_pair") {
      return {
        primary: `${def.p1Label}: ${v.toFixed(2)} ms`,
        secondary: sec !== null ? `${def.p2Label}: ${sec.toFixed(2)} ms` : "",
      };
    }
    if (def.formatType === "ttl") {
      return { primary: formatKpi4Value(metric), secondary: "" };
    }
    if (def.formatType === "pct2") {
      return { primary: `${v.toFixed(2)}%`, secondary: "" };
    }
    return { primary: `${v.toFixed(1)}%`, secondary: "" };
  }

  // -------------------------------------------------------------------------
  // Network & Concurrency Layer
  // -------------------------------------------------------------------------

  function isTransportOrServerError(err) {
    if (!err) return false;
    if (err.isNetworkError) return true;
    return typeof err.status === "number" && err.status >= 500;
  }

  function formatConnectionError(err, fallbackPath = "") {
    const path = (err && err.path) || fallbackPath;
    if (err && typeof err.status === "number" && err.status >= 500) {
      return `Backend error HTTP ${err.status}${path ? ` on ${path}` : ""}.`;
    }
    if (err && err.message && !err.status) {
      return `Backend unreachable (${err.message}). Retrying...`;
    }
    if (err && typeof err.status === "number") {
      return extractErrorDetail(err);
    }
    return "Backend unreachable. Retrying...";
  }

  async function apiFetch(path, options = {}) {
    const url = `${API_BASE}${path}`;
    let res;
    try {
      res = await fetch(url, {
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {}),
        },
        ...options,
      });
    } catch (err) {
      if (err && typeof err === "object") {
        err.isNetworkError = true;
        err.path = path;
      }
      throw err;
    }

    let data = null;
    try {
      const text = await res.text();
      data = text ? JSON.parse(text) : null;
    } catch (_parseErr) {
      data = null;
    }

    if (!res.ok) {
      const err = new Error(`HTTP ${res.status}`);
      err.status = res.status;
      err.data = data;
      err.path = path;
      throw err;
    }
    return data;
  }

  function extractErrorDetail(err) {
    if (!err) return "Request failed.";
    const data = err.data;
    if (data && typeof data === "object") {
      const detail = data.detail;
      if (typeof detail === "string" && detail.trim()) {
        return detail;
      }
      if (Array.isArray(detail) && detail.length > 0) {
        return detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object") {
              const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
              const msg = item.msg || JSON.stringify(item);
              return loc ? `${loc}: ${msg}` : msg;
            }
            return String(item);
          })
          .join("; ");
      }
    }
    return err.message || "Request failed.";
  }

  let activeRefreshPromise = null;
  let queuedRefresh = false;

  async function _executeRefreshOnce() {
    const myEpoch = state.resetEpoch;
    let optionalCycleError = null;
    const catchOptional = (err) => {
      if (!optionalCycleError && isTransportOrServerError(err)) {
        optionalCycleError = err;
      }
      return null;
    };

    try {
      const [healthRes, streamRes, recentRes, kpisRes, policiesRes, quarantineRes] =
        await Promise.all([
          apiFetch("/health").catch(catchOptional),
          apiFetch("/api/stream/status").catch(catchOptional),
          apiFetch("/api/telemetry/recent?limit=50"),
          apiFetch("/api/kpis"),
          apiFetch("/api/policies").catch(catchOptional),
          apiFetch("/api/quarantine").catch(catchOptional),
        ]);

      if (myEpoch !== state.resetEpoch) {
        return;
      }

      if (healthRes) state.health = healthRes;
      if (streamRes && typeof streamRes === "object") {
        state.streamRunning = Boolean(streamRes.running);
        if (
          streamRes.eps !== undefined &&
          streamRes.eps !== null &&
          Number.isFinite(Number(streamRes.eps))
        ) {
          state.streamEps = Number(streamRes.eps);
        }
      }

      const items =
        recentRes && Array.isArray(recentRes.items)
          ? recentRes.items
          : Array.isArray(recentRes)
          ? recentRes
          : [];
      state.recentEvents = items;

      if (items.length === 0) {
        state.selectedEventId = null;
      } else if (
        state.autoFollowLatest ||
        !items.some((it) => it && it.event_id === state.selectedEventId)
      ) {
        state.selectedEventId = items[0].event_id;
      }

      if (kpisRes) {
        state.kpiSnapshot = kpisRes;
      }

      if (policiesRes) {
        const list = Array.isArray(policiesRes)
          ? policiesRes
          : Array.isArray(policiesRes.policies)
          ? policiesRes.policies
          : [];
        state.policies = list;
        if (
          !Array.isArray(policiesRes) &&
          Number.isFinite(Number(policiesRes.version))
        ) {
          state.policyVersion = Number(policiesRes.version);
        } else if (healthRes && Number.isFinite(Number(healthRes.policy_version))) {
          state.policyVersion = Number(healthRes.policy_version);
        }
      }

      if (quarantineRes) {
        const qList = Array.isArray(quarantineRes)
          ? quarantineRes
          : Array.isArray(quarantineRes.entries)
          ? quarantineRes.entries
          : Array.isArray(quarantineRes.items)
          ? quarantineRes.items
          : [];
        state.quarantineEntries = qList;
        state.quarantineDeviceIds = new Set(
          qList.map((e) => (e && e.device_id ? e.device_id : String(e)))
        );
      }

      state.connectionError = optionalCycleError
        ? formatConnectionError(optionalCycleError)
        : null;
      state.lastSyncEpochMs = Date.now();
      renderAll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.connectionError = formatConnectionError(err);
      renderConnectionBanner();
      renderHeader();
    }
  }

  async function refreshAll() {
    if (activeRefreshPromise) {
      queuedRefresh = true;
      return activeRefreshPromise;
    }
    state.pollInFlight = true;
    activeRefreshPromise = (async () => {
      try {
        do {
          queuedRefresh = false;
          await _executeRefreshOnce();
        } while (queuedRefresh);
      } finally {
        state.pollInFlight = false;
        activeRefreshPromise = null;
      }
    })();
    return activeRefreshPromise;
  }

  function scheduleNextPoll() {
    if (state.pollTimerId !== null) {
      clearTimeout(state.pollTimerId);
    }
    const delayMs = state.streamRunning ? 750 : 4000;
    state.pollTimerId = setTimeout(async () => {
      await refreshAll();
      scheduleNextPoll();
    }, delayMs);
  }

  // -------------------------------------------------------------------------
  // Renderers (100% safe DOM node creation)
  // -------------------------------------------------------------------------

  function renderConnectionBanner() {
    const banner = $("connection-banner");
    if (!banner) return;
    if (state.connectionError) {
      banner.textContent = state.connectionError;
      banner.hidden = false;
    } else {
      banner.textContent = "";
      banner.hidden = true;
    }
  }

  function renderHeader() {
    const healthBadge = $("health-status-badge");
    if (healthBadge) {
      if (state.connectionError) {
        healthBadge.textContent = "DISCONNECTED";
        healthBadge.className = "pill pill-danger";
      } else if (state.health) {
        const mode = state.health.mode || "local";
        const model = state.health.model_id || "DiffusionGemma";
        healthBadge.textContent = `ONLINE · ${mode} · ${model}`;
        healthBadge.className = "pill pill-ok";
      } else {
        healthBadge.textContent = "CONNECTING...";
        healthBadge.className = "pill pill-pending";
      }
    }

    const streamBadge = $("stream-status-badge");
    if (streamBadge) {
      if (state.connectionError) {
        streamBadge.textContent = "RECONNECTING";
        streamBadge.className = "pill pill-warn";
      } else if (state.streamRunning) {
        streamBadge.textContent = `LIVE STREAM (${state.streamEps} EPS)`;
        streamBadge.className = "pill pill-ok";
      } else {
        streamBadge.textContent = "STREAM STOPPED";
        streamBadge.className = "pill pill-pending";
      }
    }

    const qBadge = $("quarantine-count-badge");
    if (qBadge) {
      qBadge.textContent = `Quarantined Devices: ${state.quarantineEntries.length}`;
    }
  }

  function renderScenarioControls() {
    const buttons = [
      "btn-scenario-1",
      "btn-scenario-1-followup",
      "btn-scenario-2",
      "btn-scenario-3",
      "btn-scenario-4",
      "btn-scenario-5",
    ];
    for (const id of buttons) {
      const btn = $(id);
      if (btn) {
        btn.setAttribute("aria-busy", state.activeScenarioRequests > 0 ? "true" : "false");
      }
    }

    const fb = $("scenario-feedback-banner");
    if (fb) {
      if (state.lastScenarioFeedback) {
        fb.textContent = state.lastScenarioFeedback;
        fb.hidden = false;
      } else {
        fb.textContent = "";
        fb.hidden = true;
      }
    }
  }

  function renderEventFeed() {
    const listEl = $("recent-events-list");
    const followPill = $("feed-follow-pill");
    const resumeBtn = $("btn-resume-live");

    if (followPill) {
      if (state.autoFollowLatest) {
        followPill.textContent = "Auto-Following Latest";
        followPill.className = "pill pill-ok";
      } else {
        followPill.textContent = `Pinned: ${state.selectedEventId || "--"}`;
        followPill.className = "pill pill-warn";
      }
    }
    if (resumeBtn) {
      resumeBtn.hidden = state.autoFollowLatest;
    }

    if (!listEl) return;
    if (!state.recentEvents || state.recentEvents.length === 0) {
      listEl.replaceChildren(
        createEl("div", {
          className: "empty-state",
          text: "No telemetry events yet. Start the Live Stream or click a Red-Team Scenario above.",
        })
      );
      return;
    }

    const nodes = state.recentEvents.map((ev) => {
      const isSelected = ev.event_id === state.selectedEventId;
      const slots = ev.decision_slots || {};
      const payload = ev.canonical_payload || {};
      const txn = payload.transaction || {};
      const triage = payload.in_worker_lgbm_triage || {};
      const latency = ev.latency_breakdown_ms || {};
      const matched = Array.isArray(ev.matched_policy_ids)
        ? ev.matched_policy_ids
        : [];

      const topRow = createEl("div", { className: "feed-item-row" }, [
        createEl("span", {
          className: "feed-item-id",
          text: `${ev.quarantine_hit ? "[SHIELD] " : ""}${ev.event_id}`,
        }),
        createEl("span", {
          className: pillClassForPath(ev.path_taken),
          text: shortPathLabel(ev.path_taken),
        }),
      ]);

      const midRow = createEl("div", { className: "feed-item-row" }, [
        createEl("span", {
          className: "feed-item-meta mono",
          text: `${ev.device_id} · ${formatUsd(txn.amount_usd)} · ${txn.category || "--"}`,
        }),
        createEl("span", {
          className: "feed-item-meta mono",
          text: formatMs(latency.total_ms),
        }),
      ]);

      const badges = [
        createEl("span", {
          className: "pill",
          text: `LGBM ${formatNumber(triage.p_fraud_score, 2)}`,
        }),
        createEl("span", {
          className: pillClassForAction(slots.q1),
          text: slots.q1 || "--",
        }),
        createEl("span", {
          className: "pill",
          text: slots.q2 || "--",
        }),
      ];

      if (matched.length > 0) {
        badges.push(
          createEl("span", {
            className: "pill pill-info",
            text: `Policy x${matched.length}`,
          })
        );
      }

      const btn = createEl(
        "button",
        {
          className: `feed-item${isSelected ? " is-selected" : ""}`,
          attrs: {
            type: "button",
            "data-event-id": ev.event_id,
            "aria-selected": isSelected ? "true" : "false",
          },
        },
        [topRow, midRow, createEl("div", { className: "feed-item-row" }, badges)]
      );

      btn.addEventListener("click", () => {
        state.autoFollowLatest = false;
        state.selectedEventId = ev.event_id;
        renderEventFeed();
        renderComparisonCard();
        renderInspector();
      });

      return btn;
    });

    listEl.replaceChildren(...nodes);
  }

  function renderComparisonCard() {
    const emptyEl = $("comparison-empty-state");
    const contentEl = $("comparison-content");
    const outcomeBadge = $("comparison-outcome-badge");
    const scoreEl = $("lgbm-score-value");
    const naiveEl = $("lgbm-naive-action");
    const reasonEl = $("lgbm-routing-reason");
    const gaugeFill = $("lgbm-gauge-fill");
    const gpuPane = $("comparison-gpu-pane");
    const skippedBanner = $("dgem-skipped-banner");
    const q0El = $("dgem-slot-q0");
    const q1El = $("dgem-slot-q1");
    const q2El = $("dgem-slot-q2");
    const q3El = $("dgem-slot-q3");
    const policyTagsEl = $("comparison-policy-tags");
    const reasoningEl = $("comparison-reasoning-summary");
    const latencySplitEl = $("comparison-latency-split");

    const ev = getSelectedEvent();
    if (!ev) {
      if (emptyEl) emptyEl.hidden = false;
      if (contentEl) contentEl.hidden = true;
      if (outcomeBadge) {
        outcomeBadge.textContent = "AWAITING EVENT";
        outcomeBadge.className = "pill pill-pending";
      }
      return;
    }

    if (emptyEl) emptyEl.hidden = true;
    if (contentEl) contentEl.hidden = false;

    const outcome = classifyComparisonOutcome(ev);
    const payload = ev.canonical_payload || {};
    const triage = payload.in_worker_lgbm_triage || {};
    const slots = ev.decision_slots || {};
    const latency = ev.latency_breakdown_ms || {};
    const matched = Array.isArray(ev.matched_policy_ids)
      ? ev.matched_policy_ids
      : [];

    if (outcomeBadge) {
      outcomeBadge.textContent = outcome.badgeText;
      outcomeBadge.className = outcome.badgeClass;
    }

    const hasScore = !isMissingValue(triage.p_fraud_score);
    const pFraud = hasScore ? Number(triage.p_fraud_score) : NaN;
    if (scoreEl) {
      scoreEl.textContent = hasScore ? pFraud.toFixed(3) : "--";
    }
    if (gaugeFill) {
      const pct = hasScore
        ? Math.max(0, Math.min(100, pFraud * 100))
        : 0;
      gaugeFill.style.width = `${pct.toFixed(1)}%`;
    }
    if (naiveEl) {
      naiveEl.textContent = outcome.naiveActionText;
    }
    if (reasonEl) {
      reasonEl.textContent = `routing_reason: ${triage.routing_reason || "--"}`;
    }

    if (gpuPane) {
      gpuPane.className = `compare-pane compare-pane-gpu${
        outcome.skippedGpu ? " is-skipped" : ""
      }`;
    }
    if (skippedBanner) {
      skippedBanner.hidden = !outcome.skippedGpu;
    }

    if (q0El) {
      q0El.textContent = slots.q0 || "--";
      q0El.className = pillClassForSeverity(slots.q0);
    }
    if (q1El) {
      q1El.textContent = slots.q1 || "--";
      q1El.className = pillClassForAction(slots.q1);
    }
    if (q2El) {
      q2El.textContent = slots.q2 || "--";
      q2El.className = pillClassForTaxonomy(slots.q2);
    }
    if (q3El) {
      q3El.textContent = slots.q3 || "--";
      q3El.className = pillClassForRouting(slots.q3);
    }

    if (policyTagsEl) {
      const tagNodes = [
        createEl("span", {
          className: "pill",
          text: `Policy v${ev.policy_version_applied ?? 0}`,
        }),
      ];
      for (const pid of matched) {
        tagNodes.push(
          createEl("span", { className: "pill pill-info", text: `Matched: ${pid}` })
        );
      }
      policyTagsEl.replaceChildren(...tagNodes);
    }

    if (reasoningEl) {
      reasoningEl.textContent =
        ev.reasoning_summary || "No additional reasoning summary emitted.";
    }

    if (latencySplitEl) {
      const toOptNum = (x) => (!isMissingValue(x) ? Number(x) : null);
      const wMs = toOptNum(latency.window_read_ms);
      const qMs = toOptNum(latency.quarantine_lookup_ms);
      const lMs = toOptNum(latency.lgbm_cpu_ms);
      const pMs = toOptNum(latency.psc_hop_ms);
      const dMs = toOptNum(latency.diffusion_unmask_ms);
      const tMs = toOptNum(latency.total_ms);

      const scaleDenom = tMs !== null && tMs > 20 ? tMs : 20.0;
      const pctOf = (v) =>
        v !== null && v > 0
          ? `${Math.min(100, (v / scaleDenom) * 100).toFixed(2)}%`
          : "0%";

      const track = createEl("div", { className: "waterfall-track" }, [
        createEl("div", {
          className: "wf-seg wf-seg-window",
          attrs: { style: `width:${pctOf(wMs)}` },
        }),
        createEl("div", {
          className: "wf-seg wf-seg-quarantine",
          attrs: { style: `width:${pctOf(qMs)}` },
        }),
        createEl("div", {
          className: "wf-seg wf-seg-lgbm",
          attrs: { style: `width:${pctOf(lMs)}` },
        }),
        createEl("div", {
          className: "wf-seg wf-seg-psc",
          attrs: { style: `width:${pctOf(pMs)}` },
        }),
        createEl("div", {
          className: "wf-seg wf-seg-diffusion",
          attrs: { style: `width:${pctOf(dMs)}` },
        }),
      ]);

      const slaPass = tMs !== null && tMs < 20.0;
      const chips = createEl("div", { className: "latency-pills-grid" }, [
        createEl("span", {
          className: "metric-chip",
          text: `window_read_ms: ${formatMs(wMs)}`,
        }),
        createEl("span", {
          className: "metric-chip",
          text: `quarantine_lookup_ms: ${formatMs(qMs)}`,
        }),
        createEl("span", {
          className: "metric-chip",
          text: `lgbm_cpu_ms: ${formatMs(lMs)}`,
        }),
        createEl("span", {
          className: "metric-chip",
          text: outcome.skippedGpu
            ? `psc_hop_ms: ${formatMs(pMs)} (Skipped)`
            : `psc_hop_ms: ${formatMs(pMs)}`,
        }),
        createEl("span", {
          className: "metric-chip",
          text: outcome.skippedGpu
            ? `diffusion_unmask_ms: ${formatMs(dMs)} ($0 GPU)`
            : `diffusion_unmask_ms: ${formatMs(dMs)}`,
        }),
        createEl("span", {
          className: slaPass ? "pill pill-pass" : "pill pill-fail",
          text: `total_ms: ${formatMs(tMs)} (${slaPass ? "< 20ms SLA PASS" : "SLA BREACH"})`,
        }),
      ]);

      latencySplitEl.replaceChildren(
        createEl("div", { className: "waterfall-sla-line" }, [
          createEl("span", { text: "Selected-Event Stage Latency Waterfall" }),
          createEl("span", { text: "20 ms SLA Ceiling" }),
        ]),
        track,
        chips
      );
    }
  }

  function renderInspector() {
    const emptyEl = $("inspector-empty-state");
    const isoBtn = $("toggle-isolated-view");
    const permBtn = $("toggle-permutations-view");
    const isoPane = $("inspector-isolated-pane");
    const permPane = $("inspector-permutations-pane");

    if (isoBtn) {
      isoBtn.setAttribute(
        "aria-pressed",
        state.inspectorMode === "isolated" ? "true" : "false"
      );
    }
    if (permBtn) {
      permBtn.setAttribute(
        "aria-pressed",
        state.inspectorMode === "permutations" ? "true" : "false"
      );
    }

    const ev = getSelectedEvent();
    if (!ev) {
      if (emptyEl) emptyEl.hidden = false;
      if (isoPane) isoPane.hidden = true;
      if (permPane) permPane.hidden = true;
      return;
    }

    if (emptyEl) emptyEl.hidden = true;
    const isIsolated = state.inspectorMode === "isolated";
    if (isoPane) isoPane.hidden = !isIsolated;
    if (permPane) permPane.hidden = isIsolated;

    const payload = ev.canonical_payload || {};
    const userCtx = payload.user_context || {};
    const txn = payload.transaction || {};
    const triage = payload.in_worker_lgbm_triage || {};
    const perms = payload.dataflow_5m_window_permutations || {};
    const cold = payload.cold_start_telemetry || {};
    const fp = cold.device_fingerprint || {};
    const net = cold.network_pipe || {};
    const bio = cold.behavioral_biometrics || {};

    if (isIsolated && isoPane) {
      const grid = createEl("div", { className: "inspector-grid" }, [
        createKvCard("event_id", ev.event_id),
        createKvCard("device_id", ev.device_id),
        createKvCard("user_id", userCtx.user_id || "--"),
        createKvCard("account_age_days", formatInt(userCtx.account_age_days, " d")),
        createKvCard("is_vip", userCtx.is_vip ? "TRUE (VIP)" : "FALSE"),
        createKvCard("amount_usd", formatUsd(txn.amount_usd)),
        createKvCard("category", txn.category || "--"),
        createKvCard("card_bin / cvv_match", `${txn.card_bin || "--"} / ${txn.cvv_match ? "MATCH" : "FAIL"}`),
      ]);

      const blindSpot = createEl("div", { className: "blindspot-box" }, [
        createEl("strong", {
          text: "Stateless Single-Event Blind Spots (Hidden from Naive Tabular Scorers)",
        }),
        createEl("span", {
          className: "secondary",
          text: `Without 5-minute Dataflow composite permutations (device_id#user_id, card_bin#device_id, geo_asn#device_id, session_event_sequence) and 3-pillar cold-start biometrics, LightGBM sees only an isolated row and outputs ambiguous p_fraud_score = ${formatNumber(
            triage.p_fraud_score,
            3
          )}. Switch to "5-Min Permutations + Cold-Start Telemetry" to reveal the full context.`,
        }),
      ]);

      isoPane.replaceChildren(grid, blindSpot);
      return;
    }

    if (!isIsolated && permPane) {
      const devUserCount = getPermField(
        perms,
        "device_id#user_id_distinct_count",
        "device_id_user_id_distinct_count"
      );
      const binDevCount = getPermField(
        perms,
        "card_bin#device_id_distinct_count",
        "card_bin_device_id_distinct_count"
      );
      const txns5m = getPermField(perms, "txns_count_5m");
      const priorCvv = getPermField(perms, "prior_cvv_failures_5m");
      const cvvRate = getPermField(perms, "cvv_failure_rate_5m");
      const hops =
        getPermField(perms, "geo_asn#device_id_hops", "geo_asn_device_id_hops") ||
        [];
      const seqStr =
        getPermField(
          perms,
          "session_event_sequence",
          "session_kill_chain_sequence"
        ) || "";

      const seenCount = payload.device_seen_count;
      const isFirstTimer = Boolean(payload.is_first_time_device);

      const permGrid = createEl("div", { className: "inspector-grid" }, [
        createKvCard(
          "device_id#user_id_distinct_count",
          formatInt(devUserCount),
          Number(devUserCount) > 1
        ),
        createKvCard(
          "card_bin#device_id_distinct_count",
          formatInt(binDevCount),
          Number(binDevCount) > 1
        ),
        createKvCard(
          "txns_count_5m / seen",
          `${formatInt(txns5m)} in 5m · ${
            isFirstTimer ? "FIRST-TIMER (v=1)" : `seen ${formatInt(seenCount)}x`
          }`,
          Number(txns5m) >= 3
        ),
        createKvCard(
          "prior_cvv_failures_5m / rate",
          `${formatInt(priorCvv)} fails · ${
            isMissingValue(cvvRate) ? "--" : `${(Number(cvvRate) * 100).toFixed(1)}%`
          }`,
          Number(priorCvv) >= 2
        ),
      ]);

      const hopChildren = [
        createEl("span", { className: "kv-label", text: "geo_asn#device_id_hops:" }),
      ];
      if (Array.isArray(hops) && hops.length > 0) {
        hops.forEach((hop, idx) => {
          if (idx > 0) {
            hopChildren.push(createEl("span", { className: "muted", text: "->" }));
          }
          hopChildren.push(
            createEl("span", {
              className: hops.length > 1 ? "pill pill-warn mono" : "pill mono",
              text: String(hop),
            })
          );
        });
        if (hops.length > 1) {
          hopChildren.push(
            createEl("span", { className: "pill pill-danger", text: "MULTI-HOP PROXY" })
          );
        }
      } else {
        hopChildren.push(createEl("span", { className: "muted", text: "--" }));
      }

      const seqSteps = String(seqStr)
        .split("->")
        .map((s) => s.trim())
        .filter(Boolean);
      const seqChildren = [
        createEl("span", { className: "kv-label", text: "session_event_sequence:" }),
      ];
      if (seqSteps.length > 0) {
        seqSteps.forEach((step, idx) => {
          if (idx > 0) {
            seqChildren.push(createEl("span", { className: "muted", text: "->" }));
          }
          let cls = "pill mono";
          if (step.includes("FAIL")) cls = "pill pill-danger mono";
          else if (step.includes("EMAIL_CHANGE")) cls = "pill pill-warn mono";
          else if (step.includes("LOGIN_OK")) cls = "pill pill-cpu mono";
          else if (step.includes("CHECKOUT")) cls = "pill pill-gpu mono";
          seqChildren.push(createEl("span", { className: cls, text: step }));
        });
      } else {
        seqChildren.push(createEl("span", { className: "muted", text: "--" }));
      }

      // 3-Pillar Cold-Start Telemetry
      const fpConsistency = String(fp.fingerprint_consistency || "--");
      const fpPillClass =
        fpConsistency === "CONTRADICTION"
          ? "pill pill-danger"
          : fpConsistency === "INCONSISTENT"
          ? "pill pill-warn"
          : "pill pill-ok";

      const p1Card = createEl("div", { className: "pillar-card" }, [
        createEl("div", { className: "panel-header" }, [
          createEl("h4", { className: "pillar-title", text: "Pillar 1: Device Fingerprint" }),
          createEl("span", { className: fpPillClass, text: fpConsistency }),
        ]),
        createBioRow("claimed_os_browser", fp.claimed_os_browser || "--"),
        createBioRow("webgl_gpu_renderer", fp.webgl_gpu_renderer || "--"),
        createBioRow("screen_resolution", fp.screen_resolution || "--"),
        createBioRow("system_lang / tz", `${fp.system_lang || "--"} · ${fp.timezone || "--"}`),
      ]);

      const ipType = String(net.ip_type || "--");
      const ipPillClass =
        ipType === "DATACENTER_ASN" || ipType === "TOR_EXIT"
          ? "pill pill-danger"
          : ipType === "RESIDENTIAL_ISP_ROTATING_PROXY" || ipType === "VPN_TUNNEL"
          ? "pill pill-warn"
          : "pill pill-ok";

      const p2Card = createEl("div", { className: "pillar-card" }, [
        createEl("div", { className: "panel-header" }, [
          createEl("h4", { className: "pillar-title", text: "Pillar 2: IP & Network Pipe" }),
          createEl("span", { className: ipPillClass, text: ipType }),
        ]),
        createBioRow("isp_name", net.isp_name || "--"),
        createBioRow("asn", net.asn || "--"),
        createBioRow("city", net.city || "--"),
        createBioRow(
          "vpn_or_datacenter_asn",
          net.vpn_or_datacenter_asn ? "TRUE" : "FALSE"
        ),
        createBioRow(
          "tcp_rtt_contradiction",
          net.tcp_rtt_contradiction ? "TRUE" : "FALSE"
        ),
      ]);

      const entropyVal = bio.mouse_movement_entropy;
      const entropyPct = isMissingValue(entropyVal)
        ? 0
        : Math.max(0, Math.min(100, Number(entropyVal) * 100));
      const ccMethod = getBioField(bio, "cc_field_input_method", "cc_input_method");
      const activeCall = getBioField(bio, "active_call_detected", "active_voice_call");

      const p3Card = createEl("div", { className: "pillar-card" }, [
        createEl("div", { className: "panel-header" }, [
          createEl("h4", {
            className: "pillar-title",
            text: "Pillar 3: Behavioral Biometrics",
          }),
          activeCall
            ? createEl("span", { className: "pill pill-danger", text: "ACTIVE CALL" })
            : createEl("span", { className: "pill", text: "No Voice Call" }),
        ]),
        createBioRow("form_fill_duration_ms", formatInt(bio.form_fill_duration_ms, " ms")),
        createBioRow("mouse_movement_entropy", formatNumber(bio.mouse_movement_entropy, 2)),
        createEl("div", { className: "entropy-bar-track" }, [
          createEl("div", {
            className: "entropy-bar-fill",
            attrs: { style: `width:${entropyPct.toFixed(1)}%` },
          }),
        ]),
        createBioRow("scroll_count", formatInt(bio.scroll_count)),
        createBioRow("typing_cadence_wpm", formatNumber(bio.typing_cadence_wpm, 1, " wpm")),
        createBioRow("cc_field_input_method", ccMethod || "--"),
        createBioRow("paste_detected_on_cc", bio.paste_detected_on_cc ? "TRUE" : "FALSE"),
        createBioRow("active_call_detected", activeCall ? "TRUE" : "FALSE"),
      ]);

      permPane.replaceChildren(
        permGrid,
        createEl("div", { className: "pill-chain" }, hopChildren),
        createEl("div", { className: "pill-chain" }, seqChildren),
        createEl("div", { className: "pillars-grid" }, [p1Card, p2Card, p3Card])
      );
    }
  }

  function createKvCard(label, value, isAlert = false) {
    return createEl(
      "div",
      { className: `kv-card${isAlert ? " is-alert" : ""}` },
      [
        createEl("span", { className: "kv-label", text: label }),
        createEl("span", { className: "kv-value", text: value }),
      ]
    );
  }

  function createBioRow(label, value) {
    return createEl("div", { className: "bio-row" }, [
      createEl("span", { className: "muted", text: label }),
      createEl("span", { className: "mono", text: value }),
    ]);
  }

  function renderScorecard() {
    const snap = state.kpiSnapshot;
    const finops = (snap && snap.finops) || {};
    const totalEvents = snap && Number.isFinite(Number(snap.total_events)) ? Number(snap.total_events) : 0;
    const cpuEvents = snap && Number.isFinite(Number(snap.cpu_events)) ? Number(snap.cpu_events) : 0;
    const quarantineHits =
      snap && Number.isFinite(Number(snap.quarantine_hits)) ? Number(snap.quarantine_hits) : 0;

    // 1. FinOps Summary Strip
    const gpuSavedEl = $("finops-gpu-saved-pct");
    const gpuCostEl = $("finops-gpu-cost-saved");
    const vipEl = $("finops-vip-rescued");
    const fraudEl = $("finops-fraud-blocked");
    const coldEl = $("finops-cold-routed-pct");
    const coldBar = $("finops-cold-bar");

    if (gpuSavedEl) {
      gpuSavedEl.textContent =
        totalEvents === 0 && isMissingValue(finops.gpu_saved_pct)
          ? "--"
          : formatPct(finops.gpu_saved_pct, 1);
    }
    if (gpuCostEl) {
      gpuCostEl.textContent = `${formatUsd(finops.gpu_cost_saved_usd)} saved (${cpuEvents}/${totalEvents} CPU)`;
    }
    if (vipEl) {
      vipEl.textContent = formatUsd(finops.vip_revenue_rescued_usd);
    }
    if (fraudEl) {
      fraudEl.textContent = formatUsd(finops.fraud_blocked_usd);
      const subEl = $("finops-quarantine-sub");
      if (subEl) subEl.textContent = `Quarantine hits: ${quarantineHits}`;
    }
    if (coldEl) {
      const coldVal = finops.cold_routed_pct;
      coldEl.textContent =
        totalEvents === 0 && isMissingValue(coldVal)
          ? "--"
          : formatPct(coldVal, 1);
      if (coldBar) {
        const w = isMissingValue(coldVal)
          ? 0
          : Math.max(0, Math.min(100, Number(coldVal)));
        coldBar.style.width = `${w.toFixed(1)}%`;
      }
    }

    // Build kpi_id -> metric lookup
    const byId = new Map();
    const rawKpis = (snap && snap.kpis) || {};
    for (const metric of Object.values(rawKpis)) {
      if (metric && metric.kpi_id !== undefined && metric.kpi_id !== null) {
        byId.set(Number(metric.kpi_id), metric);
      }
    }

    // 2. Aggregate CPU vs GPU Latency Waterfall (KPI #1, #2, #3 vs 20 ms SLA)
    const wfEl = $("latency-waterfall");
    const slaBadge = $("sla-20ms-badge");
    const k1 = byId.get(1);
    const k2 = byId.get(2);
    const k3 = byId.get(3);

    if (slaBadge) {
      if (!k3 || isMissingValue(k3.value) || k3.sample_count === 0) {
        slaBadge.textContent = "AWAITING EVENTS (< 20 ms SLA)";
        slaBadge.className = "pill pill-pending";
      } else if (k3.passing === false) {
        slaBadge.textContent = "SLA BREACH (>= 20 ms)";
        slaBadge.className = "pill pill-fail";
      } else {
        slaBadge.textContent = "SLA PASS (< 20ms)";
        slaBadge.className = "pill pill-pass";
      }
    }

    if (wfEl) {
      const widthPct = (msVal) => {
        if (isMissingValue(msVal)) return "0%";
        return `${Math.min(100, Math.max(2, (Number(msVal) / 20.0) * 100)).toFixed(1)}%`;
      };

      const hasK1 = Boolean(k1 && !isMissingValue(k1.value) && k1.sample_count !== 0);
      const hasK2 = Boolean(k2 && !isMissingValue(k2.value) && k2.sample_count !== 0);
      const hasK3 = Boolean(k3 && !isMissingValue(k3.value) && k3.sample_count !== 0);

      const rows = [
        {
          label: "CPU Fast-Path (KPI #1)",
          fillClass: "kpi-agg-fill-cpu",
          val: hasK1 ? k1.value : null,
          readout: hasK1
            ? `p50 ${formatMs(k1.value)} / p99 ${formatMs(k1.secondary_value)}`
            : "-- / --",
        },
        {
          label: "GPU Smart-Path (KPI #2)",
          fillClass: "kpi-agg-fill-gpu",
          val: hasK2 ? k2.value : null,
          readout: hasK2
            ? `p50 ${formatMs(k2.value)} / p99 ${formatMs(k2.secondary_value)}`
            : "-- / --",
        },
        {
          label: "Blended SLA (KPI #3)",
          fillClass: "kpi-agg-fill-blended",
          val: hasK3 ? k3.secondary_value : null,
          readout: hasK3
            ? `p95 ${formatMs(k3.value)} / p99 ${formatMs(k3.secondary_value)}`
            : "-- / --",
        },
      ];

      const rowNodes = rows.map((r) =>
        createEl("div", { className: "kpi-agg-item" }, [
          createEl("span", { className: "secondary", text: r.label }),
          createEl("div", { className: "kpi-agg-track" }, [
            createEl("div", {
              className: r.fillClass,
              attrs: { style: `width:${widthPct(r.val)}` },
            }),
          ]),
          createEl("span", { className: "mono", text: r.readout }),
        ])
      );
      wfEl.replaceChildren(...rowNodes);
    }

    // 3. All 11 KPI Cards
    const gridEl = $("kpi-grid");
    if (gridEl) {
      const cards = KPI_CATALOG.map((def) => {
        const metric = byId.get(def.kpi_id);
        const status = computeKpiStatus(metric, def);
        const formatted = formatKpiValue(metric, def);

        const cardChildren = [
          createEl("div", { className: "kpi-card-top" }, [
            createEl("span", {
              className: "kpi-name",
              text: `#${def.kpi_id} ${def.name}`,
            }),
            createEl("span", { className: status.pillClass, text: status.label }),
          ]),
          createEl("div", { className: "kpi-value", text: formatted.primary }),
        ];

        if (formatted.secondary) {
          cardChildren.push(
            createEl("div", {
              className: "mono secondary",
              text: formatted.secondary,
            })
          );
        }

        cardChildren.push(
          createEl("div", {
            className: "kpi-target",
            text: `${def.pillar} · Target: ${
              (metric && metric.target_description) || def.target_description
            }`,
          })
        );

        return createEl(
          "div",
          {
            id: `kpi-card-${def.kpi_id}`,
            className: `kpi-card${status.status === "fail" ? " is-fail" : ""}`,
            attrs: { "data-testid": `kpi-card-${def.kpi_id}` },
          },
          cardChildren
        );
      });

      gridEl.replaceChildren(...cards);
    }
  }

  function renderPolicyEditor() {
    const verBadge = $("policy-version-badge");
    const ttlBadge = $("policy-ttl-badge");
    const errBanner = $("policy-error-banner");
    const okBanner = $("policy-success-banner");
    const submitBtn = $("policy-submit-btn");
    const listEl = $("active-policies-list");

    if (verBadge) {
      verBadge.textContent = `v${state.policyVersion}`;
    }
    if (ttlBadge) {
      if (!isMissingValue(state.lastPropagationTtlMs)) {
        ttlBadge.textContent = `propagation_ttl_ms: ${Number(
          state.lastPropagationTtlMs
        ).toFixed(2)} ms (< 5.0 s SLA)`;
        ttlBadge.className = "pill pill-pass";
      } else {
        ttlBadge.textContent = "TTL: < 5.0 s SLA (propagation_ttl_ms)";
        ttlBadge.className = "pill pill-info";
      }
    }

    if (errBanner) {
      if (state.policyError) {
        errBanner.textContent = state.policyError;
        errBanner.hidden = false;
      } else {
        errBanner.textContent = "";
        errBanner.hidden = true;
      }
    }

    if (okBanner) {
      if (state.policySuccessMsg) {
        okBanner.textContent = state.policySuccessMsg;
        okBanner.hidden = false;
      } else {
        okBanner.textContent = "";
        okBanner.hidden = true;
      }
    }

    if (submitBtn) {
      submitBtn.disabled = state.policySubmitting;
      submitBtn.textContent = state.policySubmitting
        ? "Deploying..."
        : "Inject Policy Live";
    }

    if (!listEl) return;
    if (!state.policies || state.policies.length === 0) {
      listEl.replaceChildren(
        createEl("div", {
          className: "empty-state",
          text: "No active zero-day rules. Baseline LightGBM -> DiffusionGemma rubric active.",
        })
      );
      return;
    }

    const cards = state.policies.map((pol) => {
      const pid = pol.policy_id || "";
      const delBtn = createEl("button", {
        className: "btn btn-danger",
        text: "Delete",
        attrs: {
          type: "button",
          "data-policy-id": pid,
          "aria-label": `Delete policy ${pid}`,
        },
      });
      delBtn.addEventListener("click", () => {
        deletePolicy(pid);
      });

      const top = createEl("div", { className: "policy-item-top" }, [
        createEl("div", { className: "status-pills-group" }, [
          createEl("span", { className: "pill mono", text: pid }),
          createEl("span", {
            className: "pill pill-info",
            text: `v${pol.version ?? state.policyVersion}`,
          }),
          createEl("span", {
            className: pillClassForAction(pol.action),
            text: pol.action || "BLOCK_AND_LOCK",
          }),
          createEl("span", {
            className: pillClassForSeverity(pol.severity),
            text: pol.severity || "HIGH",
          }),
          createEl("span", {
            className: "pill pill-pass mono",
            text: `TTL ${formatMs(pol.propagation_ttl_ms)}`,
          }),
        ]),
        delBtn,
      ]);

      const ruleNode = createEl("div", {
        className: "policy-rule-text",
        text: pol.rule_text || "",
      });

      return createEl("div", { className: "policy-item" }, [top, ruleNode]);
    });

    listEl.replaceChildren(...cards);
  }

  function renderAll() {
    renderConnectionBanner();
    renderHeader();
    renderScenarioControls();
    renderEventFeed();
    renderComparisonCard();
    renderInspector();
    renderScorecard();
    renderPolicyEditor();
  }

  // -------------------------------------------------------------------------
  // Event Handlers & Actions
  // -------------------------------------------------------------------------

  let policySubmitSeq = 0;

  async function handlePolicySubmit(evt) {
    if (evt && typeof evt.preventDefault === "function") {
      evt.preventDefault();
    }
    const ruleInput = $("policy-rule-input");
    const actionSelect = $("policy-action-select");
    if (!ruleInput) return;

    const ruleText = ruleInput.value.trim();
    if (ruleText.length < 3) {
      state.policyError =
        "Please enter a non-empty zero-day rule (at least 3 characters).";
      state.policySuccessMsg = null;
      renderPolicyEditor();
      return;
    }
    if (ruleText.length > 2000) {
      state.policyError = "Rule text must be 2000 characters or fewer.";
      state.policySuccessMsg = null;
      renderPolicyEditor();
      return;
    }

    const body = { rule_text: ruleText };
    if (actionSelect && actionSelect.value) {
      body.action = actionSelect.value;
    }

    const myEpoch = state.resetEpoch;
    const mySubmitSeq = ++policySubmitSeq;
    state.policySubmitting = true;
    state.policyError = null;
    state.policySuccessMsg = null;
    renderPolicyEditor();

    try {
      const resp = await apiFetch("/api/policies", {
        method: "POST",
        body: JSON.stringify(body),
      });
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      const ttl =
        resp && resp.propagation_ttl_ms !== undefined
          ? Number(resp.propagation_ttl_ms)
          : resp && resp.policy && resp.policy.propagation_ttl_ms !== undefined
          ? Number(resp.policy.propagation_ttl_ms)
          : 0;
      const ver =
        resp && resp.version !== undefined
          ? Number(resp.version)
          : resp && resp.policy && resp.policy.version !== undefined
          ? Number(resp.policy.version)
          : state.policyVersion + 1;

      state.policyVersion = ver;
      state.lastPropagationTtlMs = ttl;
      state.policySuccessMsg = `Policy active (v${ver}) propagated in ${ttl.toFixed(2)} ms`;
      ruleInput.value = "";
      await refreshAll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.policyError = extractErrorDetail(err);
      if (isTransportOrServerError(err)) {
        state.connectionError = formatConnectionError(err, "/api/policies");
        renderConnectionBanner();
        renderHeader();
      }
    } finally {
      if (mySubmitSeq === policySubmitSeq) {
        state.policySubmitting = false;
        renderPolicyEditor();
      }
    }
  }

  async function deletePolicy(policyId) {
    if (!policyId) return;
    const myEpoch = state.resetEpoch;
    const path = `/api/policies/${encodeURIComponent(policyId)}`;
    state.policyError = null;
    try {
      await apiFetch(path, {
        method: "DELETE",
      });
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.policySuccessMsg = `Policy ${policyId} deleted.`;
      renderPolicyEditor();
      await refreshAll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.policyError = extractErrorDetail(err);
      renderPolicyEditor();
      if (isTransportOrServerError(err)) {
        state.connectionError = formatConnectionError(err, path);
        renderConnectionBanner();
        renderHeader();
      }
    }
  }

  async function triggerScenario(scenarioId, followup = false) {
    const myEpoch = state.resetEpoch;
    const path = `/api/scenarios/${scenarioId}/trigger${
      followup ? "?followup=true" : ""
    }`;
    state.activeScenarioRequests += 1;
    renderScenarioControls();

    try {
      const data = await apiFetch(path, { method: "POST" });
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      if (data && typeof data === "object") {
        const count = data.events_processed ?? (data.decisions ? data.decisions.length : 0);
        const summary = data.summary || "Completed";
        state.lastScenarioFeedback = `Scenario #${data.scenario_id ?? scenarioId}${
          followup ? " (Attempt #6 Follow-Up)" : ""
        } · ${count} events: ${summary}`;
        if (Array.isArray(data.decisions) && data.decisions.length > 0) {
          const last = data.decisions[data.decisions.length - 1];
          if (last && last.event_id) {
            state.selectedEventId = last.event_id;
            state.autoFollowLatest = true;
          }
        }
      }
      await refreshAll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.lastScenarioFeedback = `Scenario #${scenarioId} failed: ${extractErrorDetail(err)}`;
      renderScenarioControls();
      if (isTransportOrServerError(err)) {
        state.connectionError = formatConnectionError(err, path);
        renderConnectionBanner();
        renderHeader();
      }
    } finally {
      state.activeScenarioRequests = Math.max(0, state.activeScenarioRequests - 1);
      renderScenarioControls();
    }
  }

  async function startStream() {
    const myEpoch = state.resetEpoch;
    const epsInput = $("stream-eps-input");
    let eps = epsInput ? Number(epsInput.value) : state.streamEps;
    if (!Number.isFinite(eps)) eps = 20;
    eps = Math.max(1, Math.min(100, eps));
    if (epsInput) epsInput.value = String(eps);
    state.streamEps = eps;

    try {
      await apiFetch("/api/stream/start", {
        method: "POST",
        body: JSON.stringify({ eps }),
      });
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.streamRunning = true;
      await refreshAll();
      scheduleNextPoll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.connectionError = formatConnectionError(err, "/api/stream/start");
      renderConnectionBanner();
      renderHeader();
    }
  }

  async function stopStream() {
    const myEpoch = state.resetEpoch;
    try {
      await apiFetch("/api/stream/stop", { method: "POST" });
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.streamRunning = false;
      await refreshAll();
      scheduleNextPoll();
    } catch (err) {
      if (myEpoch !== state.resetEpoch) {
        return;
      }
      state.connectionError = formatConnectionError(err, "/api/stream/stop");
      renderConnectionBanner();
      renderHeader();
    }
  }

  async function resetAll() {
    state.resetEpoch += 1;
    const myResetEpoch = state.resetEpoch;
    if (state.pollTimerId !== null) {
      clearTimeout(state.pollTimerId);
      state.pollTimerId = null;
    }
    try {
      await apiFetch("/api/reset", { method: "POST" });
      if (myResetEpoch !== state.resetEpoch) {
        return;
      }
      state.resetEpoch += 1;
      policySubmitSeq += 1;
      state.connectionError = null;
      state.recentEvents = [];
      state.selectedEventId = null;
      state.autoFollowLatest = true;
      state.kpiSnapshot = null;
      state.policies = [];
      state.policyVersion = 0;
      state.streamRunning = false;
      state.lastPropagationTtlMs = null;
      state.policySubmitting = false;
      state.lastScenarioFeedback = null;
      state.policyError = null;
      state.policySuccessMsg = null;
      state.quarantineEntries = [];
      state.quarantineDeviceIds = new Set();
      renderAll();
      await refreshAll();
      scheduleNextPoll();
    } catch (err) {
      if (myResetEpoch !== state.resetEpoch) {
        return;
      }
      state.connectionError = formatConnectionError(err, "/api/reset");
      renderConnectionBanner();
      renderHeader();
      scheduleNextPoll();
    }
  }

  function wireControls() {
    const presetsEl = $("policy-presets");
    if (presetsEl) {
      const chips = POLICY_PRESETS.map((preset) => {
        const chip = createEl("button", {
          className: "preset-chip",
          text: preset.label,
          attrs: { type: "button" },
        });
        chip.addEventListener("click", () => {
          const ruleInput = $("policy-rule-input");
          const actionSelect = $("policy-action-select");
          if (ruleInput) ruleInput.value = preset.rule_text;
          if (actionSelect) actionSelect.value = preset.action;
          state.policyError = null;
          renderPolicyEditor();
        });
        return chip;
      });
      presetsEl.replaceChildren(...chips);
    }

    const policyForm = $("policy-form");
    if (policyForm) {
      policyForm.addEventListener("submit", handlePolicySubmit);
    }

    const isoBtn = $("toggle-isolated-view");
    const permBtn = $("toggle-permutations-view");
    if (isoBtn) {
      isoBtn.addEventListener("click", () => {
        state.inspectorMode = "isolated";
        renderInspector();
      });
    }
    if (permBtn) {
      permBtn.addEventListener("click", () => {
        state.inspectorMode = "permutations";
        renderInspector();
      });
    }

    const resumeBtn = $("btn-resume-live");
    if (resumeBtn) {
      resumeBtn.addEventListener("click", () => {
        state.autoFollowLatest = true;
        if (state.recentEvents.length > 0) {
          state.selectedEventId = state.recentEvents[0].event_id;
        }
        renderEventFeed();
        renderComparisonCard();
        renderInspector();
      });
    }

    const scenarioMap = [
      ["btn-scenario-1", 1, false],
      ["btn-scenario-1-followup", 1, true],
      ["btn-scenario-2", 2, false],
      ["btn-scenario-3", 3, false],
      ["btn-scenario-4", 4, false],
      ["btn-scenario-5", 5, false],
    ];
    for (const [id, sId, followup] of scenarioMap) {
      const btn = $(id);
      if (btn) {
        btn.addEventListener("click", () => triggerScenario(sId, followup));
      }
    }

    const startBtn = $("btn-stream-start");
    const stopBtn = $("btn-stream-stop");
    const resetBtn = $("btn-reset");
    if (startBtn) startBtn.addEventListener("click", startStream);
    if (stopBtn) stopBtn.addEventListener("click", stopStream);
    if (resetBtn) resetBtn.addEventListener("click", resetAll);
  }

  function init() {
    wireControls();
    renderAll();
    refreshAll().then(() => {
      scheduleNextPoll();
    });
  }

  if (typeof window !== "undefined") {
    window.__fraudCommandCenter = {
      state,
      KPI_CATALOG,
      POLICY_PRESETS,
      classifyComparisonOutcome,
      computeKpiStatus,
      formatKpi4Value,
      formatKpiValue,
      formatNumber,
      formatInt,
      formatUsd,
      formatPct,
      formatMs,
      getPermField,
      getBioField,
      renderAll,
      refreshAll,
      handlePolicySubmit,
      deletePolicy,
      triggerScenario,
      startStream,
      stopStream,
      resetAll,
    };
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
