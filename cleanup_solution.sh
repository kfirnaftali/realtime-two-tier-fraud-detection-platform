#!/usr/bin/env bash
set -euo pipefail

# Idempotent regional teardown for Real-Time Behavioral Fraud Detection Platform.
# Enforces same-region us-central1 scoping, --quiet non-interactive gcloud calls,
# --limit on list commands, dry-run support, and zero hardcoded credentials.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR

_RAW_RESOURCE_PREFIX="${RESOURCE_PREFIX:-fraud-detection}"
RESOURCE_PREFIX="$(printf '%s' "${_RAW_RESOURCE_PREFIX}" | LC_ALL=C tr '[:upper:]' '[:lower:]' | LC_ALL=C sed -E 's/[^a-z0-9-]+/-/g; s/-+/-/g; s/^-+//; s/-+$//')"
PROJECT_ID="${PROJECT_ID:-${GOOGLE_CLOUD_PROJECT:-}}"
REGION="${REGION:-us-central1}"
DATAFLOW_JOB_PREFIX="${DATAFLOW_JOB_PREFIX:-${RESOURCE_PREFIX}-pipeline}"
CLOUD_RUN_SERVICE="${CLOUD_RUN_SERVICE:-${RESOURCE_PREFIX}-command-center}"
PUBSUB_TOPIC="${PUBSUB_TOPIC:-${RESOURCE_PREFIX}-events}"
PUBSUB_SUBSCRIPTION="${PUBSUB_SUBSCRIPTION:-${RESOURCE_PREFIX}-events-sub}"
BIGTABLE_INSTANCE="${BIGTABLE_INSTANCE:-${RESOURCE_PREFIX}-hot-graph}"
BIGTABLE_TABLE="${BIGTABLE_TABLE:-hot_graph_quarantine}"
BQ_DATASET="${BQ_DATASET:-fraud_cold_archive}"
BQ_TABLE="${BQ_TABLE:-cold_dispute_archive}"
AR_REPO="${AR_REPO:-${RESOURCE_PREFIX}}"
STAGING_BUCKET="${STAGING_BUCKET:-}"
GCS_PREFIX="${GCS_PREFIX:-fraud-platform}"
FLEX_TEMPLATE_SPEC_GCS="${FLEX_TEMPLATE_SPEC_GCS:-}"
FLEX_IMAGE_URI="${FLEX_IMAGE_URI:-}"
PSC_APIS_ADDRESS_NAME="${PSC_APIS_ADDRESS_NAME:-${RESOURCE_PREFIX}-psc-apis-ip}"
_PSC_RULE_BASE="${RESOURCE_PREFIX//[^a-z0-9]/}"
if [[ -z "${_PSC_RULE_BASE}" || "${_PSC_RULE_BASE:0:1}" =~ [0-9] ]]; then
  _PSC_RULE_BASE="fraud"
fi
PSC_APIS_RULE_NAME="${PSC_APIS_RULE_NAME:-${_PSC_RULE_BASE:0:11}pscapisfr}"
PSC_FORWARDING_RULE="${PSC_FORWARDING_RULE:-${RESOURCE_PREFIX}-psc-fr}"
PSC_ADDRESS_NAME="${PSC_ADDRESS_NAME:-${RESOURCE_PREFIX}-psc-ip}"
VERTEX_ENDPOINT_DISPLAY_NAME="${VERTEX_ENDPOINT_DISPLAY_NAME:-diffusion-gemma-26b-psc}"

DRY_RUN="${DRY_RUN:-false}"
DRAIN_DATAFLOW="${DRAIN_DATAFLOW:-false}"
CLEANUP_GCS="${CLEANUP_GCS:-true}"
DELETE_STAGING_BUCKET="${DELETE_STAGING_BUCKET:-false}"
CLEANUP_BIGTABLE_INSTANCE="${CLEANUP_BIGTABLE_INSTANCE:-true}"
CLEANUP_BQ_DATASET="${CLEANUP_BQ_DATASET:-true}"
CLEANUP_CONTAINER_IMAGE="${CLEANUP_CONTAINER_IMAGE:-false}"
CLEANUP_GPU_ENDPOINT="${CLEANUP_GPU_ENDPOINT:-false}"
CLEANUP_PSC_APIS="${CLEANUP_PSC_APIS:-false}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Idempotently tears down Fraud Detection Platform GCP resources in us-central1.

Options:
  --project=PROJECT_ID          GCP project ID (or env PROJECT_ID)
  --region=us-central1          Enforced GCP region (must be us-central1)
  --job-prefix=PREFIX           Dataflow job prefix (default: ${DATAFLOW_JOB_PREFIX})
  --service-name=NAME           Cloud Run UI service name (default: ${CLOUD_RUN_SERVICE})
  --drain                       Gracefully drain active Dataflow jobs instead of cancel
  --skip-gcs                    Skip GCS Flex template/staging object deletion
  --delete-bucket               Also delete the GCS staging bucket itself
  --keep-bigtable-instance      Keep Bigtable instance after deleting table
  --keep-bq-dataset             Keep BigQuery dataset after deleting table
  --cleanup-image               Also delete Flex Artifact Registry image
  --cleanup-gpu-endpoint        Also delete Vertex AI GPU endpoint & regional PSC rules
  --cleanup-psc-apis            Also delete global Google APIs PSC forwarding rule & IP
  --dry-run                     Print commands without mutating cloud resources
  -h, --help                    Show this help message
EOF
}

is_truthy() {
  local val="${1:-false}"
  case "${val,,}" in
    true|1|yes|y) return 0 ;;
    *) return 1 ;;
  esac
}

require_arg_value() {
  local flag="$1"
  local val="${2:-}"
  if [[ -z "${val}" || "${val}" == -* ]]; then
    echo "ERROR: Option '${flag}' requires a non-empty value." >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project=*) require_arg_value "${1%%=*}" "${1#*=}"; PROJECT_ID="${1#*=}" ;;
    --project) require_arg_value "$1" "${2:-}"; shift; PROJECT_ID="$1" ;;
    --region=*) require_arg_value "${1%%=*}" "${1#*=}"; REGION="${1#*=}" ;;
    --region) require_arg_value "$1" "${2:-}"; shift; REGION="$1" ;;
    --job-prefix=*) require_arg_value "${1%%=*}" "${1#*=}"; DATAFLOW_JOB_PREFIX="${1#*=}" ;;
    --job-prefix) require_arg_value "$1" "${2:-}"; shift; DATAFLOW_JOB_PREFIX="$1" ;;
    --service-name=*) require_arg_value "${1%%=*}" "${1#*=}"; CLOUD_RUN_SERVICE="${1#*=}" ;;
    --service-name) require_arg_value "$1" "${2:-}"; shift; CLOUD_RUN_SERVICE="$1" ;;
    --drain) DRAIN_DATAFLOW="true" ;;
    --skip-gcs) CLEANUP_GCS="false" ;;
    --delete-bucket) DELETE_STAGING_BUCKET="true" ;;
    --keep-bigtable-instance) CLEANUP_BIGTABLE_INSTANCE="false" ;;
    --keep-bq-dataset) CLEANUP_BQ_DATASET="false" ;;
    --cleanup-image) CLEANUP_CONTAINER_IMAGE="true" ;;
    --cleanup-gpu-endpoint) CLEANUP_GPU_ENDPOINT="true" ;;
    --cleanup-psc-apis) CLEANUP_PSC_APIS="true" ;;
    --dry-run) DRY_RUN="true" ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: PROJECT_ID is required (set PROJECT_ID env var or pass --project=...)." >&2
  exit 1
fi

if [[ ! "${RESOURCE_PREFIX}" =~ ^[a-z]([a-z0-9-]{0,36}[a-z0-9])?$ ]]; then
  echo "ERROR: RESOURCE_PREFIX must normalize to 1-38 lowercase RFC1035 chars starting with [a-z] and ending with [a-z0-9] (got '${_RAW_RESOURCE_PREFIX}' -> '${RESOURCE_PREFIX}')." >&2
  exit 1
fi

if [[ "${REGION}" != "us-central1" ]]; then
  echo "ERROR: Cleanup must stay scoped to --region=us-central1 (got '${REGION}')." >&2
  exit 1
fi

if [[ ! "${PSC_APIS_RULE_NAME}" =~ ^[a-z][a-z0-9]{0,19}$ ]]; then
  echo "ERROR: PSC_APIS_RULE_NAME must be 1-20 lowercase alphanumeric chars starting with a letter (got '${PSC_APIS_RULE_NAME}')." >&2
  exit 1
fi

if [[ -z "${DATAFLOW_JOB_PREFIX}" ]]; then
  echo "ERROR: DATAFLOW_JOB_PREFIX must be non-empty." >&2
  exit 1
fi

if [[ -z "${CLOUD_RUN_SERVICE}" ]]; then
  echo "ERROR: CLOUD_RUN_SERVICE must be non-empty." >&2
  exit 1
fi

if [[ -z "${STAGING_BUCKET}" ]]; then
  STAGING_BUCKET="${PROJECT_ID}-${RESOURCE_PREFIX}-${REGION}"
fi
if [[ -z "${FLEX_TEMPLATE_SPEC_GCS}" ]]; then
  FLEX_TEMPLATE_SPEC_GCS="gs://${STAGING_BUCKET}/${GCS_PREFIX}/templates/cart_promo_pipeline.json"
fi
if [[ -z "${FLEX_IMAGE_URI}" ]]; then
  FLEX_IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/flex-pipeline:latest"
fi

resolve_cli_bin() {
  local tool="$1"
  local fallback="$2"
  local found=""
  found="$(command -v "${tool}" || true)"
  if [[ -n "${found}" && "${found}" != "/snap/bin/${tool}" ]]; then
    echo "${found}"
    return 0
  fi
  if [[ -x "${fallback}" ]]; then
    echo "${fallback}"
    return 0
  fi
  if [[ -n "${found}" ]]; then
    echo "${found}"
    return 0
  fi
  echo "${tool}"
}

GCLOUD_BIN="${GCLOUD_BIN:-$(resolve_cli_bin gcloud /usr/local/google/home/kfirnaftali/Downloads/google-cloud-sdk/bin/gcloud)}"
BQ_BIN="${BQ_BIN:-$(resolve_cli_bin bq /usr/local/google/home/kfirnaftali/Downloads/google-cloud-sdk/bin/bq)}"

run_best_effort() {
  if is_truthy "${DRY_RUN}"; then
    echo "[DRY-RUN] $*"
    return 0
  fi
  if ! "$@"; then
    echo "[WARN] Resource missing or teardown step returned non-zero (continuing idempotently): $*" >&2
  fi
  return 0
}

echo "=== Cleaning up Fraud Detection Platform (PROJECT_ID=${PROJECT_ID}, --region=${REGION}, DRY_RUN=${DRY_RUN}) ==="

# 1. Drain or cancel active Dataflow jobs matching prefix in us-central1 (mutually exclusive)
if is_truthy "${DRY_RUN}"; then
  echo "[DRY-RUN] ${GCLOUD_BIN} dataflow jobs list --project=${PROJECT_ID} --region=${REGION} --status=active --filter=name~^${DATAFLOW_JOB_PREFIX} --limit=50 --format=value(id) --quiet"
  if is_truthy "${DRAIN_DATAFLOW}"; then
    echo "[DRY-RUN] ${GCLOUD_BIN} dataflow jobs drain <ACTIVE_JOB_ID> --project=${PROJECT_ID} --region=${REGION} --quiet"
  else
    echo "[DRY-RUN] ${GCLOUD_BIN} dataflow jobs cancel <ACTIVE_JOB_ID> --project=${PROJECT_ID} --region=${REGION} --quiet"
  fi
else
  JOB_IDS="$("${GCLOUD_BIN}" dataflow jobs list \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --status=active \
    --filter="name~^${DATAFLOW_JOB_PREFIX}" \
    --limit=50 \
    --format="value(id)" \
    --quiet 2>/dev/null || true)"
  if [[ -n "${JOB_IDS}" ]]; then
    while IFS= read -r job_id; do
      [[ -z "${job_id}" ]] && continue
      if [[ ! "${job_id}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{2,}$ ]]; then
        continue
      fi
      if is_truthy "${DRAIN_DATAFLOW}"; then
        run_best_effort "${GCLOUD_BIN}" dataflow jobs drain "${job_id}" \
          --project="${PROJECT_ID}" --region="${REGION}" --quiet
      else
        run_best_effort "${GCLOUD_BIN}" dataflow jobs cancel "${job_id}" \
          --project="${PROJECT_ID}" --region="${REGION}" --quiet
      fi
    done <<< "${JOB_IDS}"
  fi
fi

# 2. Delete Cloud Run UI service in us-central1
run_best_effort "${GCLOUD_BIN}" run services delete "${CLOUD_RUN_SERVICE}" \
  --project="${PROJECT_ID}" --region="${REGION}" --quiet

# 3. Delete Pub/Sub subscription and topic
run_best_effort "${GCLOUD_BIN}" pubsub subscriptions delete "${PUBSUB_SUBSCRIPTION}" \
  --project="${PROJECT_ID}" --quiet
run_best_effort "${GCLOUD_BIN}" pubsub topics delete "${PUBSUB_TOPIC}" \
  --project="${PROJECT_ID}" --quiet

# 4. Delete Bigtable Hot-Graph table and optional solution instance
run_best_effort "${GCLOUD_BIN}" bigtable instances tables delete "${BIGTABLE_TABLE}" \
  --instance="${BIGTABLE_INSTANCE}" --project="${PROJECT_ID}" --quiet
if is_truthy "${CLEANUP_BIGTABLE_INSTANCE}"; then
  run_best_effort "${GCLOUD_BIN}" bigtable instances delete "${BIGTABLE_INSTANCE}" \
    --project="${PROJECT_ID}" --quiet
fi

# 5. Delete BigQuery Cold Archive table and optional solution dataset
run_best_effort "${BQ_BIN}" rm -f -t "${PROJECT_ID}:${BQ_DATASET}.${BQ_TABLE}"
if is_truthy "${CLEANUP_BQ_DATASET}"; then
  run_best_effort "${BQ_BIN}" rm -r -f -d "${PROJECT_ID}:${BQ_DATASET}"
fi

# 6. Delete GCS Flex Template spec and staging objects (bucket deletion opt-in)
if is_truthy "${CLEANUP_GCS}"; then
  run_best_effort "${GCLOUD_BIN}" storage rm "${FLEX_TEMPLATE_SPEC_GCS}" \
    --project="${PROJECT_ID}" --quiet
  run_best_effort "${GCLOUD_BIN}" storage rm --recursive \
    "gs://${STAGING_BUCKET}/${GCS_PREFIX}/**" --project="${PROJECT_ID}" --quiet
  if is_truthy "${DELETE_STAGING_BUCKET}"; then
    run_best_effort "${GCLOUD_BIN}" storage buckets delete "gs://${STAGING_BUCKET}" \
      --project="${PROJECT_ID}" --quiet
  fi
fi

# 7. Optional Artifact Registry Flex image deletion
if is_truthy "${CLEANUP_CONTAINER_IMAGE}"; then
  run_best_effort "${GCLOUD_BIN}" artifacts docker images delete "${FLEX_IMAGE_URI}" \
    --delete-tags --project="${PROJECT_ID}" --quiet
fi

# 8. Optional Vertex AI GPU endpoint & regional PSC forwarding-rule/address cleanup
if is_truthy "${CLEANUP_GPU_ENDPOINT}"; then
  if is_truthy "${DRY_RUN}"; then
    echo "[DRY-RUN] ${GCLOUD_BIN} ai endpoints list --project=${PROJECT_ID} --region=${REGION} --filter=displayName=${VERTEX_ENDPOINT_DISPLAY_NAME} --limit=20 --format=value(name) --quiet"
    echo "[DRY-RUN] ${GCLOUD_BIN} ai endpoints undeploy-model <ENDPOINT_ID> --deployed-model-id=<DEPLOYED_MODEL_ID> --project=${PROJECT_ID} --region=${REGION} --quiet"
    echo "[DRY-RUN] ${GCLOUD_BIN} ai endpoints delete <ENDPOINT_ID> --project=${PROJECT_ID} --region=${REGION} --quiet"
  else
    ENDPOINT_IDS="$("${GCLOUD_BIN}" ai endpoints list \
      --project="${PROJECT_ID}" \
      --region="${REGION}" \
      --filter="displayName=${VERTEX_ENDPOINT_DISPLAY_NAME}" \
      --limit=20 \
      --format="value(name)" \
      --quiet 2>/dev/null || true)"
    if [[ -n "${ENDPOINT_IDS}" ]]; then
      while IFS= read -r ep_id; do
        [[ -z "${ep_id}" ]] && continue
        [[ ! "${ep_id}" =~ ^[A-Za-z0-9/_-]+$ ]] && continue
        DEPLOYED_IDS="$("${GCLOUD_BIN}" ai endpoints describe "${ep_id}" \
          --project="${PROJECT_ID}" --region="${REGION}" \
          --format="value(deployedModels[].id)" --quiet 2>/dev/null || true)"
        for dm_id in ${DEPLOYED_IDS//;/ }; do
          [[ -z "${dm_id}" ]] && continue
          [[ ! "${dm_id}" =~ ^[A-Za-z0-9_-]+$ ]] && continue
          run_best_effort "${GCLOUD_BIN}" ai endpoints undeploy-model "${ep_id}" \
            --deployed-model-id="${dm_id}" \
            --project="${PROJECT_ID}" --region="${REGION}" --quiet
        done
        run_best_effort "${GCLOUD_BIN}" ai endpoints delete "${ep_id}" \
          --project="${PROJECT_ID}" --region="${REGION}" --quiet
      done <<< "${ENDPOINT_IDS}"
    fi
  fi
  run_best_effort "${GCLOUD_BIN}" compute forwarding-rules delete "${PSC_FORWARDING_RULE}" \
    --project="${PROJECT_ID}" --region="${REGION}" --quiet
  run_best_effort "${GCLOUD_BIN}" compute addresses delete "${PSC_ADDRESS_NAME}" \
    --project="${PROJECT_ID}" --region="${REGION}" --quiet
else
  echo "[INFO] Skipping Vertex AI GPU endpoint & regional PSC cleanup (CLEANUP_GPU_ENDPOINT=false)."
fi

# 9. Optional global Google APIs PSC forwarding rule & address cleanup
if is_truthy "${CLEANUP_PSC_APIS}"; then
  run_best_effort "${GCLOUD_BIN}" compute forwarding-rules delete "${PSC_APIS_RULE_NAME}" \
    --project="${PROJECT_ID}" --global --quiet
  run_best_effort "${GCLOUD_BIN}" compute addresses delete "${PSC_APIS_ADDRESS_NAME}" \
    --project="${PROJECT_ID}" --global --quiet
fi

echo "=== Cleanup completed in --region=${REGION} for project=${PROJECT_ID} ==="
