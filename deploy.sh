#!/usr/bin/env bash
set -euo pipefail

# Deploy Real-Time Behavioral Fraud Detection Platform to Google Cloud.
# Enforces same-region co-location (--region=us-central1), Private Service Connect
# (PSC) / private worker networking (use_public_ips=false), low-cost GPU skip
# by default (DEPLOY_GPU_ENDPOINT=false), --quiet non-interactive gcloud calls,
# and zero hardcoded credentials.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR

_RAW_RESOURCE_PREFIX="${RESOURCE_PREFIX:-fraud-detection}"
RESOURCE_PREFIX="$(printf '%s' "${_RAW_RESOURCE_PREFIX}" | LC_ALL=C tr '[:upper:]' '[:lower:]' | LC_ALL=C sed -E 's/[^a-z0-9-]+/-/g; s/-+/-/g; s/^-+//; s/-+$//')"
PROJECT_ID="${PROJECT_ID:-${GOOGLE_CLOUD_PROJECT:-}}"
REGION="${REGION:-us-central1}"
WORKER_ZONE="${WORKER_ZONE:-us-central1-a}"
USE_PUBLIC_IPS="${USE_PUBLIC_IPS:-false}"
DRY_RUN="${DRY_RUN:-false}"
DEPLOY_GPU_ENDPOINT="${DEPLOY_GPU_ENDPOINT:-false}"
BUILD_MODE="${BUILD_MODE:-docker}"

NETWORK="${NETWORK:-${RESOURCE_PREFIX}-vpc}"
SUBNET_NAME="${SUBNET_NAME:-${RESOURCE_PREFIX}-subnet-${REGION}}"
SUBNET_CIDR="${SUBNET_CIDR:-10.28.0.0/24}"
SUBNETWORK="${SUBNETWORK:-regions/${REGION}/subnetworks/${SUBNET_NAME}}"

AR_REPO="${AR_REPO:-${RESOURCE_PREFIX}}"
STAGING_BUCKET="${STAGING_BUCKET:-}"
GCS_PREFIX="${GCS_PREFIX:-fraud-platform}"
FLEX_TEMPLATE_SPEC_GCS="${FLEX_TEMPLATE_SPEC_GCS:-}"
FLEX_IMAGE_URI="${FLEX_IMAGE_URI:-}"
DATAFLOW_JOB_PREFIX="${DATAFLOW_JOB_PREFIX:-${RESOURCE_PREFIX}-pipeline}"
DATAFLOW_JOB_NAME="${DATAFLOW_JOB_NAME:-${DATAFLOW_JOB_PREFIX}-$(date -u +%Y%m%d-%H%M%S)}"

CLOUD_RUN_SERVICE="${CLOUD_RUN_SERVICE:-${RESOURCE_PREFIX}-command-center}"
PUBSUB_TOPIC="${PUBSUB_TOPIC:-${RESOURCE_PREFIX}-events}"
PUBSUB_SUBSCRIPTION="${PUBSUB_SUBSCRIPTION:-${RESOURCE_PREFIX}-events-sub}"

PSC_APIS_ADDRESS_NAME="${PSC_APIS_ADDRESS_NAME:-${RESOURCE_PREFIX}-psc-apis-ip}"
PSC_APIS_IP="${PSC_APIS_IP:-10.28.250.10}"
_PSC_RULE_BASE="${RESOURCE_PREFIX//[^a-z0-9]/}"
if [[ -z "${_PSC_RULE_BASE}" || "${_PSC_RULE_BASE:0:1}" =~ [0-9] ]]; then
  _PSC_RULE_BASE="fraud"
fi
PSC_APIS_RULE_NAME="${PSC_APIS_RULE_NAME:-${_PSC_RULE_BASE:0:11}pscapisfr}"
PSC_ADDRESS_NAME="${PSC_ADDRESS_NAME:-${RESOURCE_PREFIX}-psc-ip}"
PSC_FORWARDING_RULE="${PSC_FORWARDING_RULE:-${RESOURCE_PREFIX}-psc-fr}"
PSC_TARGET_SERVICE_ATTACHMENT="${PSC_TARGET_SERVICE_ATTACHMENT:-}"

VERTEX_ENDPOINT_DISPLAY_NAME="${VERTEX_ENDPOINT_DISPLAY_NAME:-diffusion-gemma-26b-psc}"
HF_MODEL_ID="${HF_MODEL_ID:-nvidia/diffusiongemma-26B-A4B-it-NVFP4}"
VERTEX_MODEL_ID="${VERTEX_MODEL_ID:-}"
VERTEX_ENDPOINT_ID="${VERTEX_ENDPOINT_ID:-}"
VERTEX_MACHINE_TYPE="${VERTEX_MACHINE_TYPE:-g2-standard-12}"
VERTEX_ACCELERATOR="${VERTEX_ACCELERATOR:-type=nvidia-l4,count=1}"
DIFFUSION_GEMMA_ENDPOINT="${DIFFUSION_GEMMA_ENDPOINT:-}"
POLICY_RULES_FILE="${POLICY_RULES_FILE:-}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Deploys the Fraud Detection Platform in --region=us-central1 with private IP / PSC
networking and a Dataflow Flex Template.

Options:
  --project=PROJECT_ID          GCP project ID (or env PROJECT_ID)
  --region=us-central1          Enforced GCP region (must be us-central1)
  --worker-zone=ZONE            Dataflow worker zone (must be in us-central1-*)
  --network=NETWORK             VPC network name (default: ${NETWORK})
  --subnetwork=SUBNETWORK       VPC subnetwork path (default: ${SUBNETWORK})
  --use_public_ips=false        Must remain false (private IP / PSC enforced)
  --deploy-gpu-endpoint[=true|false]  Opt-in to Vertex AI GPU endpoint & regional PSC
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
    --worker-zone=*|--worker_zone=*) require_arg_value "${1%%=*}" "${1#*=}"; WORKER_ZONE="${1#*=}" ;;
    --worker-zone|--worker_zone) require_arg_value "$1" "${2:-}"; shift; WORKER_ZONE="$1" ;;
    --network=*) require_arg_value "${1%%=*}" "${1#*=}"; NETWORK="${1#*=}" ;;
    --network) require_arg_value "$1" "${2:-}"; shift; NETWORK="$1" ;;
    --subnetwork=*) require_arg_value "${1%%=*}" "${1#*=}"; SUBNETWORK="${1#*=}" ;;
    --subnetwork) require_arg_value "$1" "${2:-}"; shift; SUBNETWORK="$1" ;;
    --use_public_ips=*)
      require_arg_value "${1%%=*}" "${1#*=}"
      USE_PUBLIC_IPS="${1#*=}"
      if [[ "${USE_PUBLIC_IPS,,}" != "false" ]]; then
        echo "ERROR: Public IPs must remain disabled (use_public_ips must be false)." >&2
        exit 1
      fi
      ;;
    --use_public_ips)
      require_arg_value "$1" "${2:-}"
      shift
      USE_PUBLIC_IPS="$1"
      if [[ "${USE_PUBLIC_IPS,,}" != "false" ]]; then
        echo "ERROR: Public IPs must remain disabled (use_public_ips must be false)." >&2
        exit 1
      fi
      ;;
    --deploy-gpu-endpoint) DEPLOY_GPU_ENDPOINT="true" ;;
    --deploy-gpu-endpoint=*)
      require_arg_value "${1%%=*}" "${1#*=}"
      _gpu_flag_val="${1#*=}"
      case "${_gpu_flag_val,,}" in
        true|false) DEPLOY_GPU_ENDPOINT="${_gpu_flag_val,,}" ;;
        *)
          echo "ERROR: Option '--deploy-gpu-endpoint' must be 'true' or 'false' (got '${_gpu_flag_val}')." >&2
          exit 1
          ;;
      esac
      ;;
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
  echo "ERROR: Same-region co-location requires --region=us-central1 (got '${REGION}')." >&2
  exit 1
fi

if [[ ! "${WORKER_ZONE}" =~ ^us-central1-[a-z]$ ]]; then
  echo "ERROR: WORKER_ZONE must be within us-central1-* (got '${WORKER_ZONE}')." >&2
  exit 1
fi

if [[ "${USE_PUBLIC_IPS,,}" != "false" ]]; then
  echo "ERROR: Public IPs must remain disabled (USE_PUBLIC_IPS must be false)." >&2
  exit 1
fi

if [[ ! "${PSC_APIS_RULE_NAME}" =~ ^[a-z][a-z0-9]{0,19}$ ]]; then
  echo "ERROR: PSC_APIS_RULE_NAME must be 1-20 lowercase alphanumeric chars starting with a letter (got '${PSC_APIS_RULE_NAME}')." >&2
  exit 1
fi

if [[ -z "${NETWORK}" ]]; then
  echo "ERROR: NETWORK must be non-empty." >&2
  exit 1
fi

if [[ ! "${SUBNETWORK}" =~ ^(regions/us-central1/subnetworks/[a-z][a-z0-9-]*|https://www\.googleapis\.com/compute/v1/projects/[a-z][a-z0-9-]+/regions/us-central1/subnetworks/[a-z][a-z0-9-]+|[a-z][a-z0-9-]{1,62})$ ]]; then
  echo "ERROR: SUBNETWORK must be within us-central1 (got '${SUBNETWORK}')." >&2
  exit 1
fi
CLOUD_RUN_SUBNET="${SUBNETWORK##*/}"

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
DOCKER_BIN="${DOCKER_BIN:-$(resolve_cli_bin docker /usr/bin/docker)}"

run_cmd() {
  if is_truthy "${DRY_RUN}"; then
    echo "[DRY-RUN] $*"
    return 0
  fi
  "$@"
}

run_idempotent_create() {
  if is_truthy "${DRY_RUN}"; then
    echo "[DRY-RUN] $*"
    return 0
  fi
  local output=""
  local rc=0
  if output="$("$@" 2>&1)"; then
    [[ -n "${output}" ]] && echo "${output}"
    return 0
  else
    rc=$?
  fi
  if [[ "${output,,}" =~ already[[:space:]_-]?exists|alreadyexists|conflict|409 ]]; then
    echo "[INFO] Resource already exists (continuing idempotently): $*" >&2
    return 0
  fi
  echo "ERROR: Create command failed (exit ${rc}): $*" >&2
  [[ -n "${output}" ]] && echo "${output}" >&2
  return "${rc}"
}

echo "=== Deploying Fraud Detection Platform ==="
echo "  PROJECT_ID=${PROJECT_ID} --region=${REGION} --worker_zone=${WORKER_ZONE}"
echo "  Enforced Beam runtime options: --region=${REGION} --worker_zone=${WORKER_ZONE} --use_public_ips=false --network=${NETWORK} --subnetwork=${SUBNETWORK}"
echo "  DRY_RUN=${DRY_RUN} DEPLOY_GPU_ENDPOINT=${DEPLOY_GPU_ENDPOINT}"

# 1. VPC & Subnet with Private Google Access (required when --disable-public-ips is active)
run_idempotent_create "${GCLOUD_BIN}" compute networks create "${NETWORK}" \
  --project="${PROJECT_ID}" \
  --subnet-mode=custom \
  --bgp-routing-mode=regional \
  --quiet

run_idempotent_create "${GCLOUD_BIN}" compute networks subnets create "${SUBNET_NAME}" \
  --project="${PROJECT_ID}" \
  --network="${NETWORK}" \
  --region="${REGION}" \
  --range="${SUBNET_CIDR}" \
  --enable-private-ip-google-access \
  --quiet

# 2. Private Service Connect (PSC) for Google APIs (all-apis bundle; omit LB scheme flag)
run_idempotent_create "${GCLOUD_BIN}" compute addresses create "${PSC_APIS_ADDRESS_NAME}" \
  --project="${PROJECT_ID}" \
  --global \
  --purpose=PRIVATE_SERVICE_CONNECT \
  --network="${NETWORK}" \
  --addresses="${PSC_APIS_IP}" \
  --quiet

run_idempotent_create "${GCLOUD_BIN}" compute forwarding-rules create "${PSC_APIS_RULE_NAME}" \
  --project="${PROJECT_ID}" \
  --global \
  --network="${NETWORK}" \
  --address="${PSC_APIS_ADDRESS_NAME}" \
  --global-address \
  --target-google-apis-bundle=all-apis \
  --quiet

# 3. Artifact Registry Docker repo & GCS staging bucket (UBLA + PAP enforced, us-central1)
run_idempotent_create "${GCLOUD_BIN}" artifacts repositories create "${AR_REPO}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --repository-format=docker \
  --quiet

run_idempotent_create "${GCLOUD_BIN}" storage buckets create "gs://${STAGING_BUCKET}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --uniform-bucket-level-access \
  --public-access-prevention \
  --quiet

# 4. Pub/Sub Topic (--message-storage-policy-allowed-regions=us-central1) & Subscription (no --region)
run_idempotent_create "${GCLOUD_BIN}" pubsub topics create "${PUBSUB_TOPIC}" \
  --project="${PROJECT_ID}" \
  --message-retention-duration=1d \
  --message-storage-policy-allowed-regions="${REGION}" \
  --quiet

run_idempotent_create "${GCLOUD_BIN}" pubsub subscriptions create "${PUBSUB_SUBSCRIPTION}" \
  --project="${PROJECT_ID}" \
  --topic="${PUBSUB_TOPIC}" \
  --topic-project="${PROJECT_ID}" \
  --ack-deadline=30 \
  --message-retention-duration=1d \
  --quiet

# 5. Optional Vertex AI GPU Endpoint + Regional PSC Forwarding Rule (DEPLOY_GPU_ENDPOINT=false default)
USE_LOCAL_DIFFUSION_HARNESS="true"
if is_truthy "${DEPLOY_GPU_ENDPOINT}"; then
  USE_LOCAL_DIFFUSION_HARNESS="false"
  if is_truthy "${DRY_RUN}"; then
    PROJECT_NUMBER="${PROJECT_NUMBER:-000000000000}"
  else
    PROJECT_NUMBER="${PROJECT_NUMBER:-$("${GCLOUD_BIN}" projects describe "${PROJECT_ID}" --format="value(projectNumber)" --quiet)}"
  fi

  run_cmd "${GCLOUD_BIN}" ai endpoints create \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --display-name="${VERTEX_ENDPOINT_DISPLAY_NAME}" \
    --network="projects/${PROJECT_NUMBER}/global/networks/${NETWORK}" \
    --quiet

  if [[ -n "${PSC_TARGET_SERVICE_ATTACHMENT}" ]]; then
    run_idempotent_create "${GCLOUD_BIN}" compute addresses create "${PSC_ADDRESS_NAME}" \
      --project="${PROJECT_ID}" \
      --region="${REGION}" \
      --subnet="${CLOUD_RUN_SUBNET}" \
      --purpose=GCE_ENDPOINT \
      --quiet

    run_idempotent_create "${GCLOUD_BIN}" compute forwarding-rules create "${PSC_FORWARDING_RULE}" \
      --project="${PROJECT_ID}" \
      --region="${REGION}" \
      --network="${NETWORK}" \
      --address="${PSC_ADDRESS_NAME}" \
      --address-region="${REGION}" \
      --target-service-attachment="${PSC_TARGET_SERVICE_ATTACHMENT}" \
      --target-service-attachment-region="${REGION}" \
      --quiet
  fi

  DEPLOY_TARGET_ENDPOINT="${VERTEX_ENDPOINT_ID%:predict}"
  if [[ -z "${DEPLOY_TARGET_ENDPOINT}" && -n "${DIFFUSION_GEMMA_ENDPOINT}" && ! "${DIFFUSION_GEMMA_ENDPOINT}" =~ ^https?:// ]]; then
    DEPLOY_TARGET_ENDPOINT="${DIFFUSION_GEMMA_ENDPOINT%:predict}"
  fi

  if [[ -n "${DEPLOY_TARGET_ENDPOINT}" ]]; then
    if [[ -n "${VERTEX_MODEL_ID}" ]]; then
      if [[ ! "${VERTEX_MODEL_ID}" =~ ^([0-9]+|projects/[a-zA-Z0-9-]+/locations/us-central1/models/[A-Za-z0-9_-]+)$ ]]; then
        echo "ERROR: VERTEX_MODEL_ID must be a Vertex AI Model Registry ID (numeric or projects/.../locations/us-central1/models/...), not '${VERTEX_MODEL_ID}'." >&2
        exit 1
      fi
      DEPLOY_MODEL_ARG="${VERTEX_MODEL_ID}"
    elif is_truthy "${DRY_RUN}"; then
      DEPLOY_MODEL_ARG="<VERTEX_MODEL_ID>"
    else
      echo "ERROR: VERTEX_MODEL_ID (Vertex AI Model Registry ID for ${HF_MODEL_ID}) is required when deploying to '${DEPLOY_TARGET_ENDPOINT}'." >&2
      exit 1
    fi

    run_cmd "${GCLOUD_BIN}" ai endpoints deploy-model "${DEPLOY_TARGET_ENDPOINT}" \
      --project="${PROJECT_ID}" \
      --region="${REGION}" \
      --display-name="diffusion-gemma-26b-nvfp4" \
      --model="${DEPLOY_MODEL_ARG}" \
      --machine-type="${VERTEX_MACHINE_TYPE}" \
      --accelerator="${VERTEX_ACCELERATOR}" \
      --traffic-split=0=100 \
      --quiet
  fi
else
  echo "[INFO] Skipping Vertex AI GPU endpoint provisioning (DEPLOY_GPU_ENDPOINT=false; \$0 local DiffusionGemma harness active)."
fi

# 6. Build & push Dataflow Flex Template container image from Dockerfile.flex
if [[ "${BUILD_MODE}" == "cloudbuild" ]]; then
  CB_TMP="$(mktemp /tmp/cloudbuild-flex-XXXXXX.yaml)"
  trap 'rm -f "${CB_TMP}"' EXIT
  cat > "${CB_TMP}" <<YAML
steps:
- name: 'gcr.io/kaniko-project/executor:latest'
  args:
  - '--dockerfile=Dockerfile.flex'
  - '--context=dir://.'
  - '--destination=${FLEX_IMAGE_URI}'
  - '--cache=true'
YAML
  run_cmd "${GCLOUD_BIN}" builds submit "${SCRIPT_DIR}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --config="${CB_TMP}" \
    --quiet
else
  run_cmd "${DOCKER_BIN}" build -f "${SCRIPT_DIR}/Dockerfile.flex" -t "${FLEX_IMAGE_URI}" "${SCRIPT_DIR}"
  run_cmd "${DOCKER_BIN}" push "${FLEX_IMAGE_URI}"
fi

# 7. Build Dataflow Flex Template spec (gcloud dataflow flex-template build, private IPs / PSC enforced)
run_cmd "${GCLOUD_BIN}" dataflow flex-template build "${FLEX_TEMPLATE_SPEC_GCS}" \
  --project="${PROJECT_ID}" \
  --image="${FLEX_IMAGE_URI}" \
  --sdk-language=PYTHON \
  --metadata-file="${SCRIPT_DIR}/metadata.json" \
  --disable-public-ips \
  --network="${NETWORK}" \
  --subnetwork="${SUBNETWORK}" \
  --worker-zone="${WORKER_ZONE}" \
  --enable-streaming-engine \
  --staging-location="gs://${STAGING_BUCKET}/${GCS_PREFIX}/staging" \
  --temp-location="gs://${STAGING_BUCKET}/${GCS_PREFIX}/temp" \
  --quiet

# 8. Launch Dataflow Flex Template streaming job
# Note: sdk_container_image is declared in py_common_runtime_metadata.textproto for Runner v2 parity;
# --subnetwork is passed top-level and omitted from --parameters to avoid duplicate conflicts.
DF_PARAMETERS="sdk_container_image=${FLEX_IMAGE_URI},input_subscription=projects/${PROJECT_ID}/subscriptions/${PUBSUB_SUBSCRIPTION},output_dir=gs://${STAGING_BUCKET}/${GCS_PREFIX}/output,region=${REGION},use_public_ips=false,lgbm_model_path=/template/models/artifacts/lgbm_fraud_triage.txt"
if [[ -n "${DIFFUSION_GEMMA_ENDPOINT}" ]]; then
  DF_PARAMETERS="${DF_PARAMETERS},diffusion_gemma_endpoint=${DIFFUSION_GEMMA_ENDPOINT}"
fi
if [[ -n "${POLICY_RULES_FILE}" ]]; then
  DF_PARAMETERS="${DF_PARAMETERS},policy_rules_file=${POLICY_RULES_FILE}"
fi

run_cmd "${GCLOUD_BIN}" dataflow flex-template run "${DATAFLOW_JOB_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --worker-zone="${WORKER_ZONE}" \
  --template-file-gcs-location="${FLEX_TEMPLATE_SPEC_GCS}" \
  --disable-public-ips \
  --enable-streaming-engine \
  --network="${NETWORK}" \
  --subnetwork="${SUBNETWORK}" \
  --staging-location="gs://${STAGING_BUCKET}/${GCS_PREFIX}/staging" \
  --temp-location="gs://${STAGING_BUCKET}/${GCS_PREFIX}/temp" \
  --additional-experiments=enable_portable_runner \
  --additional-pipeline-options="use_public_ips=false,worker_zone=${WORKER_ZONE}" \
  --parameters="${DF_PARAMETERS}" \
  --quiet

# 9. Deploy Fraud Command Center UI to Cloud Run via root Dockerfile (CPU-only, private IAM, --subnet)
run_cmd "${GCLOUD_BIN}" run deploy "${CLOUD_RUN_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --source="${SCRIPT_DIR}" \
  --execution-environment=gen2 \
  --cpu=2 \
  --memory=1Gi \
  --port=8080 \
  --min-instances=0 \
  --max-instances=2 \
  --no-allow-unauthenticated \
  --ingress=all \
  --network="${NETWORK}" \
  --subnet="${CLOUD_RUN_SUBNET}" \
  --vpc-egress=private-ranges-only \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},USE_LOCAL_DIFFUSION_HARNESS=${USE_LOCAL_DIFFUSION_HARNESS}" \
  --quiet

echo "=== Deployment completed (--region=${REGION}, use_public_ips=false, DRY_RUN=${DRY_RUN}) ==="
