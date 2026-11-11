"""Unit and dry-run configuration tests for Milestone M5 deployment artifacts."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_SH = REPO_ROOT / "deploy.sh"
CLEANUP_SH = REPO_ROOT / "cleanup_solution.sh"
DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERFILE_FLEX = REPO_ROOT / "Dockerfile.flex"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
GCLOUDIGNORE = REPO_ROOT / ".gcloudignore"
METADATA_JSON = REPO_ROOT / "metadata.json"
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
README_MD = REPO_ROOT / "README.md"

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxoxb-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(
        r"""(?:PASSWORD|SECRET|API_KEY|TOKEN)\s*=\s*['"]?[A-Za-z0-9_\-]{6,}['"]?""",
        re.IGNORECASE,
    ),
]


def _create_stub_bin_dir(
    tmp_path: Path,
    *,
    fail_delete_cmds: bool = False,
    fail_forwarding_rule_msg: str | None = None,
    mock_job_ids: list[str] | None = None,
    mock_endpoint_ids: list[str] | None = None,
) -> tuple[Path, Path]:
    """Create isolated stub CLI tools on PATH and return (stub_dir, calls_log)."""
    stub_dir = tmp_path / "stub_bin"
    stub_dir.mkdir(parents=True, exist_ok=True)
    calls_log = tmp_path / "mock_calls.log"
    calls_log.write_text("", encoding="utf-8")

    job_lines = "\\n".join(mock_job_ids or [])
    ep_lines = "\\n".join(mock_endpoint_ids or [])

    gcloud_script = f"""#!/usr/bin/env bash
echo "gcloud $*" >> "{calls_log}"
if [[ "$1 $2 $3" == "dataflow jobs list" ]]; then
  if [[ -n "{job_lines}" ]]; then
    printf "{job_lines}\\n"
  fi
  exit 0
fi
if [[ "$1 $2 $3" == "ai endpoints list" ]]; then
  if [[ -n "{ep_lines}" ]]; then
    printf "{ep_lines}\\n"
  fi
  exit 0
fi
if [[ "$1 $2 $3" == "ai endpoints describe" ]]; then
  echo "dm_001"
  exit 0
fi
if [[ "$1 $2" == "projects describe" ]]; then
  echo "123456789012"
  exit 0
fi
"""
    if fail_forwarding_rule_msg is not None:
        escaped_msg = fail_forwarding_rule_msg.replace('"', '\\"')
        gcloud_script += (
            'if [[ "$1 $2 $3" == "compute forwarding-rules create" ]]; then\n'
            f'  echo "{escaped_msg}" >&2\n'
            "  exit 1\n"
            "fi\n"
        )
    if fail_delete_cmds:
        gcloud_script += (
            'if [[ "$*" == *"delete"* || "$*" == *"cancel"* || "$*" == *"drain"* || "$*" == *"undeploy-model"* ]]; then\n'
            "  exit 1\n"
            "fi\n"
        )
    gcloud_script += "exit 0\n"

    gcloud_path = stub_dir / "gcloud"
    gcloud_path.write_text(gcloud_script, encoding="utf-8")
    gcloud_path.chmod(0o755)

    for tool in ("docker", "bq", "gsutil", "cbt"):
        exit_code = 1 if (fail_delete_cmds and tool in {"bq", "gsutil", "cbt"}) else 0
        tool_path = stub_dir / tool
        tool_path.write_text(
            f'#!/usr/bin/env bash\necho "{tool} $*" >> "{calls_log}"\nexit {exit_code}\n',
            encoding="utf-8",
        )
        tool_path.chmod(0o755)

    return stub_dir, calls_log


def _run_script(
    script_path: Path,
    stub_dir: Path,
    *,
    env_overrides: dict[str, str] | None = None,
    args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    env["GOOGLE_APPLICATION_CREDENTIALS"] = ""
    env.pop("GCLOUD_BIN", None)
    env.pop("DOCKER_BIN", None)
    env.pop("BQ_BIN", None)
    if env_overrides:
        for key, val in env_overrides.items():
            if val is None:
                env.pop(key, None)
            else:
                env[key] = val

    cmd = ["bash", str(script_path)]
    if args:
        cmd.extend(args)

    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_shell_scripts_pass_bash_syntax_executable_and_strict_mode() -> None:
    """Verify deploy.sh and cleanup_solution.sh are executable, pass bash -n, and use strict mode."""
    for script in (DEPLOY_SH, CLEANUP_SH):
        assert script.is_file(), f"Missing {script}"
        assert os.access(script, os.X_OK), f"{script.name} must be executable (+x)"
        txt = script.read_text(encoding="utf-8")
        assert txt.startswith("#!/usr/bin/env bash\n")
        assert "set -euo pipefail" in txt

        proc = subprocess.run(
            ["bash", "-n", str(script)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {script.name}: {proc.stderr}"


def test_zero_hardcoded_secrets_across_m5_artifacts() -> None:
    """Verify zero hardcoded keys, tokens, or credential assignments across all M5 artifacts."""
    for path in (
        DEPLOY_SH,
        CLEANUP_SH,
        DOCKERFILE,
        DOCKERFILE_FLEX,
        DOCKERIGNORE,
        GCLOUDIGNORE,
        METADATA_JSON,
        REQUIREMENTS_TXT,
        PYPROJECT_TOML,
        README_MD,
    ):
        content = path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            assert not pattern.search(content), f"Secret pattern {pattern.pattern} matched in {path.name}"


def test_deploy_sh_enforces_us_central1_psc_flex_and_gcloud_guardrails() -> None:
    """Verify deploy.sh contains verified us-central1, PSC, Flex Template, and gcloud flags."""
    txt = DEPLOY_SH.read_text(encoding="utf-8")
    assert "--use_public_ips=true" not in txt
    assert '--command="uvicorn' not in txt
    for required_token in (
        "us-central1",
        "--region=",
        "--worker-zone=",
        "--worker_zone=",
        "--use_public_ips=false",
        "use_public_ips=false",
        '--additional-pipeline-options="use_public_ips=false',
        "sdk_container_image=",
        "--disable-public-ips",
        "--network=",
        "--subnetwork=",
        "--subnet=",
        "gcloud dataflow flex-template",
        "compute addresses create",
        "forwarding-rules create",
        "--message-storage-policy-allowed-regions=",
        "--no-allow-unauthenticated",
        "--vpc-egress=private-ranges-only",
        "--cpu=2",
        "--memory=1Gi",
        "--quiet",
    ):
        assert required_token in txt, f"deploy.sh missing required token: {required_token}"
    assert "--load-balancing-scheme" not in txt


def test_cleanup_sh_enforces_us_central1_quiet_bounded_lists_and_safety() -> None:
    """Verify cleanup_solution.sh enforces regional scoping, bounded lists, and safe tokens."""
    txt = CLEANUP_SH.read_text(encoding="utf-8")
    assert "projects delete" not in txt
    assert "rm -rf /" not in txt
    assert "us-central1" in txt
    assert "--quiet" in txt
    assert "--limit=50" in txt
    assert "--limit=20" in txt
    assert "dataflow jobs list" in txt
    assert "dataflow jobs cancel" in txt
    assert "run services delete" in txt
    assert "pubsub subscriptions delete" in txt
    assert "pubsub topics delete" in txt
    assert "bigtable instances tables delete" in txt
    assert "storage rm" in txt


def test_metadata_json_schema_and_parameter_regexes() -> None:
    """Verify metadata.json structure, parameter alignment with pipeline CLI, and regexes."""
    meta = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    assert meta["name"]
    assert meta["description"]
    assert meta["sdkInfo"]["language"] == "PYTHON"

    params = {p["name"]: p for p in meta["parameters"]}
    expected_names = {
        "input_file",
        "input_subscription",
        "output_dir",
        "region",
        "subnetwork",
        "use_public_ips",
        "diffusion_gemma_endpoint",
        "lgbm_model_path",
        "policy_rules_file",
    }
    assert expected_names.issubset(params.keys())
    assert params["output_dir"]["isOptional"] is False
    assert params["region"]["defaultValue"] == "us-central1"
    assert params["use_public_ips"]["defaultValue"] == "false"
    assert "usePublicIps" in params["use_public_ips"]["label"]

    for name, param in params.items():
        for rx in param.get("regexes", []):
            compiled = re.compile(rx)
            assert compiled.fullmatch("") is None, f"Parameter {name} regex {rx} unexpectedly accepts empty string"

    input_rx = re.compile(params["input_file"]["regexes"][0])
    assert input_rx.fullmatch("gs://bucket/events/*.jsonl")
    assert input_rx.fullmatch("/tmp/in.ndjson")
    assert input_rx.fullmatch("events.jsonl")
    assert input_rx.fullmatch("./data/events.ndjson")
    assert input_rx.fullmatch("http://example.com/a.jsonl") is None
    assert input_rx.fullmatch("https://example.com/a.jsonl") is None
    assert input_rx.fullmatch("//example.com/a.jsonl") is None
    assert input_rx.fullmatch("/") is None

    region_rx = re.compile(params["region"]["regexes"][0])
    assert region_rx.fullmatch("us-central1")
    assert region_rx.fullmatch("europe-west1") is None

    pub_ip_rx = re.compile(params["use_public_ips"]["regexes"][0])
    assert pub_ip_rx.fullmatch("false")
    assert pub_ip_rx.fullmatch("true") is None

    psc_rx = re.compile(params["diffusion_gemma_endpoint"]["regexes"][0])
    assert psc_rx.fullmatch("https://10.28.0.15:8443/v1/predict")
    assert psc_rx.fullmatch("http://127.0.0.1:8000/predict")
    assert psc_rx.fullmatch("http://localhost:8080/v1/predict")
    assert psc_rx.fullmatch("https://ep.us-central1.p.googleapis.com/v1/predict")
    assert psc_rx.fullmatch("projects/my-proj/locations/us-central1/endpoints/123456789:predict")
    assert psc_rx.fullmatch("https://vllm.us-central1.psc/v1/predict")
    assert psc_rx.fullmatch("http://10.255.255.255:65535/predict")
    assert psc_rx.fullmatch("http://127.0.0.1:1/unreachable")
    for rejected in (
        "https://public-endpoint.example.com/predict",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "http://metadata.internal/computeMetadata/v1/",
        "http://foo.local/predict",
        "http://169.254.169.254/computeMetadata/v1/",
        "https://10.evil.com/predict",
        "https://10.28.0.15.evil.com/predict",
        "https://127.0.0.1.attacker.com/predict",
        "https://localhost.evil.com/predict",
        "https://foo.internal.evil.com/predict",
        "https://10.28.0.15:pass@evil.com/predict",
        "https://192.168.1.999/predict",
        "http://10.256.0.1/predict",
        "https://10.999.0.1/predict",
        "https://172.16.300.1/predict",
        "http://172.15.255.255/predict",
        "http://172.32.0.1/predict",
        "http://10.0.0.01/predict",
        "http://10.0.0.1:0/predict",
        "http://10.0.0.1:080/predict",
        "http://10.0.0.1:65536/predict",
        "https://10.0.0.1:99999/predict",
        "https://10.0.0.1:/predict",
        "projects/my-proj/locations/europe-west1/endpoints/123456789",
    ):
        assert psc_rx.fullmatch(rejected) is None, f"Unexpectedly matched {rejected}"

    for path_param in ("output_dir", "policy_rules_file"):
        path_rx = re.compile(params[path_param]["regexes"][0])
        assert path_rx.fullmatch("gs://bucket/fraud-platform/artifact")
        assert path_rx.fullmatch("/tmp/fraud_artifact")
        assert path_rx.fullmatch("/a")
        for bad_path in (
            "//evil.com/share",
            "///etc/passwd",
            "/",
            "gs://",
            "http://evil.com/share",
        ):
            assert path_rx.fullmatch(bad_path) is None, (
                f"{path_param} unexpectedly matched {bad_path}"
            )


def test_dockerfile_flex_directives_and_security() -> None:
    """Verify Dockerfile.flex packages Python 3.12, libgomp1, OMP_NUM_THREADS=1, GCP checks, and zero secrets."""
    df = DOCKERFILE_FLEX.read_text(encoding="utf-8")
    assert "gcr.io/dataflow-templates-base/python312-template-launcher-base" in df
    assert "libgomp1" in df
    assert "OMP_NUM_THREADS=1" in df
    assert "PYTHONPATH=/template" in df
    assert "FLEX_TEMPLATE_PYTHON_PY_FILE=/template/cart_promo_pipeline.py" in df
    assert "FLEX_TEMPLATE_PYTHON_REQUIREMENTS_FILE" not in df.replace(
        "Do NOT", ""
    ).replace("omit FLEX_TEMPLATE_PYTHON_REQUIREMENTS_FILE", "")
    for copied in ("requirements.txt", "cart_promo_pipeline.py", "fraud_platform/", "models/", "backend/"):
        assert f"COPY {copied}" in df
    for gcp_mod in ("apitools", "google.cloud.pubsub_v1", "google.cloud.storage", "GCSFileSystem"):
        assert gcp_mod in df
    assert not re.search(r"COPY\s+[^\n]*(\.env|service-account|\.pem|\.key)", df, re.IGNORECASE)


def test_root_dockerfile_dockerignore_and_gcp_deps() -> None:
    """Verify root Dockerfile, .dockerignore context pruning, and apache-beam[gcp]==2.77.0 pins."""
    assert DOCKERFILE.is_file()
    df = DOCKERFILE.read_text(encoding="utf-8")
    for token in (
        "FROM python:3.12-slim",
        "libgomp1",
        "COPY requirements.txt",
        "COPY load_generator.py",
        "COPY monitoring_app/",
        "COPY frontend/",
        "uvicorn",
        "monitoring_app.app:app",
        "${PORT:-8080}",
    ):
        assert token in df, f"Root Dockerfile missing {token}"

    assert DOCKERIGNORE.is_file()
    di = DOCKERIGNORE.read_text(encoding="utf-8")
    for rule in (
        ".venv/",
        ".git/",
        ".gcloudignore",
        "**/__pycache__/",
        "**/*.pyc",
        ".pytest_cache/",
        "tests/",
        "pipeline_output/",
        "frontend/*",
        "!frontend/dist/",
        "frontend/dist/*",
        "!frontend/dist/index.html",
        "!frontend/src/",
        "frontend/src/*",
        "!frontend/src/styles.css",
        "!frontend/src/app.js",
        ".env*",
        "**/.env*",
        "*.pem",
        "*.key",
        "*service-account*.json",
    ):
        assert rule in di, f".dockerignore missing rule: {rule}"

    assert "apache-beam[gcp]==2.77.0" in REQUIREMENTS_TXT.read_text(encoding="utf-8")
    assert '"apache-beam[gcp]==2.77.0"' in PYPROJECT_TOML.read_text(encoding="utf-8")


def _resolve_gcloud_bin() -> str | None:
    """Resolve a working gcloud CLI binary, skipping /snap/bin/gcloud (matches deploy.sh)."""
    env_bin = os.environ.get("GCLOUD_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    which_bin = shutil.which("gcloud")
    if which_bin and which_bin != "/snap/bin/gcloud":
        return which_bin
    fallback = Path.home() / "Downloads" / "google-cloud-sdk" / "bin" / "gcloud"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


def test_gcloudignore_rules_and_upload_file_list() -> None:
    """Verify .gcloudignore keeps Cloud Run/Flex build inputs, excludes dev/secret files, and overrides .gitignore dist/."""
    assert GCLOUDIGNORE.is_file(), "Missing root .gcloudignore required for gcloud run deploy --source"
    gi_text = GCLOUDIGNORE.read_text(encoding="utf-8")
    gi_lines = [line.strip() for line in gi_text.splitlines() if line.strip() and not line.strip().startswith("#")]

    # Must remain self-contained (do not #!include:.gitignore which ignores dist/).
    assert "#!include:.gitignore" not in gi_text
    assert "dist/" not in gi_lines, ".gcloudignore must not contain unanchored 'dist/' (use '/dist/' instead)"

    for rule in (
        ".gcloudignore",
        ".venv/",
        ".git/",
        "__pycache__/",
        "**/__pycache__/",
        "tests/",
        "pipeline_output/",
        ".env*",
        "**/.env*",
        "*.pem",
        "*.key",
        "*service-account*.json",
        "frontend/*",
        "!frontend/dist/",
        "frontend/dist/*",
        "!frontend/dist/index.html",
        "!frontend/src/",
        "frontend/src/*",
        "!frontend/src/styles.css",
        "!frontend/src/app.js",
    ):
        assert rule in gi_lines, f".gcloudignore missing exact rule: {rule}"

    required_repo_files = {
        "frontend/dist/index.html",
        "frontend/src/styles.css",
        "frontend/src/app.js",
        "models/artifacts/lgbm_fraud_triage.txt",
        "Dockerfile",
        "Dockerfile.flex",
        "requirements.txt",
    }
    for rel_path in required_repo_files:
        assert (REPO_ROOT / rel_path).is_file(), f"Required deployment file missing on disk: {rel_path}"

    gcloud_bin = _resolve_gcloud_bin()
    if gcloud_bin is None:
        pytest.skip("Non-snap gcloud binary not installed in environment")

    proc = subprocess.run(
        [gcloud_bin, "meta", "list-files-for-upload", "."],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"gcloud meta list-files-for-upload failed: {proc.stderr}"
    uploaded_files = {line.strip() for line in proc.stdout.splitlines() if line.strip()}

    missing = required_repo_files - uploaded_files
    assert not missing, f"gcloud upload list missing required files: {sorted(missing)}"

    forbidden_prefixes = (".venv/", ".git/", "tests/", "pipeline_output/")
    for uploaded in uploaded_files:
        assert not uploaded.startswith(forbidden_prefixes), f"Forbidden directory file in gcloud upload: {uploaded}"
        assert "__pycache__" not in uploaded.split("/"), f"__pycache__ leaked into gcloud upload: {uploaded}"
        name = Path(uploaded).name
        assert not name.startswith(".env"), f"Env file leaked into gcloud upload: {uploaded}"
        assert not name.endswith((".pem", ".key")), f"Key/cert leaked into gcloud upload: {uploaded}"
        assert not ("service-account" in name and name.endswith(".json")), (
            f"Service account JSON leaked into gcloud upload: {uploaded}"
        )


def test_psc_apis_rule_name_defaults_and_validation(tmp_path: Path) -> None:
    """Verify PSC_APIS_RULE_NAME defaults to valid 1-20 alphanumeric char name and rejects invalid names."""
    stub_dir, _ = _create_stub_bin_dir(tmp_path)
    proc = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "true"},
    )
    assert proc.returncode == 0, proc.stderr
    match = re.search(r"compute forwarding-rules create ([A-Za-z0-9_-]+)", proc.stdout)
    assert match is not None
    rule_name = match.group(1)
    assert re.fullmatch(r"[a-z][a-z0-9]{0,19}", rule_name), f"Invalid PSC rule name: {rule_name}"
    assert rule_name == "frauddetectpscapisfr"

    proc_upper = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "true",
            "RESOURCE_PREFIX": "FraudProd",
        },
    )
    assert proc_upper.returncode == 0, proc_upper.stderr
    assert "regions/us-central1/subnetworks/fraudprod-subnet-us-central1" in proc_upper.stdout
    assert "compute forwarding-rules create fraudprodpscapisfr " in proc_upper.stdout
    for line in proc_upper.stdout.splitlines():
        if line.startswith("[DRY-RUN]"):
            assert "FraudProd" not in line, f"Uppercase prefix leaked into deploy command: {line}"

    proc_cleanup_upper = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "true",
            "RESOURCE_PREFIX": "FraudProd",
            "CLEANUP_PSC_APIS": "true",
        },
    )
    assert proc_cleanup_upper.returncode == 0, proc_cleanup_upper.stderr
    assert "compute forwarding-rules delete fraudprodpscapisfr " in proc_cleanup_upper.stdout
    for line in proc_cleanup_upper.stdout.splitlines():
        if line.startswith("[DRY-RUN]"):
            assert "FraudProd" not in line, f"Uppercase prefix leaked into cleanup command: {line}"

    for bad_rule in ("fraud-detectionpscapisfr", "1startsdigit", "toolongpscapisrulename", "FraudUpperRule"):
        bad_deploy = _run_script(
            DEPLOY_SH,
            stub_dir,
            env_overrides={
                "PROJECT_ID": "test-fraud-proj",
                "DRY_RUN": "true",
                "PSC_APIS_RULE_NAME": bad_rule,
            },
        )
        assert bad_deploy.returncode != 0
        bad_cleanup = _run_script(
            CLEANUP_SH,
            stub_dir,
            env_overrides={
                "PROJECT_ID": "test-fraud-proj",
                "DRY_RUN": "true",
                "PSC_APIS_RULE_NAME": bad_rule,
            },
        )
        assert bad_cleanup.returncode != 0


@pytest.mark.parametrize(
    ("raw_prefix", "expected_prefix", "expected_psc_rule"),
    [
        ("FraudProd", "fraudprod", "fraudprodpscapisfr"),
        ("Fraud-Prod", "fraud-prod", "fraudprodpscapisfr"),
        ("Fraud_Prod", "fraud-prod", "fraudprodpscapisfr"),
        ("FraudProd-123", "fraudprod-123", "fraudprod12pscapisfr"),
        ("a", "a", "apscapisfr"),
        ("a" * 38, "a" * 38, ("a" * 11) + "pscapisfr"),
    ],
)
def test_resource_prefix_lowercase_normalization_across_all_resources(
    tmp_path: Path,
    raw_prefix: str,
    expected_prefix: str,
    expected_psc_rule: str,
) -> None:
    """Verify RESOURCE_PREFIX normalizes to lowercase RFC1035 across every derived deploy & cleanup resource."""
    stub_dir, _ = _create_stub_bin_dir(tmp_path)

    proc_deploy = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "true",
            "RESOURCE_PREFIX": raw_prefix,
            "DEPLOY_GPU_ENDPOINT": "true",
            "PSC_TARGET_SERVICE_ATTACHMENT": "projects/p/regions/us-central1/serviceAttachments/sa",
        },
    )
    assert proc_deploy.returncode == 0, proc_deploy.stderr
    d_out = proc_deploy.stdout

    expected_deploy_tokens = (
        f"compute networks create {expected_prefix}-vpc ",
        f"--network={expected_prefix}-vpc",
        f"compute networks subnets create {expected_prefix}-subnet-us-central1 ",
        f"--subnetwork=regions/us-central1/subnetworks/{expected_prefix}-subnet-us-central1",
        f"--subnet={expected_prefix}-subnet-us-central1",
        f"artifacts repositories create {expected_prefix} ",
        f"us-central1-docker.pkg.dev/test-fraud-proj/{expected_prefix}/flex-pipeline:latest",
        f"storage buckets create gs://test-fraud-proj-{expected_prefix}-us-central1 ",
        f"gs://test-fraud-proj-{expected_prefix}-us-central1/fraud-platform/templates/cart_promo_pipeline.json",
        f"pubsub topics create {expected_prefix}-events ",
        f"pubsub subscriptions create {expected_prefix}-events-sub ",
        f"dataflow flex-template run {expected_prefix}-pipeline-",
        f"run deploy {expected_prefix}-command-center ",
        f"compute addresses create {expected_prefix}-psc-apis-ip ",
        f"compute forwarding-rules create {expected_psc_rule} ",
        f"compute addresses create {expected_prefix}-psc-ip ",
        f"compute forwarding-rules create {expected_prefix}-psc-fr ",
    )
    for token in expected_deploy_tokens:
        assert token in d_out, f"deploy.sh missing normalized token {token!r} for {raw_prefix!r}"

    deploy_dry_lines = [line for line in d_out.splitlines() if line.startswith("[DRY-RUN]")]
    assert deploy_dry_lines
    if raw_prefix != expected_prefix:
        for line in deploy_dry_lines:
            assert raw_prefix not in line, f"Raw prefix {raw_prefix!r} leaked in deploy line: {line}"

    proc_cleanup = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "true",
            "RESOURCE_PREFIX": raw_prefix,
            "DELETE_STAGING_BUCKET": "true",
            "CLEANUP_CONTAINER_IMAGE": "true",
            "CLEANUP_GPU_ENDPOINT": "true",
            "CLEANUP_PSC_APIS": "true",
        },
    )
    assert proc_cleanup.returncode == 0, proc_cleanup.stderr
    c_out = proc_cleanup.stdout

    expected_cleanup_tokens = (
        f"--filter=name~^{expected_prefix}-pipeline ",
        f"run services delete {expected_prefix}-command-center ",
        f"pubsub subscriptions delete {expected_prefix}-events-sub ",
        f"pubsub topics delete {expected_prefix}-events ",
        f"--instance={expected_prefix}-hot-graph ",
        f"bigtable instances delete {expected_prefix}-hot-graph ",
        f"storage buckets delete gs://test-fraud-proj-{expected_prefix}-us-central1 ",
        f"artifacts docker images delete us-central1-docker.pkg.dev/test-fraud-proj/{expected_prefix}/flex-pipeline:latest ",
        f"compute forwarding-rules delete {expected_prefix}-psc-fr ",
        f"compute addresses delete {expected_prefix}-psc-ip ",
        f"compute forwarding-rules delete {expected_psc_rule} ",
        f"compute addresses delete {expected_prefix}-psc-apis-ip ",
    )
    for token in expected_cleanup_tokens:
        assert token in c_out, f"cleanup_solution.sh missing normalized token {token!r} for {raw_prefix!r}"

    cleanup_dry_lines = [line for line in c_out.splitlines() if line.startswith("[DRY-RUN]")]
    assert cleanup_dry_lines
    if raw_prefix != expected_prefix:
        for line in cleanup_dry_lines:
            assert raw_prefix not in line, f"Raw prefix {raw_prefix!r} leaked in cleanup line: {line}"


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "---",
        "!!!",
        "   ",
        "123prod",
        "日本語",
        "a" * 39,
    ],
)
def test_invalid_resource_prefix_rejected_while_help_succeeds(tmp_path: Path, bad_prefix: str) -> None:
    """Verify both deploy.sh and cleanup_solution.sh reject invalid RESOURCE_PREFIX values while --help exits 0."""
    stub_dir, _ = _create_stub_bin_dir(tmp_path)

    for script in (DEPLOY_SH, CLEANUP_SH):
        proc_bad = _run_script(
            script,
            stub_dir,
            env_overrides={
                "PROJECT_ID": "test-fraud-proj",
                "DRY_RUN": "true",
                "RESOURCE_PREFIX": bad_prefix,
            },
        )
        assert proc_bad.returncode == 1, f"{script.name} unexpectedly accepted {bad_prefix!r}: {proc_bad.stdout}"
        assert "ERROR: RESOURCE_PREFIX" in proc_bad.stderr

        proc_help = _run_script(
            script,
            stub_dir,
            env_overrides={
                "RESOURCE_PREFIX": bad_prefix,
            },
            args=["--help"],
        )
        assert proc_help.returncode == 0, f"{script.name} --help failed with {bad_prefix!r}: {proc_help.stderr}"


def test_deploy_sh_dry_run_with_mocked_gcloud_and_gpu_skip_default(tmp_path: Path) -> None:
    """Verify deploy.sh DRY_RUN=true exits 0, mutates nothing, and skips GPU by default."""
    stub_dir, calls_log = _create_stub_bin_dir(tmp_path)
    proc = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "true"},
    )
    assert proc.returncode == 0, proc.stderr
    assert calls_log.read_text(encoding="utf-8").strip() == ""
    out = proc.stdout
    assert "--region=us-central1" in out
    assert "--use_public_ips=false" in out
    assert "usePublicIps=false" not in out
    assert "--command=uvicorn" not in out
    assert "--disable-public-ips" in out
    assert "Skipping Vertex AI GPU endpoint provisioning" in out
    assert "ai endpoints create" not in out


def test_deploy_sh_dry_run_cli_flag_and_gpu_opt_in(tmp_path: Path) -> None:
    """Verify deploy.sh --dry-run and --deploy-gpu-endpoint opt-in emit Vertex AI + PSC commands."""
    stub_dir, calls_log = _create_stub_bin_dir(tmp_path)
    proc = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "PSC_TARGET_SERVICE_ATTACHMENT": "projects/p/regions/us-central1/serviceAttachments/sa",
            "DIFFUSION_GEMMA_ENDPOINT": "projects/test-fraud-proj/locations/us-central1/endpoints/999",
            "VERTEX_MODEL_ID": "123456789012",
        },
        args=["--dry-run", "--deploy-gpu-endpoint"],
    )
    assert proc.returncode == 0, proc.stderr
    assert calls_log.read_text(encoding="utf-8").strip() == ""
    assert "ai endpoints create" in proc.stdout
    assert "ai endpoints deploy-model" in proc.stdout
    assert "--model=123456789012" in proc.stdout
    assert "--machine-type=g2-standard-12" in proc.stdout
    assert "--accelerator=type=nvidia-l4,count=1" in proc.stdout
    assert "--target-service-attachment=" in proc.stdout

    # Reject HuggingFace slug passed as VERTEX_MODEL_ID
    bad_gpu = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DIFFUSION_GEMMA_ENDPOINT": "projects/test-fraud-proj/locations/us-central1/endpoints/999",
            "VERTEX_MODEL_ID": "nvidia/diffusiongemma-26B-A4B-it-NVFP4",
        },
        args=["--dry-run", "--deploy-gpu-endpoint"],
    )
    assert bad_gpu.returncode != 0

    proc_eq_true = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DIFFUSION_GEMMA_ENDPOINT": "projects/test-fraud-proj/locations/us-central1/endpoints/999:predict",
            "VERTEX_MODEL_ID": "123456789012",
        },
        args=["--dry-run", "--deploy-gpu-endpoint=true"],
    )
    assert proc_eq_true.returncode == 0, proc_eq_true.stderr
    assert "ai endpoints deploy-model projects/test-fraud-proj/locations/us-central1/endpoints/999 " in proc_eq_true.stdout
    assert "diffusion_gemma_endpoint=projects/test-fraud-proj/locations/us-central1/endpoints/999:predict" in proc_eq_true.stdout

    proc_eq_false = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DEPLOY_GPU_ENDPOINT": "true",
        },
        args=["--dry-run", "--deploy-gpu-endpoint=false"],
    )
    assert proc_eq_false.returncode == 0, proc_eq_false.stderr
    assert "Skipping Vertex AI GPU endpoint provisioning" in proc_eq_false.stdout
    assert "ai endpoints create" not in proc_eq_false.stdout


def test_deploy_sh_run_idempotent_create_conflict_vs_error(tmp_path: Path) -> None:
    """Verify run_idempotent_create continues on already-exists errors but fails fast on CLI/permission errors."""
    stub_ok, _ = _create_stub_bin_dir(
        tmp_path / "conflict",
        fail_forwarding_rule_msg="ERROR: (gcloud.compute.forwarding-rules.create) The resource already exists",
    )
    proc_ok = _run_script(
        DEPLOY_SH,
        stub_ok,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "false"},
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    stub_err, _ = _create_stub_bin_dir(
        tmp_path / "argerr",
        fail_forwarding_rule_msg="ERROR: (gcloud.compute.forwarding-rules.create) argument invalid",
    )
    proc_err = _run_script(
        DEPLOY_SH,
        stub_err,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "false"},
    )
    assert proc_err.returncode != 0
    assert "argument invalid" in proc_err.stderr


def test_deploy_sh_dry_run_false_mocked_cli_docker_and_cloudbuild(tmp_path: Path) -> None:
    """Verify deploy.sh DRY_RUN=false exercises docker and cloudbuild modes + GPU opt-in against mock CLI."""
    stub_docker, calls_docker = _create_stub_bin_dir(tmp_path / "docker_mode")
    proc_docker = _run_script(
        DEPLOY_SH,
        stub_docker,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "false",
            "BUILD_MODE": "docker",
            "SUBNETWORK": "regions/us-central1/subnetworks/custom-psc-subnet",
        },
    )
    assert proc_docker.returncode == 0, proc_docker.stderr
    calls_txt = calls_docker.read_text(encoding="utf-8")
    assert "docker build -f" in calls_txt
    assert "docker push" in calls_txt
    assert "dataflow flex-template build" in calls_txt
    assert "dataflow flex-template run" in calls_txt
    assert "use_public_ips=false,worker_zone=us-central1-a" in calls_txt
    assert "run deploy fraud-detection-command-center" in calls_txt
    assert "--subnet=custom-psc-subnet" in calls_txt
    assert "--command=" not in calls_txt

    stub_cb, calls_cb = _create_stub_bin_dir(tmp_path / "cb_mode")
    before_yaml = set(Path("/tmp").glob("cloudbuild-flex-*.yaml"))
    proc_cb = _run_script(
        DEPLOY_SH,
        stub_cb,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "false",
            "BUILD_MODE": "cloudbuild",
            "VERTEX_ENDPOINT_ID": "projects/test-fraud-proj/locations/us-central1/endpoints/999",
            "VERTEX_MODEL_ID": "123456789012",
        },
        args=["--deploy-gpu-endpoint"],
    )
    assert proc_cb.returncode == 0, proc_cb.stderr
    after_yaml = set(Path("/tmp").glob("cloudbuild-flex-*.yaml"))
    assert before_yaml == after_yaml
    cb_txt = calls_cb.read_text(encoding="utf-8")
    assert "projects describe test-fraud-proj" in cb_txt
    assert "ai endpoints deploy-model projects/test-fraud-proj/locations/us-central1/endpoints/999" in cb_txt
    assert "builds submit" in cb_txt


@pytest.mark.parametrize(
    ("env_overrides", "extra_args"),
    [
        ({"PROJECT_ID": "", "GOOGLE_CLOUD_PROJECT": "", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "REGION": "europe-west1", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "WORKER_ZONE": "us-east1-b", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "USE_PUBLIC_IPS": "true", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "SUBNETWORK": "regions/europe-west1/subnetworks/bad", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region=us-east1"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--use_public_ips=true"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--project"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--subnetwork"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--project", "--dry-run"]),
        ({"DRY_RUN": "true"}, ["--project="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--worker-zone="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--worker_zone="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--network="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--subnetwork="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--use_public_ips="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--deploy-gpu-endpoint="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--deploy-gpu-endpoint=invalid"]),
    ],
)
def test_deploy_sh_validation_failures(
    tmp_path: Path,
    env_overrides: dict[str, str],
    extra_args: list[str],
) -> None:
    """Verify deploy.sh fails fast cleanly on invalid inputs or missing flag values."""
    stub_dir, _ = _create_stub_bin_dir(tmp_path)
    proc = _run_script(DEPLOY_SH, stub_dir, env_overrides=env_overrides, args=extra_args)
    assert proc.returncode != 0
    assert "shift count out of range" not in proc.stderr


def test_cleanup_sh_dry_run_and_gpu_opt_in(tmp_path: Path) -> None:
    """Verify cleanup_solution.sh --dry-run exits 0, skips GPU by default, and supports opt-in."""
    stub_dir, calls_log = _create_stub_bin_dir(tmp_path)
    proc_default = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj"},
        args=["--dry-run"],
    )
    assert proc_default.returncode == 0, proc_default.stderr
    assert calls_log.read_text(encoding="utf-8").strip() == ""
    assert "Skipping Vertex AI GPU endpoint" in proc_default.stdout
    assert "--region=us-central1" in proc_default.stdout
    assert "dataflow jobs cancel" in proc_default.stdout
    assert "dataflow jobs drain" not in proc_default.stdout

    proc_drain = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj"},
        args=["--dry-run", "--drain"],
    )
    assert proc_drain.returncode == 0, proc_drain.stderr
    assert "dataflow jobs drain" in proc_drain.stdout
    assert "dataflow jobs cancel" not in proc_drain.stdout

    proc_gpu = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "CLEANUP_GPU_ENDPOINT": "true"},
        args=["--dry-run"],
    )
    assert proc_gpu.returncode == 0, proc_gpu.stderr
    assert "ai endpoints list" in proc_gpu.stdout
    assert "forwarding-rules delete" in proc_gpu.stdout
    assert "addresses delete" in proc_gpu.stdout


@pytest.mark.parametrize(
    ("env_overrides", "extra_args"),
    [
        ({"PROJECT_ID": "", "GOOGLE_CLOUD_PROJECT": "", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "REGION": "us-west1", "DRY_RUN": "true"}, []),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region=europe-west1"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--project"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region"]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--project", "--dry-run"]),
        ({"DRY_RUN": "true"}, ["--project="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--region="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--job-prefix="]),
        ({"PROJECT_ID": "test-proj", "DRY_RUN": "true"}, ["--service-name="]),
    ],
)
def test_cleanup_sh_validation_failures(
    tmp_path: Path,
    env_overrides: dict[str, str],
    extra_args: list[str],
) -> None:
    """Verify cleanup_solution.sh fails fast cleanly on missing PROJECT_ID, bad region, or missing flag values."""
    stub_dir, _ = _create_stub_bin_dir(tmp_path)
    proc = _run_script(CLEANUP_SH, stub_dir, env_overrides=env_overrides, args=extra_args)
    assert proc.returncode != 0
    assert "shift count out of range" not in proc.stderr


def test_cleanup_sh_idempotent_under_failing_deletes_and_active_jobs(tmp_path: Path) -> None:
    """Verify DRY_RUN=false --drain only drains (no cancel) and stays idempotent when deletes fail."""
    stub_dir, calls_log = _create_stub_bin_dir(
        tmp_path,
        fail_delete_cmds=True,
        mock_job_ids=["2026-11-11_12_00_00-998877"],
        mock_endpoint_ids=["1234567890"],
    )
    proc = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "REGION": "us-central1",
            "DRY_RUN": "false",
            "CLEANUP_GPU_ENDPOINT": "true",
        },
        args=["--drain"],
    )
    assert proc.returncode == 0, proc.stderr
    calls = calls_log.read_text(encoding="utf-8")
    assert "dataflow jobs list --project=test-fraud-proj --region=us-central1 --status=active" in calls
    assert "--limit=50" in calls
    assert "dataflow jobs drain 2026-11-11_12_00_00-998877 --project=test-fraud-proj --region=us-central1 --quiet" in calls
    assert "dataflow jobs cancel" not in calls
    assert "run services delete fraud-detection-command-center --project=test-fraud-proj --region=us-central1 --quiet" in calls
    assert "ai endpoints undeploy-model 1234567890 --deployed-model-id=dm_001" in calls
    assert "ai endpoints delete 1234567890" in calls
    assert "bq rm -f -t test-fraud-proj:fraud_cold_archive.cold_dispute_archive" in calls


def test_cleanup_sh_default_cancel_without_drain_and_custom_ar_repo(tmp_path: Path) -> None:
    """Verify DRY_RUN=false without --drain only cancels (no drain) and honors custom AR_REPO."""
    stub_dir, calls_log = _create_stub_bin_dir(
        tmp_path,
        mock_job_ids=["2026-11-11_12_00_00-112233"],
    )
    proc = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "REGION": "us-central1",
            "AR_REPO": "custom-fraud-repo",
            "DRY_RUN": "false",
        },
        args=["--cleanup-image"],
    )
    assert proc.returncode == 0, proc.stderr
    calls = calls_log.read_text(encoding="utf-8")
    assert "dataflow jobs cancel 2026-11-11_12_00_00-112233 --project=test-fraud-proj --region=us-central1 --quiet" in calls
    assert "dataflow jobs drain" not in calls
    assert "us-central1-docker.pkg.dev/test-fraud-proj/custom-fraud-repo/flex-pipeline:latest" in calls


def test_readme_documents_local_tests_deploy_and_cleanup() -> None:
    """Verify README.md documents pytest, deploy.sh, and cleanup_solution.sh."""
    txt = README_MD.read_text(encoding="utf-8")
    for token in (".venv/bin/pytest", "deploy.sh", "cleanup_solution.sh", "us-central1"):
        assert token in txt
