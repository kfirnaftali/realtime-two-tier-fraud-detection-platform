# Dataflow Flex Template & Runner v2 Worker Image
# Base: Python 3.12 + Apache Beam 2.77.0 + /opt/google/dataflow/python_template_launcher
# Note: If Cloud Build hits OCI zstd layer unpack errors on older Docker daemons,
# pin tag :20260901-RC00 instead of :latest.
FROM gcr.io/dataflow-templates-base/python312-template-launcher-base:latest

# System OpenMP runtime required by lightgbm==4.7.0 (lib_lightgbm.so -> libgomp.so.1).
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Deterministic runtime & single-thread CPU math/OpenMP settings (no hardcoded secrets).
# Intentionally omit FLEX_TEMPLATE_PYTHON_REQUIREMENTS_FILE so internet-isolated PSC
# workers (--use_public_ips=false) do not attempt outbound PyPI installs at startup.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONPATH=/template \
    FLEX_TEMPLATE_PYTHON_PY_FILE=/template/cart_promo_pipeline.py

WORKDIR /template

# Install pinned Python dependencies first for layer caching.
COPY requirements.txt /template/requirements.txt
RUN pip install --no-cache-dir -r /template/requirements.txt && \
    pip check

# Copy pipeline entrypoint, schemas, models (incl. <50 MB LightGBM artifact), and backend modules.
COPY cart_promo_pipeline.py /template/cart_promo_pipeline.py
COPY fraud_platform/ /template/fraud_platform/
COPY models/ /template/models/
COPY backend/ /template/backend/

# Build-time verification of native LightGBM shared library, Beam SDK, and packaged modules.
RUN ldconfig && \
    python -c "import apache_beam, apitools, google.cloud.pubsub_v1, google.cloud.storage, lightgbm, pydantic, numpy, sklearn, fraud_platform.schemas, models.lgbm_trainer; from apache_beam.io.gcp.gcsfilesystem import GCSFileSystem; from pathlib import Path; assert GCSFileSystem is not None; assert Path('/template/models/artifacts/lgbm_fraud_triage.txt').is_file()"

# Preserve base image ENTRYPOINT (/opt/google/dataflow/python_template_launcher).
