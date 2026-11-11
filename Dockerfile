# Cloud Run Command Center UI Image (CPU-only, private VPC egress)
FROM python:3.12-slim

# System OpenMP runtime required by lightgbm==4.7.0 (lib_lightgbm.so -> libgomp.so.1).
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    ldconfig

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONPATH=/app \
    PORT=8080

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    pip check

COPY load_generator.py /app/load_generator.py
COPY fraud_platform/ /app/fraud_platform/
COPY models/ /app/models/
COPY backend/ /app/backend/
COPY monitoring_app/ /app/monitoring_app/
COPY frontend/ /app/frontend/

RUN python -c "import monitoring_app.app, lightgbm; from pathlib import Path; assert Path('/app/frontend/dist/index.html').is_file(); assert Path('/app/models/artifacts/lgbm_fraud_triage.txt').is_file()"

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn monitoring_app.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
