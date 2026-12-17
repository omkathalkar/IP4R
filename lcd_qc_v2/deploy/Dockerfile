# IP4R LCD QC v2 — FastAPI + Uvicorn, CPU-only (no PyTorch required)
# Build & run from lcd_qc_v2/:
#   docker compose -f deploy/docker-compose.yml up --build -d
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        "numpy>=1.24.0" \
        "opencv-python-headless>=4.8.0" \
        "pyyaml>=6.0" \
        "scikit-image>=0.21.0" \
        "pandas>=2.0.0" \
        "openpyxl>=3.1.0" \
        "fastapi>=0.110.0" \
        "uvicorn[standard]>=0.27.0" \
        "python-multipart>=0.0.9"

COPY config/ config/
COPY data/golden_lcd.png data/rois.yaml data/
COPY src/ src/
COPY server/ server/
COPY scripts/ scripts/

VOLUME ["/app/data/jobs"]

EXPOSE 8084

CMD ["python", "-m", "server._main", "--host", "0.0.0.0", "--port", "8084"]
