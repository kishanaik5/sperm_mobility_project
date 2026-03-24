FROM python:3.10-slim AS build

RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --upgrade pip

# ── Layer 1: Base web/db/S3 deps (fast, ~30s) ────────────────────────
COPY requirements/base.txt base.txt
RUN pip install -r base.txt

# ── Layer 2: SharedBackend deps ───────────────────────────────────────
COPY SharedBackend/requirements.txt sb_requirements.txt
RUN pip install -r sb_requirements.txt

# ── Layer 3: PyTorch CPU-only wheels (~200MB instead of 670MB) ────────
# Using PyTorch's own CPU index drastically reduces download size
RUN pip install \
    torch==2.1.2 \
    torchvision==0.16.2 \
    torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cpu

# ── Layer 4: Remaining ML deps (ultralytics, opencv, deepsort) ────────
COPY requirements/ml.txt ml.txt
RUN pip install -r ml.txt

# ── Runtime stage (lean final image) ─────────────────────────────────
FROM python:3.10-slim AS runtime

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=build /usr/local/bin /usr/local/bin

COPY app app
COPY SharedBackend SharedBackend
COPY migrations migrations
COPY alembic.ini alembic.ini

COPY weights weights

ENV PYTHONPATH=/app/app:/app/SharedBackend/src

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
