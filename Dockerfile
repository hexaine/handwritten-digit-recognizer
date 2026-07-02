# ─────────────────────────────────────────────────────────────────────────────
# Handwritten Digit Recognition API — Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Build:   docker build -t digit-recognizer:latest .
# Run:     docker run -p 8000:8000 digit-recognizer:latest
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Metadata
LABEL maintainer="NeuroNexus Team"
LABEL description="Handwritten Digit Recognition FastAPI Service"
LABEL version="1.0.0"

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# ── Set working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ────────────────────────────────────────────────
# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────────
COPY src/ ./src/
COPY deployment/ ./deployment/
COPY models/ ./models/

# ── Create placeholder dirs ────────────────────────────────────────────────────
RUN mkdir -p /app/models /app/plots /app/mlruns

# ── Environment ────────────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV TF_CPP_MIN_LOG_LEVEL=2

# ── Expose port ────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Health check ───────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# ── Entrypoint ─────────────────────────────────────────────────────────────────
CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
