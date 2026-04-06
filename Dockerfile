FROM python:3.11-slim AS base

LABEL maintainer="RareOncoGraph Team"
LABEL description="RareOncoGraph: Open Graph-Based Rare-Cancer Reasoning Engine"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir .

COPY . .

RUN pip install -e .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "rareoncograph.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]

# --- Frontend builder ---
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

# --- Production ---
FROM base AS production
COPY --from=frontend-builder /frontend/dist /app/frontend/dist
ENV API_DEBUG=false
CMD ["uvicorn", "rareoncograph.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
