# Deployment Guide

## Prerequisites

- **Docker** ≥ 24.0 and **Docker Compose** ≥ 2.20
- **Python** ≥ 3.10 (for local development without Docker)
- 8 GB+ RAM recommended (16 GB for GPU training)
- 20 GB+ disk space for data and graph storage

---

## Quick Start (Docker Compose)

### 1. Clone and Configure

```bash
git clone https://github.com/your-org/rareoncograph.git
cd rareoncograph
cp .env.example .env
# Edit .env with your settings
```

### 2. Start All Services

```bash
docker compose up -d
```

This starts:
- **Neo4j** on ports 7474 (HTTP) and 7687 (Bolt)
- **Redis** on port 6379
- **RareOncoGraph API** on port 8000
- **Frontend** on port 5173

### 3. Verify

```bash
# Check all services are healthy
docker compose ps

# Run installation validation
docker compose exec api python -m scripts.validate_installation

# Access the API docs
open http://localhost:8000/docs
```

### 4. Seed Initial Data

```bash
docker compose exec api python -m scripts.seed_database
```

---

## Environment Variables

### Global Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `ENVIRONMENT` | `development` | Environment: development, staging, production, testing |
| `LOG_LEVEL` | `INFO` | Logging level: DEBUG, INFO, WARNING, ERROR |
| `LOG_FORMAT` | `json` | Log format: json, text |

### Neo4j

| Variable | Default | Description |
|----------|---------|-------------|
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt connection URI |
| `NEO4J_USERNAME` | `neo4j` | Database username |
| `NEO4J_PASSWORD` | `changeme` | Database password (**change in production**) |
| `NEO4J_DATABASE` | `rareoncograph` | Database name |
| `NEO4J_MAX_CONNECTIONS` | `50` | Connection pool size |
| `NEO4J_ENCRYPTED` | `false` | Enable TLS |

### Redis

| Variable | Default | Description |
|----------|---------|-------------|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `REDIS_PASSWORD` | (none) | Redis password |
| `REDIS_MAX_CONNECTIONS` | `20` | Connection pool size |

### API

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | Listen address |
| `API_PORT` | `8000` | Listen port |
| `API_WORKERS` | `4` | Uvicorn worker count |
| `API_SECRET_KEY` | (generated) | HMAC signing secret (**change in production**) |
| `API_RATE_LIMIT_PER_MINUTE` | `60` | Default rate limit |
| `API_DEBUG` | `false` | Debug mode |
| `API_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Allowed CORS origins |

### External APIs

| Variable | Default | Description |
|----------|---------|-------------|
| `NCBI_API_KEY` | (none) | NCBI E-utilities API key (recommended, increases rate limit) |
| `NCBI_EMAIL` | `rareoncograph@example.com` | Required by NCBI for identification |
| `GDC_RATE_LIMIT` | `10` | GDC API requests per second |
| `CIVIC_RATE_LIMIT` | `10` | CIViC API requests per second |

### Model Training

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DEVICE` | `auto` | Compute device: auto, cpu, cuda, mps |
| `MODEL_HIDDEN_DIM` | `256` | GNN hidden dimension |
| `MODEL_NUM_LAYERS` | `4` | GNN depth |
| `MODEL_LEARNING_RATE` | `0.001` | Initial learning rate |
| `MODEL_BATCH_SIZE` | `64` | Training batch size |
| `MODEL_EPOCHS` | `100` | Training epochs |

### Feature Flags

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_PRECLINICAL` | `true` | Enable DepMap/CCLE integration |
| `ENABLE_PEDIATRIC` | `true` | Enable pediatric data sources |
| `ENABLE_TRIALS` | `true` | Enable clinical trial matching |
| `ENABLE_CACHE` | `true` | Enable Redis caching |
| `ENABLE_WEBSOCKET` | `true` | Enable WebSocket endpoints |

---

## Neo4j Configuration

### Memory Tuning

The docker-compose.yml configures:

```yaml
NEO4J_dbms_memory_heap_initial__size: "512m"
NEO4J_dbms_memory_heap_max__size: "2g"
NEO4J_dbms_memory_pagecache_size: "1g"
```

**Production recommendations:**

| Parameter | Development | Production |
|-----------|-------------|------------|
| Heap initial | 512m | 4g |
| Heap max | 2g | 8g |
| Page cache | 1g | 4g+ (≥ size of graph data on disk) |
| Transaction memory | default | 4g |

### Plugins

Required Neo4j plugins (installed automatically in Docker):

- **APOC** — Utility procedures (data import, export, graph operations)
- **Graph Data Science (GDS)** — In-database graph algorithms (PageRank, community detection, node similarity)

### Indexes

Run after initial data load to create all indexes:

```bash
docker compose exec api python -m scripts.build_graph --mode indexes
```

---

## Redis Tuning

### Memory

```
maxmemory 512mb          # Development
maxmemory 2gb            # Production
maxmemory-policy allkeys-lru  # Evict least-recently-used when full
```

### Persistence

For production, enable AOF persistence:

```
appendonly yes
appendfsync everysec
```

---

## Production Deployment

### Security Checklist

- [ ] Change `NEO4J_PASSWORD` from default
- [ ] Set a strong `API_SECRET_KEY` (≥32 random bytes)
- [ ] Set `ENVIRONMENT=production`
- [ ] Set `API_DEBUG=false`
- [ ] Enable Neo4j TLS (`NEO4J_ENCRYPTED=true`)
- [ ] Set Redis password (`REDIS_PASSWORD`)
- [ ] Restrict `API_CORS_ORIGINS` to your domain
- [ ] Use HTTPS (terminate TLS at load balancer or reverse proxy)
- [ ] Remove default dev API key
- [ ] Enable firewall rules (only expose ports 443, 8000)
- [ ] Set up log aggregation
- [ ] Configure backup schedule for Neo4j and Redis

### Docker Production Build

```dockerfile
# Build production image
docker build --target production -t rareoncograph:latest .

# Or use docker compose with production overrides
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

### docker-compose.prod.yml

```yaml
version: "3.9"
services:
  neo4j:
    environment:
      NEO4J_AUTH: neo4j/${NEO4J_PASSWORD}
      NEO4J_dbms_memory_heap_max__size: "8g"
      NEO4J_dbms_memory_pagecache_size: "4g"
    deploy:
      resources:
        limits:
          memory: 16g

  redis:
    command: >
      redis-server
      --maxmemory 2gb
      --maxmemory-policy allkeys-lru
      --requirepass ${REDIS_PASSWORD}
      --appendonly yes
    deploy:
      resources:
        limits:
          memory: 4g

  api:
    environment:
      ENVIRONMENT: production
      API_DEBUG: "false"
      API_WORKERS: "8"
    deploy:
      replicas: 2
      resources:
        limits:
          memory: 4g
          cpus: "4"
```

### Reverse Proxy (NGINX)

```nginx
upstream rareoncograph_api {
    server api:8000;
}

server {
    listen 443 ssl;
    server_name api.rareoncograph.example.com;

    ssl_certificate /etc/ssl/certs/cert.pem;
    ssl_certificate_key /etc/ssl/private/key.pem;

    location / {
        proxy_pass http://rareoncograph_api;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location /ws {
        proxy_pass http://rareoncograph_api;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

---

## Data Setup

### Full Data Pipeline

```bash
# 1. Seed reference data (ontologies, genes, pathways)
python -m scripts.seed_database

# 2. Ingest TCGA rare-cancer data
python -m scripts.ingest_tcga --all-rare --include-donors

# 3. Ingest clinical evidence
python -m scripts.ingest_evidence --all-sources

# 4. Ingest literature
python -m scripts.ingest_literature --disease-codes ACC CHOL MESO PCPG THYM UVM UCS

# 5. Build the knowledge graph
python -m scripts.build_graph --mode full --validate --statistics

# 6. Train the GNN model (optional, requires GPU)
python -m scripts.train_model --phase pretrain --config config/pretrain.yaml
python -m scripts.train_model --phase finetune --resume checkpoints/pretrain_best.pt
```

---

## Monitoring

### Health Check Endpoint

```http
GET /api/v1/health
```

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "neo4j": "connected",
  "redis": "connected",
  "uptime_seconds": 3600
}
```

### Logging

Logs are written to:
- **stdout** — for Docker log collection
- **`logs/rareoncograph.log`** — structured JSON logs

Recommended log aggregation: ELK stack, Grafana Loki, or CloudWatch.

### Metrics

Prometheus metrics are exposed at `/metrics` when `ENABLE_PROFILING=true`:
- Request latency (p50, p95, p99)
- Request count by endpoint and status
- Neo4j query latency
- Redis cache hit/miss rate
- Active WebSocket connections

---

## Backup & Restore

### Neo4j Backup

```bash
# Online backup
docker compose exec neo4j neo4j-admin database dump rareoncograph --to-path=/backups/

# Restore
docker compose exec neo4j neo4j-admin database load rareoncograph --from-path=/backups/rareoncograph.dump
```

### Redis Backup

Redis RDB snapshots are stored in the `redis-data` volume. For manual backup:

```bash
docker compose exec redis redis-cli BGSAVE
docker cp rareoncograph-redis:/data/dump.rdb ./backups/redis_dump.rdb
```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| API returns 502 | Neo4j not ready | Wait for Neo4j health check; check `docker compose logs neo4j` |
| Slow graph queries | Missing indexes | Run `python -m scripts.build_graph --mode indexes` |
| OOM error during training | Insufficient GPU memory | Reduce `MODEL_BATCH_SIZE`, use gradient accumulation |
| Redis connection refused | Redis not started | Check `docker compose ps redis` |
| Import errors | Missing packages | Run `pip install -e ".[dev]"` |
