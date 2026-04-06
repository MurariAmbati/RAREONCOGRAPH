# API Guide

## Overview

The RareOncoGraph API is a FastAPI-based REST and WebSocket service providing programmatic access to graph queries, case analysis, evidence retrieval, and transfer reasoning. The API supports JSON request/response with OpenAPI documentation.

- **Base URL**: `http://localhost:8000/api/v1`
- **OpenAPI Docs**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

---

## Authentication

All API requests require an API key passed via the `X-API-Key` header.

```http
X-API-Key: rog_dev_xxxxxxxxxxxxxxxxxxxx
```

### Development Key

In development mode (`ENVIRONMENT=development`), a default API key is generated at startup and printed to logs. Use this for local testing.

### Creating API Keys

```http
POST /api/v1/auth/keys
Content-Type: application/json
X-API-Key: <admin-key>

{
  "name": "my-integration",
  "scopes": ["read", "analyze", "export"],
  "rate_limit_override": 120
}
```

**Response:**
```json
{
  "key": "rog_prod_xxxxxxxxxxxxxxxxxxxxxxxxxx",
  "name": "my-integration",
  "scopes": ["read", "analyze", "export"],
  "created_at": "2026-04-01T12:00:00Z",
  "rate_limit": 120
}
```

---

## Rate Limiting

- **Default**: 60 requests/minute per API key
- **Headers**: `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`
- **Exceeded**: HTTP 429 with `Retry-After` header

---

## Endpoints

### Case Analysis

#### `POST /api/v1/cases/analyze`

Submit a patient case for transfer-learning analysis.

**Request:**
```json
{
  "diagnosis": "ACC",
  "mutations": [
    {"gene": "BRAF", "variant": "V600E"},
    {"gene": "TP53", "variant": "R175H"}
  ],
  "cnvs": [
    {"gene": "CDKN2A", "event": "DEL"}
  ],
  "clinical_features": {
    "age": 45,
    "stage": "III",
    "anatomical_site": "adrenal_gland",
    "prior_treatments": ["mitotane"]
  },
  "options": {
    "top_k": 5,
    "include_evidence": true,
    "confidence_threshold": 0.3
  }
}
```

**Response:**
```json
{
  "analysis_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "case_summary": {
    "diagnosis": "Adrenocortical Carcinoma",
    "oncotree_code": "ACC",
    "mutations": ["BRAF V600E", "TP53 R175H"],
    "is_rare": true
  },
  "analog_recommendations": [
    {
      "rank": 1,
      "disease_name": "Skin Cutaneous Melanoma",
      "oncotree_code": "SKCM",
      "analog_type": "pathway",
      "confidence": 0.78,
      "similarity_scores": {
        "pathway": 0.85,
        "biomarker": 0.72,
        "lineage": 0.31
      },
      "rationale": "Shared BRAF/MAPK pathway activation; high pathway similarity"
    }
  ],
  "treatment_hypotheses": [
    {
      "drug": "vemurafenib",
      "evidence_tier": "curated_transferred",
      "amp_tier": "tier_iic",
      "direction": "supports_sensitivity",
      "confidence": 0.72,
      "source_disease": "Melanoma (SKCM)",
      "evidence_chain": [
        {"source": "CIViC", "id": "EID:1234", "description": "BRAF V600E predicts response to vemurafenib in melanoma"},
        {"source": "PubMed", "pmid": "34567890", "title": "BRAF inhibition in ACC: case series"}
      ]
    }
  ],
  "warnings": [
    "No direct randomized trial evidence for BRAF inhibitors in ACC"
  ],
  "elapsed_seconds": 2.34
}
```

#### `GET /api/v1/cases/{analysis_id}`

Retrieve a previously-submitted case analysis.

#### `GET /api/v1/cases/{analysis_id}/evidence`

Get detailed evidence grounding for an analysis.

---

### Graph Exploration

#### `GET /api/v1/graph/diseases`

List all diseases in the graph.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rare_only` | bool | `false` | Filter to rare cancers only |
| `pediatric_only` | bool | `false` | Filter to pediatric cancers |
| `search` | string | | Free-text search |
| `limit` | int | 50 | Max results |
| `offset` | int | 0 | Pagination offset |

**Response:**
```json
{
  "total": 142,
  "items": [
    {
      "id": "disease_acc_...",
      "primary_name": "Adrenocortical Carcinoma",
      "oncotree_code": "ACC",
      "is_rare": true,
      "is_pediatric": false,
      "node_count": 1247
    }
  ]
}
```

#### `GET /api/v1/graph/diseases/{disease_id}/subgraph`

Get the local subgraph surrounding a disease.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `depth` | int | 2 | Hop depth from center |
| `node_types` | string[] | all | Node types to include |
| `edge_types` | string[] | all | Edge types to include |
| `max_nodes` | int | 200 | Maximum nodes in response |

#### `GET /api/v1/graph/genes/{symbol}`

Get gene details and connections.

#### `GET /api/v1/graph/variants`

Search for variants by gene, name, or HGVS notation.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `gene` | string | Gene symbol filter |
| `name` | string | Variant name (e.g., V600E) |
| `hgvs` | string | HGVS notation search |

#### `GET /api/v1/graph/statistics`

Get graph-wide statistics.

**Response:**
```json
{
  "total_nodes": 245891,
  "total_edges": 1893247,
  "node_counts": {
    "disease": 142,
    "gene": 19824,
    "variant": 87412,
    "evidence_statement": 34521,
    "paper": 52341
  },
  "edge_counts": {
    "harbors": 234567,
    "supports": 34521,
    "similar_to": 8934
  },
  "schema_version": "2.0.0",
  "last_updated": "2026-04-01T08:00:00Z"
}
```

---

### Evidence

#### `GET /api/v1/evidence/search`

Search evidence statements.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `gene` | string | Gene symbol |
| `variant` | string | Variant name |
| `disease` | string | Disease code |
| `source` | string | Evidence source (civic, clinvar, etc.) |
| `tier` | string | Minimum evidence tier |
| `direction` | string | Evidence direction filter |
| `limit` | int | Max results (default: 50) |

#### `GET /api/v1/evidence/{evidence_id}`

Get a single evidence statement with full details.

#### `GET /api/v1/evidence/for-disease/{disease_code}`

Get all evidence for a specific disease.

---

### Transfer Reasoning

#### `POST /api/v1/transfer/analogs`

Find analog cancers for a given disease.

**Request:**
```json
{
  "disease_code": "ACC",
  "biomarkers": ["BRAF V600E"],
  "top_k": 10,
  "similarity_views": ["pathway", "biomarker", "lineage"]
}
```

#### `POST /api/v1/transfer/hypotheses`

Generate treatment transfer hypotheses.

**Request:**
```json
{
  "disease_code": "ACC",
  "donor_disease": "SKCM",
  "biomarkers": ["BRAF V600E"],
  "include_preclinical": true
}
```

---

### Ontology

#### `GET /api/v1/ontology/resolve`

Resolve a disease name or code to unified identity.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `query` | string | Free-text disease name or code |
| `system` | string | Ontology system hint (oncotree, ncit, orphanet) |

#### `GET /api/v1/ontology/map`

Get cross-ontology mappings for a disease code.

---

### Literature

#### `POST /api/v1/literature/search`

Search literature for a topic.

**Request:**
```json
{
  "query": "adrenocortical carcinoma BRAF",
  "max_results": 50,
  "sources": ["pubmed", "europepmc"],
  "date_from": "2020-01-01"
}
```

#### `GET /api/v1/literature/for-variant/{gene}/{variant}`

Get literature mentioning a specific variant.

---

### Disease Packs

#### `GET /api/v1/disease-packs`

List all available disease packs.

#### `GET /api/v1/disease-packs/{pack_id}`

Get full disease pack details (drivers, treatments, trials, references).

---

### Benchmarks

#### `POST /api/v1/benchmarks/run`

Trigger a benchmark run (admin only).

#### `GET /api/v1/benchmarks/results`

Get historical benchmark results.

---

### Visualization

#### `GET /api/v1/visualization/subgraph`

Get a visualizable subgraph (node positions, colors, grouping).

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `center` | string | Center node ID |
| `depth` | int | Traversal depth |
| `layout` | string | Layout algorithm (force, radial, hierarchical) |

---

## WebSocket Protocol

### Connection

```
ws://localhost:8000/ws?api_key=rog_dev_xxx
```

### Message Format

All WebSocket messages use JSON:

```json
{
  "type": "request",
  "id": "msg-001",
  "action": "analyze_case",
  "payload": { ... }
}
```

### Streaming Case Analysis

The WebSocket supports streaming results for long-running case analysis:

```json
// Client sends:
{"type": "request", "id": "1", "action": "analyze_case", "payload": {...}}

// Server streams:
{"type": "progress", "id": "1", "stage": "resolving_diagnosis", "progress": 0.1}
{"type": "progress", "id": "1", "stage": "finding_analogs", "progress": 0.4}
{"type": "progress", "id": "1", "stage": "grounding_evidence", "progress": 0.7}
{"type": "result", "id": "1", "payload": { /* full result */ }}
```

### Supported Actions

| Action | Description |
|--------|-------------|
| `analyze_case` | Full case analysis with streaming progress |
| `search_graph` | Real-time graph search with typeahead |
| `subscribe_updates` | Subscribe to graph update notifications |

---

## Error Codes

| HTTP Code | Error Code | Description |
|-----------|------------|-------------|
| 400 | `INVALID_REQUEST` | Malformed request body |
| 400 | `INVALID_GENE` | Unknown gene symbol |
| 400 | `INVALID_DISEASE` | Unknown disease code |
| 401 | `UNAUTHORIZED` | Missing or invalid API key |
| 403 | `FORBIDDEN` | Insufficient scope for requested operation |
| 404 | `NOT_FOUND` | Resource not found |
| 404 | `DISEASE_NOT_FOUND` | Disease not in graph |
| 404 | `PACK_NOT_FOUND` | Disease pack not found |
| 409 | `CONFLICT` | Resource already exists |
| 422 | `VALIDATION_ERROR` | Request validation failed |
| 429 | `RATE_LIMITED` | Rate limit exceeded |
| 500 | `INTERNAL_ERROR` | Server error |
| 502 | `NEO4J_ERROR` | Neo4j connectivity failure |
| 502 | `REDIS_ERROR` | Redis connectivity failure |
| 503 | `SERVICE_UNAVAILABLE` | System not ready (starting up) |

### Error Response Format

```json
{
  "error": {
    "code": "INVALID_GENE",
    "message": "Gene symbol 'BRAFV600E' not recognized. Did you mean 'BRAF'?",
    "details": {
      "field": "mutations[0].gene",
      "suggestions": ["BRAF"]
    }
  },
  "request_id": "req_abc123"
}
```

---

## Pagination

All list endpoints support cursor-based pagination:

```json
{
  "items": [...],
  "total": 1234,
  "limit": 50,
  "offset": 0,
  "has_more": true
}
```

Use `limit` and `offset` query parameters to navigate pages.

---

## CORS

In development, CORS is enabled for:
- `http://localhost:3000`
- `http://localhost:5173`

Configure additional origins via the `API_CORS_ORIGINS` environment variable.
