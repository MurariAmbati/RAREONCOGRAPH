# Contributing to RareOncoGraph

Thank you for your interest in contributing to RareOncoGraph! This document covers code style, development workflow, testing requirements, and module conventions.

---

## Getting Started

### Development Setup

```bash
# Clone the repository
git clone https://github.com/your-org/rareoncograph.git
cd rareoncograph

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

# Install in development mode with all extras
pip install -e ".[dev,test,docs]"

# Start infrastructure services
docker compose up -d neo4j redis

# Verify installation
python -m scripts.validate_installation
```

### Prerequisites

- Python ≥ 3.10
- Docker and Docker Compose
- Git
- A working Neo4j instance (via Docker or standalone)
- (Optional) NVIDIA GPU with CUDA for model training

---

## Code Style

### Python

- **Formatter**: `ruff format` (line length 99, Black-compatible)
- **Linter**: `ruff check` with the project's `pyproject.toml` configuration
- **Type hints**: Required for all public function signatures. Use `from __future__ import annotations` in every file.
- **Import ordering**: `isort`-compatible (stdlib → third-party → local), enforced via ruff

### Naming Conventions

| Element | Convention | Example |
|---------|-----------|---------|
| Modules | `snake_case.py` | `case_mapper.py` |
| Classes | `PascalCase` | `GraphBuilder` |
| Functions/methods | `snake_case` | `compute_similarity` |
| Constants | `UPPER_SNAKE_CASE` | `NCI_RARE_INCIDENCE_THRESHOLD` |
| Type aliases | `PascalCase` | `NodeId`, `ConfidenceScore` |
| Private methods | Leading underscore | `_resolve_internal` |
| Enums | `PascalCase` class, `UPPER_SNAKE_CASE` values | `NodeType.DISEASE` |

### Docstrings

Use Google-style docstrings for public classes and functions:

```python
def compute_similarity(
    disease_a: str,
    disease_b: str,
    views: list[str] | None = None,
) -> float:
    """Compute multi-view similarity between two diseases.

    Args:
        disease_a: OncoTree code of the first disease.
        disease_b: OncoTree code of the second disease.
        views: Similarity views to include. Defaults to all views.

    Returns:
        Aggregate similarity score in [0, 1].

    Raises:
        DiseaseNotFoundError: If either disease is not in the graph.
    """
```

### File Structure

Every Python file should follow:

```python
"""Module docstring explaining purpose."""

from __future__ import annotations

# stdlib imports
import logging
from pathlib import Path

# third-party imports
from pydantic import BaseModel

# local imports
from rareoncograph.constants import NodeType

logger = logging.getLogger(__name__)


# Constants (if any)
DEFAULT_BATCH_SIZE = 100


# Classes and functions
class MyClass:
    ...
```

---

## Module Conventions

### Adding a New Adapter

1. Create a new file in `rareoncograph/adapters/<category>/`
2. Inherit from `BaseAdapter` in `rareoncograph/adapters/base.py`
3. Implement required async methods: `fetch_all()`, `fetch_by_id()`, `health_check()`
4. Use the rate limiter: `from rareoncograph.adapters.rate_limiter import RateLimiter`
5. Add the data source to `DataSource` enum in `constants.py`
6. Add settings class in `config/settings.py`
7. Write unit tests in `tests/unit/adapters/`

### Adding a New Node Type

1. Add the type to `NodeType` enum in `constants.py`
2. Define the `NodeSchema` in `graph_builder/node_types.py`
3. Add merge rules for deduplication
4. Update the schema version in `graph_builder/schema.py`
5. Add corresponding type in `types.py` if needed
6. Write tests for ID generation and merge behavior

### Adding a New Edge Type

1. Add to `EdgeType` enum in `constants.py`
2. Define source→target constraints in `graph_builder/edge_types.py`
3. Implement weight computation function
4. Add to schema version
5. Write constraint tests

### Adding a New Disease Pack

1. Create `rareoncograph/disease_packs/packs/<code>.yaml`
2. Follow the schema in `base_pack.py`
3. Register in `pack_registry.py`
4. Add tests in `tests/unit/disease_packs/`

---

## Pull Request Process

### Branch Naming

```
feature/<short-description>
bugfix/<issue-number>-<short-description>
docs/<topic>
refactor/<module>-<description>
```

### PR Workflow

1. **Fork** or create a feature branch from `main`
2. **Implement** your changes with tests
3. **Run checks locally**:
   ```bash
   ruff check .
   ruff format --check .
   pytest tests/unit/ -x -q
   ```
4. **Push** and open a PR against `main`
5. Fill out the PR template completely
6. Wait for **CI to pass** and **one approval**
7. Squash-merge when ready

### PR Template

```markdown
## Description
Brief description of changes.

## Type
- [ ] Feature
- [ ] Bug fix
- [ ] Documentation
- [ ] Refactor
- [ ] Test

## Changes
- Changed X in module Y
- Added new adapter for Z

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests pass
- [ ] Manual testing done

## Checklist
- [ ] Code follows project style guide
- [ ] Type hints added for new public functions
- [ ] Docstrings added for new public classes/functions
- [ ] No new linter warnings
- [ ] Updated CHANGELOG.md if user-facing
```

---

## Testing Requirements

### Test Structure

```
tests/
├── conftest.py           # Shared fixtures
├── unit/                 # Fast, no external deps
│   ├── adapters/
│   ├── case_mapper/
│   ├── evidence/
│   ├── graph_builder/
│   ├── transfer/
│   └── utils/
└── integration/          # Requires Neo4j/Redis
    ├── api/
    ├── graph_builder/
    └── pipelines/
```

### Writing Tests

- Use `pytest` with `pytest-asyncio` for async tests
- Use fixtures from `conftest.py` for common setup
- Unit tests must not require Neo4j, Redis, or network access
- Integration tests are marked with `@pytest.mark.integration`

### Running Tests

```bash
# Unit tests only (fast, no services needed)
pytest tests/unit/ -x -q

# Integration tests (requires Docker services running)
pytest tests/integration/ -x -q

# Full suite with coverage
pytest --cov=rareoncograph --cov-report=html

# Specific module
pytest tests/unit/graph_builder/ -v
```

### Coverage Requirements

- **Overall**: ≥ 80% line coverage
- **New code**: 100% coverage for new public functions
- **Critical paths** (transfer reasoning, evidence scoring): ≥ 90%

### Test Fixtures

Common fixtures in `conftest.py`:

```python
@pytest.fixture
def sample_disease_identity():
    """A test DiseaseIdentity for ACC."""
    ...

@pytest.fixture
def mock_neo4j_driver():
    """Mock Neo4j async driver."""
    ...

@pytest.fixture
def sample_evidence_statement():
    """A test EvidenceStatement from CIViC."""
    ...
```

---

## Commit Message Format

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <short description>

<optional body>

<optional footer(s)>
```

### Types

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `style` | Formatting, no code change |
| `refactor` | Code restructure, no feature/fix |
| `test` | Adding or updating tests |
| `chore` | Build process, dependency updates |
| `perf` | Performance improvement |

### Examples

```
feat(transfer): add MC-dropout uncertainty quantification

Implements Monte Carlo dropout for inference-time uncertainty
estimation. Configurable via MODEL_MC_DROPOUT_SAMPLES.

Closes #42
```

```
fix(adapters): handle CIViC API timeout gracefully

Add exponential backoff retry with 3 max attempts when the CIViC
GraphQL API returns a gateway timeout.

Fixes #87
```

---

## CI Pipeline

The CI pipeline runs on every PR:

1. **Lint**: `ruff check .`
2. **Format check**: `ruff format --check .`
3. **Type check**: `pyright` (informational, not blocking)
4. **Unit tests**: `pytest tests/unit/ --cov`
5. **Integration tests**: Spins up Neo4j + Redis via Docker, runs `pytest tests/integration/`
6. **Security scan**: `pip-audit` for known vulnerabilities  

---

## Release Process

1. Update version in `rareoncograph/version.py`
2. Update `CHANGELOG.md` with new version section
3. Create a release PR, merge to `main`
4. Tag the release: `git tag v0.x.0`
5. Push tag to trigger release workflow
6. Docker image is built and pushed automatically

---

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for design questions
- Check existing issues before creating new ones
