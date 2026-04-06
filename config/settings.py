"""
Central settings management for RareOncoGraph.

Uses pydantic-settings to load configuration from environment variables and .env files.
All configuration is validated at startup to prevent runtime configuration errors.
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class LogFormat(str, Enum):
    JSON = "json"
    TEXT = "text"


class DeviceMode(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class Neo4jSettings(BaseSettings):
    """Neo4j graph database connection settings."""

    model_config = SettingsConfigDict(env_prefix="NEO4J_")

    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: SecretStr = SecretStr("changeme")
    database: str = "rareoncograph"
    max_connections: int = Field(default=50, ge=1, le=200)
    connection_timeout: int = Field(default=30, ge=5, le=120)
    encrypted: bool = False
    trust: str = "TRUST_ALL_CERTIFICATES"


class RedisSettings(BaseSettings):
    """Redis cache settings."""

    model_config = SettingsConfigDict(env_prefix="REDIS_")

    url: str = "redis://localhost:6379/0"
    password: Optional[SecretStr] = None
    max_connections: int = Field(default=20, ge=1, le=100)
    socket_timeout: int = Field(default=5, ge=1, le=30)
    decode_responses: bool = True


class APISettings(BaseSettings):
    """FastAPI server settings."""

    model_config = SettingsConfigDict(env_prefix="API_")

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1024, le=65535)
    workers: int = Field(default=4, ge=1, le=32)
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    secret_key: SecretStr = SecretStr("CHANGE_THIS_TO_A_RANDOM_SECRET")
    rate_limit_per_minute: int = Field(default=60, ge=1, le=1000)
    debug: bool = False
    api_version: str = "v1"
    title: str = "RareOncoGraph API"
    description: str = "Open Graph-Based Rare-Cancer Reasoning Engine"


class NCBISettings(BaseSettings):
    """NCBI E-utilities API settings."""

    model_config = SettingsConfigDict(env_prefix="NCBI_")

    api_key: Optional[SecretStr] = None
    email: str = "rareoncograph@example.com"
    tool_name: str = "rareoncograph"
    rate_limit: int = Field(default=3, ge=1, le=10)
    base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    max_retries: int = 3
    timeout: int = 30


class EuropePMCSettings(BaseSettings):
    """Europe PMC API settings."""

    model_config = SettingsConfigDict(env_prefix="EUROPEPMC_")

    base_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    rate_limit: int = Field(default=10, ge=1, le=25)
    timeout: int = 30
    max_retries: int = 3


class CIViCSettings(BaseSettings):
    """CIViC API settings."""

    model_config = SettingsConfigDict(env_prefix="CIVIC_")

    api_url: str = "https://civicdb.org/api/graphql"
    rate_limit: int = Field(default=10, ge=1, le=25)
    timeout: int = 30
    max_retries: int = 3


class GDCSettings(BaseSettings):
    """GDC (Genomic Data Commons) API settings."""

    model_config = SettingsConfigDict(env_prefix="GDC_")

    api_url: str = "https://api.gdc.cancer.gov"
    rate_limit: int = Field(default=10, ge=1, le=25)
    timeout: int = 60
    max_retries: int = 3
    page_size: int = Field(default=500, ge=10, le=10000)


class CBioPortalSettings(BaseSettings):
    """cBioPortal API settings."""

    model_config = SettingsConfigDict(env_prefix="CBIOPORTAL_")

    api_url: str = "https://www.cbioportal.org/api"
    rate_limit: int = Field(default=10, ge=1, le=25)
    timeout: int = 30
    max_retries: int = 3


class ClinicalTrialsSettings(BaseSettings):
    """ClinicalTrials.gov API settings."""

    model_config = SettingsConfigDict(env_prefix="CLINICALTRIALS_")

    api_url: str = "https://clinicaltrials.gov/api/v2"
    rate_limit: int = Field(default=5, ge=1, le=15)
    timeout: int = 30
    max_retries: int = 3


class DepMapSettings(BaseSettings):
    """DepMap settings."""

    model_config = SettingsConfigDict(env_prefix="DEPMAP_")

    data_dir: Path = Path("data/depmap")
    release: str = "24Q4"
    base_url: str = "https://depmap.org/portal/api"


class ModelSettings(BaseSettings):
    """Neural network model settings."""

    model_config = SettingsConfigDict(env_prefix="MODEL_")

    device: DeviceMode = DeviceMode.AUTO
    hidden_dim: int = Field(default=256, ge=32, le=2048)
    num_layers: int = Field(default=4, ge=1, le=12)
    num_heads: int = Field(default=8, ge=1, le=32)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    learning_rate: float = Field(default=1e-3, ge=1e-6, le=1.0)
    weight_decay: float = Field(default=1e-5, ge=0.0, le=1e-2)
    batch_size: int = Field(default=64, ge=1, le=4096)
    epochs: int = Field(default=100, ge=1, le=10000)
    checkpoint_dir: Path = Path("checkpoints/")
    patience: int = Field(default=15, ge=1, le=100)
    gradient_clip: float = Field(default=1.0, ge=0.0, le=10.0)
    warmup_steps: int = Field(default=1000, ge=0, le=50000)

    # Pretraining
    mask_rate: float = Field(default=0.15, ge=0.0, le=0.5)
    contrastive_temperature: float = Field(default=0.07, ge=0.01, le=1.0)

    # Few-shot
    n_prototypes: int = Field(default=5, ge=1, le=100)
    adapter_dim: int = Field(default=64, ge=16, le=512)

    # Uncertainty
    mc_dropout_samples: int = Field(default=20, ge=5, le=100)
    abstention_threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class FeatureFlags(BaseSettings):
    """Feature flags for enabling/disabling subsystems."""

    model_config = SettingsConfigDict(env_prefix="ENABLE_")

    preclinical: bool = True
    litvar: bool = True
    pediatric: bool = True
    trials: bool = True
    websocket: bool = True
    cache: bool = True
    profiling: bool = False


class Settings(BaseSettings):
    """Root settings container aggregating all subsystem settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # Global
    environment: Environment = Environment.DEVELOPMENT
    project_name: str = "RareOncoGraph"
    version: str = "0.1.0"

    # Paths
    data_dir: Path = Path("data/")
    cache_dir: Path = Path("cache/")
    log_dir: Path = Path("logs/")
    export_dir: Path = Path("exports/")

    # Logging
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.JSON
    log_file: Optional[Path] = Path("logs/rareoncograph.log")

    # Sub-settings
    neo4j: Neo4jSettings = Neo4jSettings()
    redis: RedisSettings = RedisSettings()
    api: APISettings = APISettings()
    ncbi: NCBISettings = NCBISettings()
    europepmc: EuropePMCSettings = EuropePMCSettings()
    civic: CIViCSettings = CIViCSettings()
    gdc: GDCSettings = GDCSettings()
    cbioportal: CBioPortalSettings = CBioPortalSettings()
    clinicaltrials: ClinicalTrialsSettings = ClinicalTrialsSettings()
    depmap: DepMapSettings = DepMapSettings()
    model: ModelSettings = ModelSettings()
    features: FeatureFlags = FeatureFlags()

    @field_validator("data_dir", "cache_dir", "log_dir", "export_dir")
    @classmethod
    def ensure_directories(cls, v: Path) -> Path:
        v.mkdir(parents=True, exist_ok=True)
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.environment == Environment.DEVELOPMENT

    @property
    def is_testing(self) -> bool:
        return self.environment == Environment.TESTING


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
