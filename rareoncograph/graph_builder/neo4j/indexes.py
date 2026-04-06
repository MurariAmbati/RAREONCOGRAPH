"""
Neo4j index management: B-tree indexes, full-text indexes,
composite indexes, and index status monitoring.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from rareoncograph.constants import NodeType
from rareoncograph.graph_builder.neo4j.driver import Neo4jDriver
from rareoncograph.graph_builder.schema import GraphSchema

logger = logging.getLogger(__name__)


@dataclass
class Neo4jIndexDefinition:
    """Definition of a Neo4j index."""
    name: str
    index_type: str  # btree, fulltext, composite, text, range, point
    label: str
    properties: list[str]
    status: str = "pending"  # pending, online, populating, failed, dropped
    created_at: float = 0.0
    population_percent: float = 0.0


class Neo4jIndexManager:
    """
    Manages Neo4j indexes including B-tree, full-text, composite, and range
    indexes with status monitoring and schema-driven auto-creation.
    """

    def __init__(self, driver: Neo4jDriver, schema: GraphSchema | None = None) -> None:
        self._driver = driver
        self._schema = schema or GraphSchema()
        self._indexes: dict[str, Neo4jIndexDefinition] = {}

    # -- Auto-create from schema ---------------------------------------------

    def create_schema_indexes(self) -> list[Neo4jIndexDefinition]:
        """Create all indexes implied by the schema's property definitions."""
        created: list[Neo4jIndexDefinition] = []

        for node_type in self._schema.node_types:
            ns = self._schema.get_node_schema(node_type)
            label = node_type.value.title().replace("_", "")

            for prop_name, prop_def in ns.properties.items():
                if prop_def.indexed and not prop_def.unique:
                    defn = self.create_btree_index(label, [prop_name])
                    if defn:
                        created.append(defn)

                if prop_def.full_text:
                    defn = self.create_fulltext_index(label, [prop_name])
                    if defn:
                        created.append(defn)

        logger.info("Created %d schema indexes", len(created))
        return created

    # -- B-tree indexes ------------------------------------------------------

    def create_btree_index(self, label: str, properties: list[str],
                           name: str | None = None) -> Neo4jIndexDefinition | None:
        """Create a range (B-tree) index on the given label and properties."""
        idx_name = name or f"idx_{label}_{'_'.join(properties)}"
        if idx_name in self._indexes:
            return self._indexes[idx_name]

        props_str = ", ".join(f"n.{p}" for p in properties)
        query = (
            f"CREATE INDEX {idx_name} IF NOT EXISTS "
            f"FOR (n:{label}) ON ({props_str})"
        )
        defn = Neo4jIndexDefinition(
            name=idx_name,
            index_type="range",
            label=label,
            properties=properties,
            created_at=time.monotonic(),
        )
        try:
            self._driver.execute_write(query)
            defn.status = "online"
            logger.info("Created range index: %s on %s(%s)", idx_name, label, ", ".join(properties))
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create index %s: %s", idx_name, exc)
        self._indexes[idx_name] = defn
        return defn

    # -- Full-text indexes ---------------------------------------------------

    def create_fulltext_index(self, label: str, properties: list[str],
                              name: str | None = None) -> Neo4jIndexDefinition | None:
        """Create a full-text index."""
        idx_name = name or f"ft_{label}_{'_'.join(properties)}"
        if idx_name in self._indexes:
            return self._indexes[idx_name]

        props_str = ", ".join(f"n.{p}" for p in properties)
        query = (
            f"CREATE FULLTEXT INDEX {idx_name} IF NOT EXISTS "
            f"FOR (n:{label}) ON EACH [{props_str}]"
        )
        defn = Neo4jIndexDefinition(
            name=idx_name,
            index_type="fulltext",
            label=label,
            properties=properties,
            created_at=time.monotonic(),
        )
        try:
            self._driver.execute_write(query)
            defn.status = "online"
            logger.info("Created fulltext index: %s", idx_name)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create fulltext index %s: %s", idx_name, exc)
        self._indexes[idx_name] = defn
        return defn

    # -- Composite indexes ---------------------------------------------------

    def create_composite_index(self, label: str, properties: list[str],
                               name: str | None = None) -> Neo4jIndexDefinition | None:
        """Create a composite index spanning multiple properties."""
        if len(properties) < 2:
            logger.warning("Composite index requires at least 2 properties")
            return None

        idx_name = name or f"comp_{label}_{'_'.join(properties)}"
        if idx_name in self._indexes:
            return self._indexes[idx_name]

        props_str = ", ".join(f"n.{p}" for p in properties)
        query = (
            f"CREATE INDEX {idx_name} IF NOT EXISTS "
            f"FOR (n:{label}) ON ({props_str})"
        )
        defn = Neo4jIndexDefinition(
            name=idx_name,
            index_type="composite",
            label=label,
            properties=properties,
            created_at=time.monotonic(),
        )
        try:
            self._driver.execute_write(query)
            defn.status = "online"
            logger.info("Created composite index: %s on %s", idx_name, label)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create composite index %s: %s", idx_name, exc)
        self._indexes[idx_name] = defn
        return defn

    # -- Text indexes (Neo4j 5+) ---------------------------------------------

    def create_text_index(self, label: str, property_name: str,
                          name: str | None = None) -> Neo4jIndexDefinition | None:
        """Create a text index (Neo4j 5+) for efficient string matching."""
        idx_name = name or f"txt_{label}_{property_name}"
        if idx_name in self._indexes:
            return self._indexes[idx_name]

        query = (
            f"CREATE TEXT INDEX {idx_name} IF NOT EXISTS "
            f"FOR (n:{label}) ON (n.{property_name})"
        )
        defn = Neo4jIndexDefinition(
            name=idx_name,
            index_type="text",
            label=label,
            properties=[property_name],
            created_at=time.monotonic(),
        )
        try:
            self._driver.execute_write(query)
            defn.status = "online"
            logger.info("Created text index: %s", idx_name)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create text index %s: %s", idx_name, exc)
        self._indexes[idx_name] = defn
        return defn

    # -- Drop and manage -----------------------------------------------------

    def drop_index(self, name: str) -> bool:
        query = f"DROP INDEX {name} IF EXISTS"
        try:
            self._driver.execute_write(query)
            if name in self._indexes:
                self._indexes[name].status = "dropped"
            logger.info("Dropped index: %s", name)
            return True
        except Exception as exc:
            logger.warning("Failed to drop index %s: %s", name, exc)
            return False

    def drop_all_indexes(self) -> int:
        """Drop all managed indexes. Returns count of dropped."""
        count = 0
        for name in list(self._indexes.keys()):
            if self.drop_index(name):
                count += 1
        return count

    # -- Status monitoring ---------------------------------------------------

    def list_database_indexes(self) -> list[dict[str, Any]]:
        """List all indexes in the Neo4j database."""
        result = self._driver.execute_read("SHOW INDEXES")
        return result.records

    def refresh_index_status(self) -> dict[str, str]:
        """Refresh the status of all managed indexes from the database."""
        db_indexes: dict[str, dict[str, Any]] = {}
        try:
            result = self._driver.execute_read(
                "SHOW INDEXES YIELD name, state, populationPercent"
            )
            for record in result.records:
                db_indexes[record.get("name", "")] = record
        except Exception:
            pass

        statuses: dict[str, str] = {}
        for name, defn in self._indexes.items():
            if name in db_indexes:
                db_info = db_indexes[name]
                defn.status = db_info.get("state", "unknown")
                defn.population_percent = float(db_info.get("populationPercent", 0))
            elif defn.status not in ("dropped", "failed"):
                defn.status = "missing"
            statuses[name] = defn.status
        return statuses

    def wait_for_indexes(self, timeout_seconds: float = 120.0) -> bool:
        """Wait for all populating indexes to come online."""
        start = time.monotonic()
        while time.monotonic() - start < timeout_seconds:
            statuses = self.refresh_index_status()
            if all(s in ("online", "dropped", "failed", "missing") for s in statuses.values()):
                return True
            time.sleep(1.0)
        logger.warning("Timeout waiting for indexes to come online")
        return False

    def get_index_statistics(self) -> dict[str, Any]:
        """Aggregate index statistics."""
        self.refresh_index_status()
        type_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        for defn in self._indexes.values():
            type_counts[defn.index_type] = type_counts.get(defn.index_type, 0) + 1
            status_counts[defn.status] = status_counts.get(defn.status, 0) + 1
        return {
            "total_indexes": len(self._indexes),
            "by_type": type_counts,
            "by_status": status_counts,
            "indexes": {
                name: {
                    "type": defn.index_type,
                    "label": defn.label,
                    "properties": defn.properties,
                    "status": defn.status,
                    "population_percent": defn.population_percent,
                }
                for name, defn in self._indexes.items()
            },
        }

    @property
    def managed_indexes(self) -> list[Neo4jIndexDefinition]:
        return list(self._indexes.values())
