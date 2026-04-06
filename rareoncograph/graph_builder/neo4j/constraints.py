"""
Neo4j constraint management: uniqueness constraints per node type,
existence constraints for required properties, and relationship constraints.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import GraphError
from rareoncograph.graph_builder.neo4j.driver import Neo4jDriver
from rareoncograph.graph_builder.schema import GraphSchema

logger = logging.getLogger(__name__)


@dataclass
class ConstraintDefinition:
    """Definition of a Neo4j constraint."""
    name: str
    constraint_type: str  # uniqueness, existence, node_key
    label: str
    properties: list[str]
    status: str = "pending"  # pending, created, failed, dropped


class Neo4jConstraintManager:
    """
    Manages Neo4j uniqueness, existence, and node-key constraints
    based on the graph schema definitions.
    """

    def __init__(self, driver: Neo4jDriver, schema: GraphSchema | None = None) -> None:
        self._driver = driver
        self._schema = schema or GraphSchema()
        self._constraints: dict[str, ConstraintDefinition] = {}

    # -- Auto-create from schema ---------------------------------------------

    def create_schema_constraints(self) -> list[ConstraintDefinition]:
        """Create all constraints implied by the schema (unique + required properties)."""
        created: list[ConstraintDefinition] = []

        for node_type in self._schema.node_types:
            ns = self._schema.get_node_schema(node_type)
            label = node_type.value.title().replace("_", "")

            # node_id is always unique
            defn = self._create_uniqueness_constraint(label, "node_id")
            if defn:
                created.append(defn)

            # Unique properties from schema
            for prop_name in ns.unique_properties:
                defn = self._create_uniqueness_constraint(label, prop_name)
                if defn:
                    created.append(defn)

            # Existence constraints for required properties
            for prop_name in ns.required_properties:
                defn = self._create_existence_constraint(label, prop_name)
                if defn:
                    created.append(defn)

        logger.info("Created %d schema constraints", len(created))
        return created

    # -- Individual constraint operations ------------------------------------

    def create_uniqueness_constraint(self, node_type: NodeType, property_name: str) -> ConstraintDefinition | None:
        label = node_type.value.title().replace("_", "")
        return self._create_uniqueness_constraint(label, property_name)

    def create_existence_constraint(self, node_type: NodeType, property_name: str) -> ConstraintDefinition | None:
        label = node_type.value.title().replace("_", "")
        return self._create_existence_constraint(label, property_name)

    def create_node_key_constraint(self, node_type: NodeType, properties: list[str]) -> ConstraintDefinition | None:
        """Create a composite node key constraint."""
        label = node_type.value.title().replace("_", "")
        name = f"nk_{label}_{'_'.join(properties)}"
        if name in self._constraints:
            return self._constraints[name]

        props_str = ", ".join(f"n.{p}" for p in properties)
        query = (
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE ({props_str}) IS NODE KEY"
        )
        defn = ConstraintDefinition(
            name=name,
            constraint_type="node_key",
            label=label,
            properties=properties,
        )
        try:
            self._driver.execute_write(query)
            defn.status = "created"
            logger.info("Created node key constraint: %s", name)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create node key constraint %s: %s", name, exc)
        self._constraints[name] = defn
        return defn

    def drop_constraint(self, name: str) -> bool:
        """Drop a constraint by name."""
        query = f"DROP CONSTRAINT {name} IF EXISTS"
        try:
            self._driver.execute_write(query)
            if name in self._constraints:
                self._constraints[name].status = "dropped"
            logger.info("Dropped constraint: %s", name)
            return True
        except Exception as exc:
            logger.warning("Failed to drop constraint %s: %s", name, exc)
            return False

    def drop_all_constraints(self) -> int:
        """Drop all managed constraints. Returns count of dropped constraints."""
        count = 0
        for name in list(self._constraints.keys()):
            if self.drop_constraint(name):
                count += 1
        return count

    # -- Listing and status --------------------------------------------------

    def list_constraints(self) -> list[dict[str, Any]]:
        """List all constraints in the database."""
        result = self._driver.execute_read("SHOW CONSTRAINTS")
        return result.records

    def list_managed_constraints(self) -> list[ConstraintDefinition]:
        return list(self._constraints.values())

    def get_constraint_status(self) -> dict[str, str]:
        """Get status of all managed constraints."""
        return {name: defn.status for name, defn in self._constraints.items()}

    def verify_constraints(self) -> dict[str, bool]:
        """Verify that all managed constraints exist in the database."""
        db_constraints = set()
        try:
            result = self._driver.execute_read("SHOW CONSTRAINTS YIELD name")
            for record in result.records:
                db_constraints.add(record.get("name", ""))
        except Exception:
            # Fallback for older Neo4j versions
            pass

        verification: dict[str, bool] = {}
        for name, defn in self._constraints.items():
            exists = name in db_constraints
            verification[name] = exists
            if not exists and defn.status == "created":
                defn.status = "missing"
        return verification

    # -- Internal helpers ----------------------------------------------------

    def _create_uniqueness_constraint(self, label: str, property_name: str) -> ConstraintDefinition | None:
        name = f"uq_{label}_{property_name}"
        if name in self._constraints:
            return self._constraints[name]

        query = (
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{property_name} IS UNIQUE"
        )
        defn = ConstraintDefinition(
            name=name,
            constraint_type="uniqueness",
            label=label,
            properties=[property_name],
        )
        try:
            self._driver.execute_write(query)
            defn.status = "created"
            logger.info("Created uniqueness constraint: %s", name)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create uniqueness constraint %s: %s", name, exc)
        self._constraints[name] = defn
        return defn

    def _create_existence_constraint(self, label: str, property_name: str) -> ConstraintDefinition | None:
        name = f"ex_{label}_{property_name}"
        if name in self._constraints:
            return self._constraints[name]

        query = (
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{property_name} IS NOT NULL"
        )
        defn = ConstraintDefinition(
            name=name,
            constraint_type="existence",
            label=label,
            properties=[property_name],
        )
        try:
            self._driver.execute_write(query)
            defn.status = "created"
            logger.info("Created existence constraint: %s", name)
        except Exception as exc:
            defn.status = "failed"
            logger.warning("Failed to create existence constraint %s: %s", name, exc)
        self._constraints[name] = defn
        return defn
