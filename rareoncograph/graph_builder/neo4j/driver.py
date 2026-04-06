"""
Neo4j driver wrapper: connection pool, session management, transaction support,
async query execution, health check, and version compatibility.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Optional

import neo4j
from neo4j import GraphDatabase, Session, Transaction
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from rareoncograph.exceptions import GraphConnectionError, GraphError

logger = logging.getLogger(__name__)


@dataclass
class Neo4jConfig:
    """Configuration for the Neo4j driver."""
    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str = "changeme"
    database: str = "rareoncograph"
    max_connection_pool_size: int = 50
    connection_timeout: float = 30.0
    max_transaction_retry_time: float = 30.0
    encrypted: bool = False
    trust: str = "TRUST_ALL_CERTIFICATES"


@dataclass
class QueryResult:
    """Wrapper for Neo4j query results."""
    records: list[dict[str, Any]] = field(default_factory=list)
    summary: Optional[dict[str, Any]] = None
    counters: Optional[dict[str, int]] = None
    elapsed_ms: float = 0.0


class Neo4jDriver:
    """
    Thread-safe Neo4j driver wrapper with connection pooling, session management,
    transaction support, and health monitoring.
    """

    def __init__(self, config: Neo4jConfig | None = None) -> None:
        self._config = config or Neo4jConfig()
        self._driver: Optional[neo4j.Driver] = None
        self._server_version: Optional[str] = None
        self._connected = False

    # -- Connection management -----------------------------------------------

    def connect(self) -> None:
        """Establish connection to Neo4j."""
        if self._driver is not None:
            return
        try:
            self._driver = GraphDatabase.driver(
                self._config.uri,
                auth=(self._config.username, self._config.password),
                max_connection_pool_size=self._config.max_connection_pool_size,
                connection_timeout=self._config.connection_timeout,
                max_transaction_retry_time=self._config.max_transaction_retry_time,
                encrypted=self._config.encrypted,
            )
            self._driver.verify_connectivity()
            self._connected = True
            self._fetch_server_info()
            logger.info(
                "Connected to Neo4j at %s (server: %s)",
                self._config.uri, self._server_version,
            )
        except ServiceUnavailable as exc:
            raise GraphConnectionError(
                f"Cannot connect to Neo4j at {self._config.uri}: {exc}",
            ) from exc
        except Exception as exc:
            raise GraphConnectionError(
                f"Neo4j connection error: {exc}",
            ) from exc

    def close(self) -> None:
        """Close the driver and release all connections."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None
            self._connected = False
            logger.info("Neo4j connection closed")

    def _ensure_connected(self) -> None:
        if self._driver is None:
            self.connect()

    def _fetch_server_info(self) -> None:
        try:
            with self._get_session() as session:
                result = session.run("CALL dbms.components()")
                for record in result:
                    versions = record.get("versions", [])
                    if versions:
                        self._server_version = versions[0]
        except Exception:
            self._server_version = "unknown"

    # -- Session management --------------------------------------------------

    def _get_session(self, **kwargs: Any) -> Session:
        self._ensure_connected()
        return self._driver.session(  # type: ignore[union-attr]
            database=self._config.database,
            **kwargs,
        )

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Context manager for a Neo4j session."""
        sess = self._get_session()
        try:
            yield sess
        finally:
            sess.close()

    @contextmanager
    def transaction(self) -> Generator[Transaction, None, None]:
        """Context manager for a write transaction."""
        with self.session() as sess:
            tx = sess.begin_transaction()
            try:
                yield tx
                tx.commit()
            except Exception:
                tx.rollback()
                raise

    # -- Query execution -----------------------------------------------------

    def execute_read(self, query: str, parameters: dict[str, Any] | None = None) -> QueryResult:
        """Execute a read query."""
        self._ensure_connected()
        start = time.monotonic()
        with self._get_session() as sess:

            def _work(tx: Transaction) -> list[dict[str, Any]]:
                result = tx.run(query, parameters or {})
                return [dict(record) for record in result]

            records = sess.execute_read(_work)
        elapsed = (time.monotonic() - start) * 1000
        logger.debug("Read query executed in %.1fms, %d records", elapsed, len(records))
        return QueryResult(records=records, elapsed_ms=round(elapsed, 2))

    def execute_write(self, query: str, parameters: dict[str, Any] | None = None) -> QueryResult:
        """Execute a write query."""
        self._ensure_connected()
        start = time.monotonic()
        with self._get_session() as sess:

            def _work(tx: Transaction) -> tuple[list[dict[str, Any]], dict[str, int]]:
                result = tx.run(query, parameters or {})
                records = [dict(record) for record in result]
                summary = result.consume()
                counters = {
                    "nodes_created": summary.counters.nodes_created,
                    "nodes_deleted": summary.counters.nodes_deleted,
                    "relationships_created": summary.counters.relationships_created,
                    "relationships_deleted": summary.counters.relationships_deleted,
                    "properties_set": summary.counters.properties_set,
                    "labels_added": summary.counters.labels_added,
                    "labels_removed": summary.counters.labels_removed,
                    "indexes_added": summary.counters.indexes_added,
                    "indexes_removed": summary.counters.indexes_removed,
                    "constraints_added": summary.counters.constraints_added,
                    "constraints_removed": summary.counters.constraints_removed,
                }
                return records, counters

            records, counters = sess.execute_write(_work)
        elapsed = (time.monotonic() - start) * 1000
        logger.debug("Write query executed in %.1fms, counters=%s", elapsed, counters)
        return QueryResult(records=records, counters=counters, elapsed_ms=round(elapsed, 2))

    def execute_many(self, queries: list[tuple[str, dict[str, Any] | None]]) -> list[QueryResult]:
        """Execute multiple write queries in a single transaction."""
        self._ensure_connected()
        results: list[QueryResult] = []
        with self.transaction() as tx:
            for query, params in queries:
                start = time.monotonic()
                result = tx.run(query, params or {})
                records = [dict(r) for r in result]
                elapsed = (time.monotonic() - start) * 1000
                results.append(QueryResult(records=records, elapsed_ms=round(elapsed, 2)))
        return results

    # -- Health and info -----------------------------------------------------

    def health_check(self) -> dict[str, Any]:
        """Check connection health and return status information."""
        status: dict[str, Any] = {
            "connected": self._connected,
            "uri": self._config.uri,
            "database": self._config.database,
            "server_version": self._server_version,
        }
        if not self._connected:
            status["status"] = "disconnected"
            return status

        try:
            result = self.execute_read("RETURN 1 AS ping")
            status["status"] = "healthy"
            status["ping_ms"] = result.elapsed_ms
        except Exception as exc:
            status["status"] = "unhealthy"
            status["error"] = str(exc)
        return status

    def server_version(self) -> str:
        return self._server_version or "unknown"

    def database_stats(self) -> dict[str, Any]:
        """Get basic database statistics."""
        result = self.execute_read(
            """
            CALL apoc.meta.stats() YIELD nodeCount, relCount, labelCount, relTypeCount
            RETURN nodeCount, relCount, labelCount, relTypeCount
            """
        )
        if result.records:
            return result.records[0]
        # Fallback without APOC
        node_result = self.execute_read("MATCH (n) RETURN count(n) AS nodeCount")
        rel_result = self.execute_read("MATCH ()-[r]->() RETURN count(r) AS relCount")
        return {
            "nodeCount": node_result.records[0]["nodeCount"] if node_result.records else 0,
            "relCount": rel_result.records[0]["relCount"] if rel_result.records else 0,
        }

    def drop_all(self) -> QueryResult:
        """Delete all nodes and relationships. USE WITH CAUTION."""
        logger.warning("Dropping all data from database '%s'", self._config.database)
        return self.execute_write("MATCH (n) DETACH DELETE n")

    @property
    def is_connected(self) -> bool:
        return self._connected

    def __enter__(self) -> Neo4jDriver:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
