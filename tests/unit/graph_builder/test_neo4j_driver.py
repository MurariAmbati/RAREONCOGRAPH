"""
Tests for rareoncograph.graph_builder.neo4j.driver — Neo4jDriver connection,
session management, transaction support, query execution (all mocked).
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from rareoncograph.exceptions import GraphConnectionError
from rareoncograph.graph_builder.neo4j.driver import (
    Neo4jConfig,
    Neo4jDriver,
    QueryResult,
)


# ═══════════════════════════════════════════════════════════════════════════
# Neo4jConfig
# ═══════════════════════════════════════════════════════════════════════════

class TestNeo4jConfig:
    def test_defaults(self):
        cfg = Neo4jConfig()
        assert cfg.uri == "bolt://localhost:7687"
        assert cfg.username == "neo4j"
        assert cfg.database == "rareoncograph"
        assert cfg.max_connection_pool_size == 50

    def test_custom(self):
        cfg = Neo4jConfig(uri="bolt://db:7687", password="s3cret", database="test")
        assert cfg.uri == "bolt://db:7687"
        assert cfg.password == "s3cret"
        assert cfg.database == "test"


# ═══════════════════════════════════════════════════════════════════════════
# QueryResult
# ═══════════════════════════════════════════════════════════════════════════

class TestQueryResult:
    def test_default_empty(self):
        qr = QueryResult()
        assert qr.records == []
        assert qr.elapsed_ms == 0.0
        assert qr.counters is None

    def test_with_records(self):
        qr = QueryResult(records=[{"n": "a"}], elapsed_ms=5.0)
        assert len(qr.records) == 1
        assert qr.elapsed_ms == 5.0


# ═══════════════════════════════════════════════════════════════════════════
# Neo4jDriver – connection lifecycle
# ═══════════════════════════════════════════════════════════════════════════

class TestNeo4jDriverConnection:
    @patch("rareoncograph.graph_builder.neo4j.driver.GraphDatabase")
    def test_connect_success(self, mock_gdb):
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
        mock_result = MagicMock()
        mock_result.__iter__ = MagicMock(return_value=iter([{"versions": ["5.15.0"]}]))
        mock_session.run.return_value = mock_result

        driver = Neo4jDriver()
        driver.connect()

        assert driver._connected is True
        mock_gdb.driver.assert_called_once()
        mock_driver.verify_connectivity.assert_called_once()

    @patch("rareoncograph.graph_builder.neo4j.driver.GraphDatabase")
    def test_connect_service_unavailable(self, mock_gdb):
        from neo4j.exceptions import ServiceUnavailable

        mock_gdb.driver.side_effect = ServiceUnavailable("down")
        driver = Neo4jDriver()

        with pytest.raises(GraphConnectionError, match="Cannot connect"):
            driver.connect()

    @patch("rareoncograph.graph_builder.neo4j.driver.GraphDatabase")
    def test_close(self, mock_gdb):
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
        mock_session.run.return_value = MagicMock(__iter__=MagicMock(return_value=iter([])))

        driver = Neo4jDriver()
        driver.connect()
        driver.close()

        assert driver._connected is False
        mock_driver.close.assert_called_once()

    def test_double_close_safe(self):
        driver = Neo4jDriver()
        driver.close()  # no error when not connected
        assert driver._connected is False


# ═══════════════════════════════════════════════════════════════════════════
# Neo4jDriver – query execution (mocked)
# ═══════════════════════════════════════════════════════════════════════════

class TestNeo4jDriverQuery:
    def _make_connected_driver(self) -> tuple[Neo4jDriver, MagicMock]:
        driver = Neo4jDriver()
        mock_neo4j_driver = MagicMock()
        driver._driver = mock_neo4j_driver
        driver._connected = True
        return driver, mock_neo4j_driver

    def test_execute_read(self):
        driver, mock_drv = self._make_connected_driver()
        mock_session = MagicMock()
        mock_drv.session.return_value = mock_session
        mock_session.execute_read.return_value = [{"name": "BRAF"}]
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)

        result = driver.execute_read("MATCH (n:Gene) RETURN n.name AS name LIMIT 1")
        assert isinstance(result, QueryResult)
        assert len(result.records) == 1

    def test_execute_write(self):
        driver, mock_drv = self._make_connected_driver()
        mock_session = MagicMock()
        mock_drv.session.return_value = mock_session

        mock_counters = MagicMock()
        mock_counters.nodes_created = 1
        mock_counters.nodes_deleted = 0
        mock_counters.relationships_created = 0
        mock_counters.relationships_deleted = 0
        mock_counters.properties_set = 3
        mock_counters.labels_added = 1
        mock_counters.labels_removed = 0
        mock_counters.indexes_added = 0
        mock_counters.indexes_removed = 0
        mock_counters.constraints_added = 0
        mock_counters.constraints_removed = 0

        mock_summary = MagicMock()
        mock_summary.counters = mock_counters

        def _write_work(work_fn):
            mock_result = MagicMock()
            mock_result.__iter__ = MagicMock(return_value=iter([]))
            mock_result.consume.return_value = mock_summary
            tx = MagicMock()
            tx.run.return_value = mock_result
            return work_fn(tx)

        mock_session.execute_write.side_effect = _write_work
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)

        result = driver.execute_write(
            "CREATE (n:Gene {name: $name}) RETURN n",
            {"name": "BRAF"},
        )
        assert isinstance(result, QueryResult)
        assert result.counters["nodes_created"] == 1

    def test_execute_many(self):
        driver, mock_drv = self._make_connected_driver()
        mock_session = MagicMock()
        mock_tx = MagicMock()

        mock_result = MagicMock()
        mock_result.__iter__ = MagicMock(return_value=iter([]))
        mock_tx.run.return_value = mock_result

        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.begin_transaction.return_value = mock_tx
        mock_tx.__enter__ = MagicMock(return_value=mock_tx)
        mock_tx.__exit__ = MagicMock(return_value=False)
        mock_drv.session.return_value = mock_session

        queries = [
            ("CREATE (n:Gene {name: 'A'})", None),
            ("CREATE (n:Gene {name: 'B'})", None),
        ]
        results = driver.execute_many(queries)
        assert len(results) == 2


# ═══════════════════════════════════════════════════════════════════════════
# Neo4jDriver – ensure_connected auto-connect
# ═══════════════════════════════════════════════════════════════════════════

class TestAutoConnect:
    @patch("rareoncograph.graph_builder.neo4j.driver.GraphDatabase")
    def test_ensure_connected_triggers_connect(self, mock_gdb):
        mock_driver = MagicMock()
        mock_gdb.driver.return_value = mock_driver
        mock_session = MagicMock()
        mock_driver.session.return_value = mock_session
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.run.return_value = MagicMock(__iter__=MagicMock(return_value=iter([])))
        mock_session.execute_read.return_value = []

        driver = Neo4jDriver()
        assert driver._connected is False
        driver.execute_read("RETURN 1")
        assert driver._connected is True
