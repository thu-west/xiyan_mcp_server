"""server.read_resource(table_name) 单元测试（WP-E）"""

from types import SimpleNamespace

import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, text

from xiyan_mcp_server import server


class _StubDbSource:
    """只暴露 read_resource 需要的属性，并记录实际执行的 SQL"""

    def __init__(self, engine, table_names):
        self.mschema = SimpleNamespace(tables={name: {} for name in table_names})
        self.metadata_obj = MetaData()
        self._engine = engine
        self.executed_sql = None

    def fetch_with_column_name(self, sql_query):
        self.executed_sql = sql_query
        with self._engine.begin() as conn:
            cursor = conn.execute(text(sql_query))
            columns = list(cursor.keys())
            records = [tuple(row) for row in cursor.fetchall()]
        return records, columns


@pytest.fixture
def sqlite_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'read_resource.db'}")
    metadata = MetaData()
    table = Table(
        "items",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("name", String),
    )
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            table.insert(),
            [{"id": i, "name": f"row{i}"} for i in range(1500)],
        )
    return engine


@pytest.fixture
def stub_source(sqlite_engine, monkeypatch):
    stub = _StubDbSource(sqlite_engine, ["items"])
    monkeypatch.setattr(server, "get_db_engine", lambda: sqlite_engine)
    monkeypatch.setattr(server, "get_db_source", lambda: stub)
    monkeypatch.setattr(server, "is_shutting_down", lambda: False)
    return stub


def test_read_resource_sql_has_limit_1000(stub_source):
    server.read_resource("items")
    assert "LIMIT 1000" in stub_source.executed_sql


def test_read_resource_reads_at_most_1000_rows_with_header(stub_source):
    output = server.read_resource("items")
    lines = output.splitlines()
    assert len(lines) == 1001
    assert lines[0] == "id,name"
    assert lines[1] == "0,row0"
    assert lines[-1] == "999,row999"


def test_read_resource_unknown_table_raises_value_error(stub_source):
    with pytest.raises(ValueError, match="表 'not_exists' 不存在"):
        server.read_resource("not_exists")
    assert stub_source.executed_sql is None
