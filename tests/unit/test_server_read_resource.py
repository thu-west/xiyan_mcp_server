"""MCP 表内容资源（read_table_resource）单元测试"""

import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, text

from xiyan_mcp_server import server
from xiyan_mcp_server import config, schema_env, state


class _StubDbSource:
    """只暴露 read_resource 需要的属性，并记录实际执行的 SQL"""

    def __init__(self, engine, table_names):
        self.mschema = SimpleNamespace(tables={name: {} for name in table_names})
        self.metadata_obj = MetaData()
        self._engine = engine
        self.executed_sql = None
        self.fetch_thread = None

    def fetch_with_column_name(self, sql_query):
        self.executed_sql = sql_query
        self.fetch_thread = threading.get_ident()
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
    monkeypatch.setattr(state, "get_db_engine", lambda: sqlite_engine)
    monkeypatch.setattr(state, "get_db_source", lambda: stub)
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    return stub


async def test_read_resource_sql_has_limit_1000(stub_source):
    await server.read_table_resource("items")
    assert "LIMIT 1000" in stub_source.executed_sql


async def test_read_resource_reads_at_most_1000_rows_with_header(stub_source):
    output = await server.read_table_resource("items")
    lines = output.splitlines()
    assert len(lines) == 1001
    assert lines[0] == "id,name"
    assert lines[1] == "0,row0"
    assert lines[-1] == "999,row999"


async def test_read_resource_unknown_table_raises_value_error(stub_source):
    with pytest.raises(ValueError, match="表 'not_exists' 不存在"):
        await server.read_table_resource("not_exists")
    assert stub_source.executed_sql is None


async def test_table_resource_queries_db_off_event_loop_thread(stub_source):
    """查库必须发生在工作线程，而不是事件循环线程"""
    await server.read_table_resource("items")
    assert stub_source.fetch_thread is not None
    assert stub_source.fetch_thread != threading.get_ident()


async def test_table_resource_registered_with_same_uri_and_name(stub_source):
    """通过 FastMCP 按 URI 读取，资源名保持 read_resource 不变"""
    templates = await server.mcp.list_resource_templates()
    table_templates = [t for t in templates if t.uriTemplate == f"{config.dialect_scheme}://{{table_name}}"]
    assert len(table_templates) == 1
    assert table_templates[0].name == "read_resource"

    contents = await server.mcp.read_resource(f"{config.dialect_scheme}://items")
    text_out = list(contents)[0].content
    assert text_out.splitlines()[0] == "id,name"


async def test_schema_resource_renders_off_event_loop_thread(monkeypatch):
    """库 Schema 资源在工作线程中渲染"""
    render_threads = []

    class _MSchema:
        tables = {"t1": {}}

        def to_mschema(self, max_tables=None):
            render_threads.append(threading.get_ident())
            return "SCHEMA"

    monkeypatch.setattr(state, "get_db_source", lambda: SimpleNamespace(mschema=_MSchema()))
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    monkeypatch.setattr(schema_env, "get_schema_from_cache", lambda key: None)
    monkeypatch.setattr(schema_env, "set_schema_to_cache", lambda key, value: None)

    assert await server.read_resource() == "SCHEMA"
    assert render_threads and render_threads[0] != threading.get_ident()


async def test_table_resource_works_without_metadata_obj(sqlite_engine, monkeypatch):
    """GreptimeDBSource 没有 metadata_obj，读表资源不能依赖表反射"""

    class _NoMetadataSource(_StubDbSource):
        def __getattribute__(self, name):
            if name == "metadata_obj":
                raise AttributeError("metadata_obj")
            return super().__getattribute__(name)

    stub = _NoMetadataSource(sqlite_engine, ["items"])
    monkeypatch.setattr(state, "get_db_engine", lambda: sqlite_engine)
    monkeypatch.setattr(state, "get_db_source", lambda: stub)
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    output = await server.read_table_resource("items")
    assert output.splitlines()[0] == "id,name"
    assert len(output.splitlines()) == 1001


async def test_table_resource_qualified_name_renders_schema(monkeypatch):
    """“schema.表名”形式的白名单表名拆成 schema 与表名，生成 schema.table 的 FROM 子句"""
    from sqlalchemy import create_engine

    engine = create_engine("sqlite://")
    executed = {}

    class _Source:
        mschema = SimpleNamespace(tables={"cockroach_metrics.sql_ddl_count_total": {}})

        def fetch_with_column_name(self, sql_query):
            executed["sql"] = sql_query
            return [(1, 2.0)], ["greptime_timestamp", "greptime_value"]

    monkeypatch.setattr(state, "get_db_engine", lambda: engine)
    monkeypatch.setattr(state, "get_db_source", lambda: _Source())
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    output = await server.read_table_resource("cockroach_metrics.sql_ddl_count_total")
    assert "FROM cockroach_metrics.sql_ddl_count_total" in executed["sql"]
    assert "LIMIT 1000" in executed["sql"]
    assert output.splitlines() == ["greptime_timestamp,greptime_value", "1,2.0"]
