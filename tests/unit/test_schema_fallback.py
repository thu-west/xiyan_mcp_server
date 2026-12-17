"""Schema 过滤失败时的退回策略单元测试

配置了 table_list 时退回“表名清单模式”的精简 M-Schema，而不是渲染完整 Schema
（表很多时完整 Schema 会超出模型上下文窗口）；没配置时保持原有行为。
"""

from types import SimpleNamespace

import pytest

from xiyan_mcp_server import hdfs_flow, query_flow, sql_pipeline
from xiyan_mcp_server import schema_env, state


class _MSchema:
    def __init__(self):
        self.full_render_calls = 0

    def to_mschema(self, *args, **kwargs):
        self.full_render_calls += 1
        return "FULL_SCHEMA"


def _make_db_source():
    return SimpleNamespace(
        dialect="greptimedb",
        mschema=_MSchema(),
        db_name="cockroach",
    )


@pytest.fixture
def db_source(monkeypatch):
    source = _make_db_source()
    monkeypatch.setattr(state, "get_db_source", lambda: source)
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    return source


@pytest.fixture
def failing_retriever(monkeypatch):
    def _raise(db_source):
        raise ConnectionError("embedding unavailable")

    monkeypatch.setattr(schema_env, "schema_filter_enabled", True)
    monkeypatch.setattr(state, "get_schema_retriever", _raise)


@pytest.fixture
def captured_env(monkeypatch):
    captured = {}

    async def _fake_sql_gen_and_execute(env, query, deadline=None):
        captured["mschema_str"] = env.mschema_str
        return {"error": "stop here", "error_type": "Test"}

    monkeypatch.setattr(sql_pipeline, "sql_gen_and_execute", _fake_sql_gen_and_execute)
    return captured


def test_fallback_env_uses_table_list_without_full_render(db_source, monkeypatch):
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", ["t_b", "t_a"])
    env = schema_env.make_fallback_env(db_source, "test")
    schema = env.mschema_str
    assert "# Table: cockroach_metrics.t_a" in schema
    assert "# Table: cockroach_metrics.t_b" in schema
    assert db_source.mschema.full_render_calls == 0


def test_fallback_env_without_table_list_keeps_full_schema(db_source, monkeypatch):
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", None)
    env = schema_env.make_fallback_env(db_source, "test")
    assert env.mschema_str == "FULL_SCHEMA"
    assert db_source.mschema.full_render_calls == 1


async def test_get_data_retrieval_failure_falls_back_to_table_list(
    db_source, failing_retriever, captured_env, monkeypatch
):
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", ["t_a"])
    result = await query_flow.call_xiyan("q")
    assert result == "错误: stop here"
    assert "# Table: cockroach_metrics.t_a" in captured_env["mschema_str"]
    assert db_source.mschema.full_render_calls == 0


async def test_get_data_retrieval_failure_without_table_list_uses_full_schema(
    db_source, failing_retriever, captured_env, monkeypatch
):
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", None)
    await query_flow.call_xiyan("q")
    assert captured_env["mschema_str"] == "FULL_SCHEMA"


async def test_hdfs_retrieval_failure_falls_back_to_table_list(
    db_source, failing_retriever, captured_env, monkeypatch
):
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", ["t_a"])
    await hdfs_flow._hdfs_upload_impl("q", "", "/data/out.parquet", None)
    assert "# Table: cockroach_metrics.t_a" in captured_env["mschema_str"]
    assert db_source.mschema.full_render_calls == 0


async def test_hdfs_filter_disabled_uses_full_table_list_like_get_data(
    db_source, captured_env, monkeypatch
):
    monkeypatch.setattr(schema_env, "schema_filter_enabled", False)
    monkeypatch.setattr(schema_env, "FULL_TABLE_LIST", ["t_a"])
    await hdfs_flow._hdfs_upload_impl("q", "", "/data/out.parquet", None)
    assert "# Table: cockroach_metrics.t_a" in captured_env["mschema_str"]
    assert db_source.mschema.full_render_calls == 0
