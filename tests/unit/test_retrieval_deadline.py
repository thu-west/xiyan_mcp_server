"""Schema 检索阶段 deadline 到期时直接按超时处理，不再被当作检索失败退回后继续生成 SQL"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from xiyan_mcp_server import hdfs_flow, query_flow, server, sql_pipeline
from xiyan_mcp_server import schema_env, state
from xiyan_mcp_server.runtime import (
    Deadline,
    DeadlineExceeded,
    ErrorCode,
    error_response,
)


@pytest.fixture
def expired_retrieval(monkeypatch):
    """检索时 deadline 到期；记录 SQL 生成是否仍被调用"""
    source = SimpleNamespace(dialect="greptimedb", mschema=MagicMock(), db_name="db")
    retriever = SimpleNamespace(
        retrieve_and_build=AsyncMock(side_effect=DeadlineExceeded("请求处理超时"))
    )
    sql_gen = AsyncMock(return_value={"error": "should not run", "error_type": "Test"})
    monkeypatch.setattr(state, "get_db_source", lambda: source)
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    monkeypatch.setattr(schema_env, "schema_filter_enabled", True)
    monkeypatch.setattr(state, "get_schema_retriever", lambda db_source: retriever)
    monkeypatch.setattr(sql_pipeline, "sql_gen_and_execute", sql_gen)
    monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", AsyncMock(return_value=""))
    return SimpleNamespace(retriever=retriever, sql_gen=sql_gen)


async def test_get_data_retrieval_deadline_propagates(expired_retrieval):
    with pytest.raises(DeadlineExceeded):
        await query_flow.call_xiyan("q", deadline=Deadline.after(5))
    expired_retrieval.sql_gen.assert_not_awaited()


async def test_get_data_returns_deadline_error_response(expired_retrieval, monkeypatch):
    """入口把检索阶段的超时转成 DEADLINE_EXCEEDED 响应，并计入超时统计"""
    admission = SimpleNamespace(acquire=AsyncMock(), release=MagicMock())
    rc = SimpleNamespace(
        admission=admission,
        config=SimpleNamespace(get_data_deadline_seconds=5),
        record_deadline_exceeded=MagicMock(),
    )
    monkeypatch.setattr(state, "runtime_controller", rc)
    result = await server.get_data("q")
    assert result[0].text == error_response(ErrorCode.DEADLINE_EXCEEDED)
    rc.record_deadline_exceeded.assert_called_once()
    admission.release.assert_called_once()
    expired_retrieval.sql_gen.assert_not_awaited()


@pytest.mark.parametrize("hdfs_path", ["", "/data/out.parquet"], ids=["concurrent", "sequential"])
async def test_hdfs_retrieval_deadline_propagates(expired_retrieval, hdfs_path):
    with pytest.raises(DeadlineExceeded):
        await hdfs_flow._hdfs_upload_impl("q", "", hdfs_path, None, deadline=Deadline.after(5))
    expired_retrieval.sql_gen.assert_not_awaited()
