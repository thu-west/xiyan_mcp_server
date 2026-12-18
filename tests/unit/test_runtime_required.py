"""运行时组件未初始化时的行为：工具返回未就绪提示，LLM / HDFS 调用直接报错

运行时组件（RuntimeController、LLM Gateway、异步 HDFS 上传器、异步 tracker）
在服务启动或会话建立时完成初始化，工具实现不再保留缺少这些组件时的旧路径。
"""

import pytest

from xiyan_mcp_server import config, hdfs_flow, query_flow, sql_pipeline, state
from xiyan_mcp_server.runtime import Deadline, ErrorCode, error_response


@pytest.mark.asyncio
async def test_get_data_without_runtime_returns_not_ready(monkeypatch):
    monkeypatch.setattr(state, "runtime_controller", None)

    result = await query_flow.run_get_data("查询数据")

    assert result[0].text == error_response(ErrorCode.NOT_READY)


@pytest.mark.asyncio
async def test_hdfs_upload_without_runtime_returns_not_ready(monkeypatch):
    monkeypatch.setattr(config, "hdfs_enabled", True)
    monkeypatch.setattr(state, "runtime_controller", None)

    result = await hdfs_flow.run_hdfs_upload("查询数据，上传到HDFS")

    assert result[0].text == error_response(ErrorCode.NOT_READY)


@pytest.mark.asyncio
async def test_sql_fix_without_gateway_raises(monkeypatch):
    monkeypatch.setattr(sql_pipeline, "get_llm_gateway", lambda: None)

    with pytest.raises(RuntimeError, match="LLM Gateway 未初始化"):
        await sql_pipeline.sql_fix(
            "greptimedb", "schema", "q", "SELECT 1", "err", deadline=Deadline.after(5)
        )


@pytest.mark.asyncio
async def test_extract_hdfs_path_without_gateway_falls_back_to_default(monkeypatch):
    monkeypatch.setattr(hdfs_flow, "get_llm_gateway", lambda: None)

    # 路径提取失败时按原逻辑退回默认路径（空字符串）
    assert await hdfs_flow.extract_hdfs_path_from_query("命名为report上传到HDFS") == ""


def test_llm_deadline_defaults_to_get_data_deadline():
    given = Deadline.after(5)
    assert sql_pipeline._llm_deadline(given) is given

    fallback = sql_pipeline._llm_deadline(None)
    expected = config.STARTUP_RUNTIME_CONFIG.get_data_deadline_seconds
    assert expected - 1 < fallback.remaining() <= expected

