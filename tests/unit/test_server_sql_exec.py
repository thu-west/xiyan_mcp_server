"""server.sql_gen_and_execute 异步执行单元测试"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xiyan_mcp_server.runtime import Deadline
from xiyan_mcp_server.config import MAX_RESULT_ROWS as _MAX_RESULT_ROWS
from xiyan_mcp_server.sql_pipeline import sql_gen_and_execute


SQL = "SELECT id FROM t LIMIT 10"


def _llm_response(sql: str = SQL) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = f"```sql\n{sql}\n```"
    return response


@pytest.fixture
def db_env():
    database = MagicMock()
    database.fetch = MagicMock(return_value=(True, ([(1, "a")], ["id"])))
    database.fetch_async = AsyncMock(return_value=(True, ([(1, "a")], ["id"])))
    env = MagicMock()
    env.dialect = "greptimedb"
    env.mschema_str = "【数据库schema】test"
    env.database = database
    return env


@pytest.fixture(autouse=True)
def mock_llm():
    """mock 掉 LLM 网关与同步 LLM 调用，避免联网"""
    with patch(
        "xiyan_mcp_server.sql_pipeline.get_llm_gateway", return_value=None
    ), patch(
        "xiyan_mcp_server.sql_pipeline.call_openai_sdk_async",
        new=AsyncMock(return_value=_llm_response()),
    ) as mock_call:
        yield mock_call


class TestSqlExecutionPath:
    @pytest.mark.asyncio
    async def test_with_deadline_uses_fetch_async(self, db_env):
        deadline = Deadline.after(10)
        db_env.database.fetch = MagicMock(
            side_effect=AssertionError("有 deadline 时不应调用同步 fetch")
        )

        result = await sql_gen_and_execute(db_env, "查询测试", deadline=deadline)

        db_env.database.fetch_async.assert_awaited_once()
        args = db_env.database.fetch_async.await_args.args
        kwargs = db_env.database.fetch_async.await_args.kwargs
        assert args[0] == SQL
        assert kwargs["deadline"] is deadline
        assert kwargs["max_rows"] == _MAX_RESULT_ROWS
        db_env.database.fetch.assert_not_called()
        assert result["fields"] == ["id"]
        assert result["truncated_results"] == [("1", "a")]

    @pytest.mark.asyncio
    async def test_without_deadline_uses_to_thread(self, db_env):
        sentinel = (True, ([(2, "b")], ["id"]))
        with patch(
            "xiyan_mcp_server.sql_pipeline.asyncio.to_thread",
            new=AsyncMock(return_value=sentinel),
        ) as mock_to_thread:
            result = await sql_gen_and_execute(db_env, "查询测试")

        mock_to_thread.assert_awaited_once()
        args = mock_to_thread.await_args.args
        kwargs = mock_to_thread.await_args.kwargs
        assert args[0] == db_env.database.fetch
        assert args[1] == SQL
        assert kwargs == {"max_rows": _MAX_RESULT_ROWS}
        db_env.database.fetch_async.assert_not_awaited()
        assert result["truncated_results"] == [("2", "b")]

    @pytest.mark.asyncio
    async def test_sync_fetch_does_not_block_event_loop(self, db_env):
        """mock 的 fetch 在线程里 sleep 0.5s，事件循环仍能每 50ms 计数"""
        def slow_fetch(sql, max_rows=None):
            time.sleep(0.5)
            return True, ([(1,)], ["id"])

        db_env.database.fetch = slow_fetch

        ticks = 0
        stop = False

        async def ticker():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0.05)

        ticker_task = asyncio.create_task(ticker())
        try:
            result = await sql_gen_and_execute(db_env, "查询测试")
        finally:
            stop = True
            await ticker_task

        assert ticks >= 5
        assert result["fields"] == ["id"]

    @pytest.mark.asyncio
    async def test_fetch_value_error_treated_as_failure(self, db_env):
        db_env.database.fetch_async = AsyncMock(side_effect=ValueError("请求超时"))

        result = await sql_gen_and_execute(
            db_env, "查询测试", deadline=Deadline.after(10)
        )

        assert "error" in result
        assert "请求超时" in result["error"]
        assert result["_tracking"]["error_type"] == "timeout"


class TestFixLoopDeadline:
    @pytest.mark.asyncio
    async def test_expired_deadline_skips_sql_fix(self, db_env):
        db_env.database.fetch_async = AsyncMock(
            return_value=(False, "column foo does not exist")
        )
        deadline = Deadline.after(0)
        await asyncio.sleep(0.01)
        assert deadline.expired()

        with patch(
            "xiyan_mcp_server.sql_pipeline.sql_fix",
            new=AsyncMock(return_value=SQL),
        ) as mock_sql_fix:
            result = await sql_gen_and_execute(db_env, "查询测试", deadline=deadline)

        mock_sql_fix.assert_not_awaited()
        assert "error" in result
        assert "column foo does not exist" in result["error"]
        assert result["_tracking"]["retries"] == []


class TestResultTruncation:
    @pytest.mark.asyncio
    async def test_result_truncated_to_max_result_rows(self, db_env):
        rows = [(i,) for i in range(_MAX_RESULT_ROWS + 100)]
        db_env.database.fetch_async = AsyncMock(return_value=(True, (rows, ["id"])))

        result = await sql_gen_and_execute(
            db_env, "查询测试", deadline=Deadline.after(10)
        )

        assert len(result["truncated_results"]) == _MAX_RESULT_ROWS
        assert result["truncated_results"][0] == ("0",)
        assert result["truncated_results"][-1] == (str(_MAX_RESULT_ROWS - 1),)
