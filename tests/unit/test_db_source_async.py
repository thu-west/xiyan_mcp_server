"""HITLSQLDatabase.fetch_async 异步化单元测试"""

import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xiyan_mcp_server.runtime import Deadline
from xiyan_mcp_server.utils.db_source import HITLSQLDatabase
from xiyan_mcp_server.utils.sql_executor import QueryResult


@pytest.fixture
def db():
    """绕过依赖真实数据库反射的 __init__，只挂载 mock engine"""
    instance = object.__new__(HITLSQLDatabase)
    instance._engine = MagicMock()
    return instance


class TestFetchAsyncFallback:
    """get_sql_manager() 为 None 时的降级路径"""

    @pytest.mark.asyncio
    async def test_no_manager_uses_to_thread_with_max_rows(self, db):
        sentinel = (True, ([(1,)], ["id"]))
        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=None,
        ), patch(
            "xiyan_mcp_server.utils.db_source.asyncio.to_thread",
            new=AsyncMock(return_value=sentinel),
        ) as mock_to_thread:
            result = await db.fetch_async(
                "SELECT 1", deadline=Deadline.after(10), max_rows=50000
            )

        assert result == sentinel
        mock_to_thread.assert_awaited_once()
        args = mock_to_thread.await_args.args
        assert args[0] == db.fetch
        assert args[1] == "SELECT 1;"
        assert args[2] == 50000

    @pytest.mark.asyncio
    async def test_no_manager_runs_fetch_off_event_loop(self, db):
        """降级路径在线程中执行 fetch，不阻塞事件循环"""
        main_thread = threading.current_thread()
        worker_name = {}

        def slow_fetch(sql, max_rows=None):
            worker_name["value"] = threading.current_thread().name
            time.sleep(0.1)
            return True, ([], ["id"])

        db.fetch = slow_fetch
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(5):
                ticks += 1
                await asyncio.sleep(0.02)

        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=None,
        ):
            await asyncio.gather(
                db.fetch_async("SELECT 1", deadline=Deadline.after(10), max_rows=10),
                ticker(),
            )

        assert worker_name["value"] != main_thread.name
        assert ticks == 5


class TestFetchAsyncManager:
    """get_sql_manager() 已初始化时走 SqlExecutionManager"""

    @pytest.mark.asyncio
    async def test_manager_receives_deadline_and_max_rows(self, db):
        manager = MagicMock()
        manager.execute_async = AsyncMock(
            return_value=QueryResult(columns=["id"], records=[(1,)], row_count=1)
        )
        deadline = Deadline.after(10)
        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=manager,
        ):
            status, (records, columns) = await db.fetch_async(
                "SELECT 1", deadline=deadline, max_rows=4321
            )

        assert status is True
        assert records == [(1,)]
        assert columns == ["id"]
        manager.execute_async.assert_awaited_once()
        args, kwargs = manager.execute_async.await_args
        assert args[0] is db._engine
        assert args[1] == "SELECT 1;"
        assert kwargs == {"deadline": deadline, "max_rows": 4321}

    @pytest.mark.asyncio
    async def test_manager_exception_returns_false(self, db):
        manager = MagicMock()
        manager.execute_async = AsyncMock(side_effect=RuntimeError("boom"))
        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=manager,
        ):
            status, err = await db.fetch_async(
                "SELECT 1", deadline=Deadline.after(10), max_rows=10
            )

        assert status is False
        assert "boom" in err


class TestFetchAsyncValidation:
    """SQL 校验失败时直接抛出 ValueError，不被吞掉"""

    @pytest.mark.asyncio
    async def test_invalid_sql_raises_value_error(self, db, monkeypatch):
        monkeypatch.delenv("SKIP_SQL_VALIDATION", raising=False)
        mock_to_thread = AsyncMock(side_effect=AssertionError("校验失败不应进入执行"))
        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=None,
        ), patch(
            "xiyan_mcp_server.utils.db_source.asyncio.to_thread",
            new=mock_to_thread,
        ):
            with pytest.raises(ValueError, match="不允许的 SQL 类型"):
                await db.fetch_async(
                    "DROP TABLE t", deadline=Deadline.after(10), max_rows=10
                )

        mock_to_thread.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_validation_happens_before_manager(self, db, monkeypatch):
        monkeypatch.delenv("SKIP_SQL_VALIDATION", raising=False)
        manager = MagicMock()
        manager.execute_async = AsyncMock()
        with patch(
            "xiyan_mcp_server.utils.sql_executor.get_sql_manager",
            return_value=manager,
        ):
            with pytest.raises(ValueError):
                await db.fetch_async(
                    "DELETE FROM t", deadline=Deadline.after(10), max_rows=10
                )

        manager.execute_async.assert_not_awaited()
