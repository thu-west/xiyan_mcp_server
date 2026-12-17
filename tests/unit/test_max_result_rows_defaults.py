"""各查询接口的默认行数上限与 runtime.max_result_rows 的默认值保持一致"""

import inspect

import pytest

from xiyan_mcp_server.runtime import DEFAULT_MAX_RESULT_ROWS, RuntimeConfig
from xiyan_mcp_server.utils.db_source import HITLSQLDatabase
from xiyan_mcp_server.utils.greptimedb_source import GreptimeDBSource
from xiyan_mcp_server.utils.sql_executor import SqlExecutionManager


def test_runtime_default_matches_constant():
    assert RuntimeConfig().max_result_rows == DEFAULT_MAX_RESULT_ROWS
    assert RuntimeConfig.from_dict({}).max_result_rows == DEFAULT_MAX_RESULT_ROWS


@pytest.mark.parametrize(
    "func",
    [
        HITLSQLDatabase.fetch,
        HITLSQLDatabase.fetch_async,
        GreptimeDBSource.fetch_async,
        SqlExecutionManager.execute_async,
        SqlExecutionManager._execute_sync,
    ],
    ids=lambda f: f.__qualname__,
)
def test_fetch_default_max_rows_matches_runtime_default(func):
    default = inspect.signature(func).parameters["max_rows"].default
    assert default == RuntimeConfig().max_result_rows
