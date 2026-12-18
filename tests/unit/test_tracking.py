"""追踪记录锁定测试

截获 get_data / query_and_upload_to_hdfs 交给异步 tracker 的记录 dict，
逐个锁定键的顺序与取值，保证追踪记录的拼装在重构前后完全一致。
测试只经过 server 上注册的工具入口，并且只 patch config / state / schema_env /
sql_pipeline 的模块属性和 tracker 单例，不依赖实现函数所在的模块。
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from xiyan_mcp_server import config, schema_env, server, sql_pipeline, state
from xiyan_mcp_server.utils import tracker_async


SCHEMA_TEXT = (
    "# Table: public.cpu\n[\n(ts:TIMESTAMP),\n(usage:DOUBLE)\n]\n"
    "# Table: public.mem\n[\n(ts:TIMESTAMP)\n]\n"
)

GET_DATA_KEYS = [
    "timestamp",
    "nl_query",
    "tool",
    "database",
    "dialect",
    "format",
    "schema_filtered",
    "initial_sql",
    "exec_success",
    "exec_error",
    "error_type",
    "result_rows",
    "result_preview",
    "retry_count",
    "retries",
    "total_latency_ms",
    "tables_used",
    "fields",
    "available_table_count",
    "relevant_schema",
    "filtered_table_names",
    "stage2_enabled",
    "stage1_top_n",
    "stage2_top_m",
    "stage1_tables",
    "stage2_tables",
    "stage2_model",
    "run_tag",
    "limit_injected",
]

# 与 get_data 记录字段相同，只是 format 换成 hdfs_path
HDFS_KEYS = [("hdfs_path" if k == "format" else k) for k in GET_DATA_KEYS]

RETRIEVAL_META = {
    "stage2_enabled": True,
    "stage1_top_n": 20,
    "stage2_top_m": 5,
    "stage1_tables": ["public.cpu", "public.mem", "public.disk"],
    "stage2_tables": ["public.cpu", "public.mem"],
    "stage2_model": "qwen-flash",
}


class _RecordingTracker:
    def __init__(self):
        self.records = []

    def record(self, record):
        self.records.append(record)


@pytest.fixture
def env(monkeypatch):
    """隔离 DB / LLM / HDFS，截获 async tracker 收到的记录"""
    tracker = _RecordingTracker()
    monkeypatch.setattr(tracker_async, "_async_tracker", tracker)

    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    monkeypatch.setattr(config, "global_db_config", {"database": "public"})
    monkeypatch.setattr(config, "global_system_prefix", "cockroach")
    monkeypatch.setattr(config, "dialect", "greptimedb")
    monkeypatch.setattr(config, "hdfs_enabled", True)
    monkeypatch.setattr(schema_env, "schema_filter_enabled", True)
    monkeypatch.setattr(schema_env, "FULL_TABLE_LIST", None)
    monkeypatch.setattr(schema_env, "FALLBACK_TABLE_LIST", ["t_a"])

    db_source = SimpleNamespace(dialect="greptimedb", mschema=MagicMock(), db_name="public")
    db_source.mschema.to_mschema.return_value = "FULL SCHEMA"
    monkeypatch.setattr(state, "get_db_source", lambda: db_source)

    retriever = SimpleNamespace(
        retrieve_and_build=AsyncMock(
            return_value=(["public.cpu", "public.mem"], "SUB SCHEMA", dict(RETRIEVAL_META))
        )
    )
    monkeypatch.setattr(state, "get_schema_retriever", lambda db_source: retriever)

    uploader = SimpleNamespace(
        convert_and_upload_async=AsyncMock(return_value="/root/proj/report.parquet")
    )
    monkeypatch.setattr(state, "async_hdfs_uploader", uploader)

    rc = SimpleNamespace(
        admission=SimpleNamespace(acquire=AsyncMock(), release=MagicMock()),
        config=SimpleNamespace(get_data_deadline_seconds=30, hdfs_deadline_seconds=30),
        record_deadline_exceeded=MagicMock(),
    )
    monkeypatch.setattr(state, "runtime_controller", rc)

    def set_sql_result(res):
        monkeypatch.setattr(sql_pipeline, "sql_gen_and_execute", AsyncMock(return_value=res))

    def set_retriever_unavailable():
        def _raise(db_source):
            raise ConnectionError("embedding unavailable")

        monkeypatch.setattr(state, "get_schema_retriever", _raise)

    return SimpleNamespace(
        tracker=tracker,
        set_sql_result=set_sql_result,
        set_retriever_unavailable=set_retriever_unavailable,
    )


def _single_record(tracker):
    assert len(tracker.records) == 1
    record = tracker.records[0]
    timestamp = record["timestamp"]
    assert isinstance(timestamp, str)
    datetime.fromisoformat(timestamp)
    return record


async def test_get_data_success_record(env):
    retries = [
        {"attempt": 1, "sql": "SELECT bad", "success": False, "error": "syntax"},
        {"attempt": 2, "sql": "SELECT ts FROM public.cpu", "success": True},
    ]
    rows = [[1, 0.5], [2, 0.6], [3, 0.7], [4, 0.8]]
    env.set_sql_result({
        "truncated_results": rows,
        "fields": ["ts", "usage"],
        "_tracking": {
            "initial_sql": "SELECT bad",
            "exec_error": "syntax",
            "error_type": "syntax_error",
            "retries": retries,
            "total_latency_ms": 123,
            "tables_used": ["public.cpu"],
            "schema_used": SCHEMA_TEXT,
            "limit_injected": True,
        },
    })

    result = await server.get_data(
        "查CPU", format="json", stage2_enabled=True, stage1_n=20, stage2_m=5, run_tag="tagA"
    )

    assert not result[0].text.startswith("错误")
    record = _single_record(env.tracker)
    assert list(record.keys()) == GET_DATA_KEYS
    assert record["nl_query"] == "查CPU"
    assert record["tool"] == "get_data"
    assert record["database"] == "public"
    assert record["dialect"] == "greptimedb"
    assert record["format"] == "json"
    assert record["schema_filtered"] is True
    assert record["initial_sql"] == "SELECT bad"
    assert record["exec_success"] is True
    assert record["exec_error"] == "syntax"
    assert record["error_type"] == "syntax_error"
    assert record["result_rows"] == 4
    assert record["result_preview"] == [[1, 0.5], [2, 0.6], [3, 0.7]]
    assert record["retry_count"] == 2
    assert record["retries"] == retries
    assert record["total_latency_ms"] == 123
    assert record["tables_used"] == ["public.cpu"]
    assert record["fields"] == ["ts", "usage"]
    assert record["available_table_count"] == 2
    assert record["relevant_schema"] == "# Table: public.cpu\n[\n(ts:TIMESTAMP),\n(usage:DOUBLE)\n]"
    assert record["filtered_table_names"] == ["public.cpu", "public.mem"]
    assert record["stage2_enabled"] is True
    assert record["stage1_top_n"] == 20
    assert record["stage2_top_m"] == 5
    assert record["stage1_tables"] == ["public.cpu", "public.mem", "public.disk"]
    assert record["stage2_tables"] == ["public.cpu", "public.mem"]
    assert record["stage2_model"] == "qwen-flash"
    assert record["run_tag"] == "tagA"
    assert record["limit_injected"] is True


async def test_get_data_failure_record(env, monkeypatch):
    monkeypatch.setattr(schema_env, "schema_filter_enabled", False)
    env.set_sql_result({
        "error": "执行出错",
        "error_type": "syntax_error",
        "truncated_results": "执行出错",
        "_tracking": {
            "initial_sql": "SELECT broken",
            "exec_error": "syntax error at 1",
            "error_type": "syntax_error",
            "retries": [],
            "total_latency_ms": 50,
            "tables_used": [],
            "schema_used": "",
        },
    })

    result = await server.get_data("查不存在的表")

    assert result[0].text == "错误: 执行出错"
    record = _single_record(env.tracker)
    assert list(record.keys()) == GET_DATA_KEYS
    assert record["nl_query"] == "查不存在的表"
    assert record["tool"] == "get_data"
    assert record["database"] == "public"
    assert record["dialect"] == "greptimedb"
    assert record["format"] == "markdown"
    assert record["schema_filtered"] is False
    assert record["initial_sql"] == "SELECT broken"
    assert record["exec_success"] is False
    assert record["exec_error"] == "syntax error at 1"
    assert record["error_type"] == "syntax_error"
    assert record["result_rows"] == 0
    assert record["result_preview"] is None
    assert record["retry_count"] == 0
    assert record["retries"] == []
    assert record["total_latency_ms"] == 50
    assert record["tables_used"] == []
    assert record["fields"] == []
    assert record["available_table_count"] == 0
    assert record["relevant_schema"] == ""
    assert record["filtered_table_names"] == []
    assert record["stage2_enabled"] is None
    assert record["stage1_top_n"] is None
    assert record["stage2_top_m"] is None
    assert record["stage1_tables"] is None
    assert record["stage2_tables"] is None
    assert record["stage2_model"] is None
    assert record["run_tag"] is None
    assert record["limit_injected"] is None


async def test_hdfs_upload_success_record(env):
    env.set_sql_result({
        "truncated_results": [[1, 0.5], [2, 0.6]],
        "fields": ["ts", "usage"],
        "_tracking": {
            "initial_sql": "SELECT ts, usage FROM public.cpu",
            "exec_error": None,
            "error_type": None,
            "retries": [],
            "total_latency_ms": 77,
            "tables_used": ["public.cpu"],
            "schema_used": SCHEMA_TEXT,
            "limit_injected": False,
        },
    })

    result = await server.query_and_upload_to_hdfs(
        "查CPU", session_id="s1", hdfs_path="proj/report", run_tag="tagH"
    )

    assert result[0].text == "数据已成功上传到 HDFS: /root/proj/report.parquet"
    record = _single_record(env.tracker)
    assert list(record.keys()) == HDFS_KEYS
    assert record["nl_query"] == "查CPU"
    assert record["tool"] == "query_and_upload_to_hdfs"
    assert record["database"] == "public"
    assert record["dialect"] == "greptimedb"
    assert record["hdfs_path"] == "proj/report"
    assert record["schema_filtered"] is True
    assert record["initial_sql"] == "SELECT ts, usage FROM public.cpu"
    assert record["exec_success"] is True
    assert record["exec_error"] is None
    assert record["error_type"] is None
    assert record["result_rows"] == 2
    assert record["result_preview"] == [[1, 0.5], [2, 0.6]]
    assert record["retry_count"] == 0
    assert record["retries"] == []
    assert record["total_latency_ms"] == 77
    assert record["tables_used"] == ["public.cpu"]
    assert record["fields"] == ["ts", "usage"]
    assert record["available_table_count"] == 2
    assert record["relevant_schema"] == "# Table: public.cpu\n[\n(ts:TIMESTAMP),\n(usage:DOUBLE)\n]"
    assert record["filtered_table_names"] == ["public.cpu", "public.mem"]
    assert record["stage2_enabled"] is True
    assert record["stage1_top_n"] == 20
    assert record["stage2_top_m"] == 5
    assert record["stage1_tables"] == ["public.cpu", "public.mem", "public.disk"]
    assert record["stage2_tables"] == ["public.cpu", "public.mem"]
    assert record["stage2_model"] == "qwen-flash"
    assert record["run_tag"] == "tagH"
    assert record["limit_injected"] is False


async def test_hdfs_upload_failure_with_retrieval_fallback_record(env):
    env.set_retriever_unavailable()
    retries = [{"attempt": 1, "sql": "SELECT x FROM t_a", "success": False, "error": "no column"}]
    env.set_sql_result({
        "error": "no column",
        "error_type": "column_error",
        "_tracking": {
            "initial_sql": "SELECT x FROM t_a",
            "exec_error": "no column",
            "error_type": "column_error",
            "retries": retries,
            "total_latency_ms": 99,
            "tables_used": ["t_a"],
            "schema_used": "",
        },
    })

    result = await server.query_and_upload_to_hdfs("查t_a", hdfs_path="/data/out.parquet")

    assert result[0].text == "SQL 执行失败: no column"
    record = _single_record(env.tracker)
    assert list(record.keys()) == HDFS_KEYS
    assert record["nl_query"] == "查t_a"
    assert record["tool"] == "query_and_upload_to_hdfs"
    assert record["database"] == "public"
    assert record["dialect"] == "greptimedb"
    assert record["hdfs_path"] == "/data/out.parquet"
    assert record["schema_filtered"] is True
    assert record["initial_sql"] == "SELECT x FROM t_a"
    assert record["exec_success"] is False
    assert record["exec_error"] == "no column"
    assert record["error_type"] == "column_error"
    assert record["result_rows"] == 0
    assert record["result_preview"] is None
    assert record["retry_count"] == 1
    assert record["retries"] == retries
    assert record["total_latency_ms"] == 99
    assert record["tables_used"] == ["t_a"]
    assert record["fields"] == []
    assert record["available_table_count"] == 0
    assert record["relevant_schema"] == ""
    assert record["filtered_table_names"] == []
    assert record["stage2_enabled"] is None
    assert record["stage1_top_n"] is None
    assert record["stage2_top_m"] is None
    assert record["stage1_tables"] is None
    assert record["stage2_tables"] is None
    assert record["stage2_model"] is None
    assert record["run_tag"] is None
    assert record["limit_injected"] is None
