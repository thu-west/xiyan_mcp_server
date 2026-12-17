"""_hdfs_upload_impl 单元测试：路径提取与 Schema 检索并行执行"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

import xiyan_mcp_server.hdfs_flow as hdfs_flow
from xiyan_mcp_server import config, schema_env, sql_pipeline, state
from xiyan_mcp_server.runtime import Deadline


@pytest.fixture
def hdfs_env(monkeypatch):
    """隔离 server 模块外部依赖（DB、HDFS、LLM）"""
    monkeypatch.setattr(state, "is_shutting_down", lambda: False)
    monkeypatch.setattr(schema_env, "schema_filter_enabled", True)
    monkeypatch.setattr(config, "global_db_config", {"database": "public"})
    monkeypatch.setattr(config, "global_system_prefix", "cockroach")
    monkeypatch.setattr(state, "async_hdfs_uploader", None)

    db_source = MagicMock()
    db_source.dialect = "greptimedb"
    db_source.db_name = "public"
    db_source.mschema = MagicMock()
    db_source.mschema.to_mschema.return_value = "FULL SCHEMA"
    monkeypatch.setattr(state, "get_db_source", lambda: db_source)

    monkeypatch.setattr(state, "get_hdfs_uploader", lambda: MagicMock())
    monkeypatch.setattr(
        hdfs_flow,
        "convert_to_parquet_and_upload",
        lambda *args, **kwargs: "/fake/result.parquet",
    )

    sql_calls = []

    async def _fake_sql_gen(env, sql_query, deadline=None):
        sql_calls.append({"env": env, "query": sql_query, "deadline": deadline})
        return {"truncated_results": [], "fields": []}

    monkeypatch.setattr(sql_pipeline, "sql_gen_and_execute", _fake_sql_gen)

    retriever = MagicMock()
    monkeypatch.setattr(state, "get_schema_retriever", lambda db_source: retriever)
    return {"retriever": retriever, "sql_calls": sql_calls}


class TestHdfsParallel:
    """路径提取与检索并发"""

    @pytest.mark.asyncio
    async def test_path_extraction_and_retrieval_run_in_parallel(
        self, monkeypatch, hdfs_env
    ):
        async def _fake_extract(query, deadline=None):
            await asyncio.sleep(0.3)
            return "report"

        async def _fake_retrieve(query, **kwargs):
            await asyncio.sleep(0.3)
            return ["public.t1"], "SUB SCHEMA", {"stage2_enabled": False}

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock(side_effect=_fake_retrieve)

        start = time.perf_counter()
        result = await hdfs_flow._hdfs_upload_impl(
            "查询数据，命名为report上传到HDFS", "", "", None, deadline=None
        )
        elapsed = time.perf_counter() - start

        # 串行约 0.6s，并行应接近 0.3s
        assert elapsed < 0.5
        assert "数据已成功上传到 HDFS" in result[0].text

    @pytest.mark.asyncio
    async def test_retrieval_failure_falls_back_to_full_schema(
        self, monkeypatch, hdfs_env
    ):
        async def _fake_extract(query, deadline=None):
            return ""

        async def _failing_retrieve(query, **kwargs):
            raise RuntimeError("retrieval boom")

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock(
            side_effect=_failing_retrieve
        )

        result = await hdfs_flow._hdfs_upload_impl("查询数据", "", "", None, deadline=None)

        assert "数据已成功上传到 HDFS" in result[0].text
        env = hdfs_env["sql_calls"][0]["env"]
        assert env.mschema_str == "FULL SCHEMA"

    @pytest.mark.asyncio
    async def test_extracted_path_stripped_for_sql_but_retrieval_uses_original_query(
        self, monkeypatch, hdfs_env
    ):
        original_query = "查询CPU使用率的前10条数据，命名为cpu_report上传到HDFS"

        async def _fake_extract(query, deadline=None):
            assert query == original_query
            return "cpu_report"

        async def _fake_retrieve(query, **kwargs):
            return ["public.cpu"], "SUB SCHEMA", {"stage2_enabled": False}

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock(side_effect=_fake_retrieve)

        result = await hdfs_flow._hdfs_upload_impl(
            original_query, "", "", None, deadline=None
        )

        assert "数据已成功上传到 HDFS" in result[0].text
        # 检索仍然使用原始 query
        retrieved_query = hdfs_env["retriever"].retrieve_and_build.await_args.args[0]
        assert retrieved_query == original_query
        # SQL 生成使用剥离路径后的查询
        expected_sql_query = hdfs_flow._strip_path_clauses(original_query)
        assert expected_sql_query != original_query
        assert hdfs_env["sql_calls"][0]["query"] == expected_sql_query
        # Sub-Schema 生效
        assert hdfs_env["sql_calls"][0]["env"].mschema_str == "SUB SCHEMA"

    @pytest.mark.asyncio
    async def test_deadline_passed_to_both_extract_and_retrieval(
        self, monkeypatch, hdfs_env
    ):
        seen = {}

        async def _fake_extract(query, deadline=None):
            seen["extract"] = deadline
            return ""

        async def _fake_retrieve(query, **kwargs):
            seen["retrieve"] = kwargs.get("deadline")
            return ["public.t1"], "SUB", {"stage2_enabled": False}

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock(side_effect=_fake_retrieve)

        deadline = Deadline.after(10)
        await hdfs_flow._hdfs_upload_impl("查询数据", "", "", None, deadline=deadline)

        assert seen["extract"] is deadline
        assert seen["retrieve"] is deadline

    @pytest.mark.asyncio
    async def test_explicit_hdfs_path_skips_extraction(self, monkeypatch, hdfs_env):
        called = {"extract": False}

        async def _fake_extract(query, deadline=None):
            called["extract"] = True
            return ""

        async def _fake_retrieve(query, **kwargs):
            return ["public.t1"], "SUB", {"stage2_enabled": False}

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock(side_effect=_fake_retrieve)

        result = await hdfs_flow._hdfs_upload_impl(
            "查询数据", "", "proj/report", None, deadline=None
        )

        assert "数据已成功上传到 HDFS" in result[0].text
        assert called["extract"] is False
        hdfs_env["retriever"].retrieve_and_build.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_filter_disabled_skips_retrieval(self, monkeypatch, hdfs_env):
        monkeypatch.setattr(schema_env, "schema_filter_enabled", False)

        async def _fake_extract(query, deadline=None):
            return "report"

        monkeypatch.setattr(hdfs_flow, "extract_hdfs_path_from_query", _fake_extract)
        hdfs_env["retriever"].retrieve_and_build = AsyncMock()

        result = await hdfs_flow._hdfs_upload_impl(
            "查询数据，命名为report上传到HDFS", "", "", None, deadline=None
        )

        assert "数据已成功上传到 HDFS" in result[0].text
        hdfs_env["retriever"].retrieve_and_build.assert_not_awaited()
