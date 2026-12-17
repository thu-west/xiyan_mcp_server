"""schema_retriever.py 单元测试（P0-GAP-03）"""

import asyncio
import threading
import time
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from xiyan_mcp_server.runtime import Deadline
from xiyan_mcp_server.utils.schema_retriever import SchemaRetriever
from xiyan_mcp_server.utils.db_mschema import MSchema


@pytest.fixture
def mock_redis():
    return MagicMock()


@pytest.fixture
def mock_embed():
    e = MagicMock()
    e.embed_single.return_value = [0.1, 0.2, 0.3]
    return e


@pytest.fixture
def retriever(mock_redis, mock_embed):
    ms = MSchema(db_id="db1")
    ms.add_table("db1.t1")
    ms.add_table("db1.t2")
    cfg = {
        "index_name": "test_idx",
        "top_k": 5,
        "score_threshold": 0.6,
    }
    return SchemaRetriever(mock_redis, mock_embed, ms, cfg)


class TestGetMatchedDatabaseTags:
    """_get_matched_database_tags"""

    def test_returns_matched_tags(self, retriever):
        retriever.redis.execute_command.return_value = [
            b"cockroachdb_metrics",
            b"cockroachdb_logs",
            b"other_db",
        ]
        result = retriever._get_matched_database_tags("cockroach")
        assert "cockroachdb_metrics" in result
        assert "cockroachdb_logs" in result
        assert "other_db" not in result

    def test_case_insensitive(self, retriever):
        retriever.redis.execute_command.return_value = [b"CockroachDB"]
        result = retriever._get_matched_database_tags("cockroach")
        assert result == ["CockroachDB"]

    def test_empty_tags_returns_empty(self, retriever):
        retriever.redis.execute_command.return_value = []
        assert retriever._get_matched_database_tags("x") == []

    def test_redis_error_returns_empty(self, retriever):
        retriever.redis.execute_command.side_effect = Exception("redis down")
        assert retriever._get_matched_database_tags("x") == []


class TestBuildSubSchema:
    """build_sub_schema"""

    def test_empty_table_names_returns_full_schema(self, retriever):
        result = retriever.build_sub_schema([])
        assert "【DB_ID】 db1" in result

    def test_skip_lazy_load_judge_path(self, retriever):
        result = retriever.build_sub_schema(["db1.t1"], skip_lazy_load=True)
        assert "1." in result or "t1" in result

    def test_case_insensitive_table_match(self, retriever):
        result = retriever.build_sub_schema(["DB1.T1"], skip_lazy_load=True)
        assert "t1" in result.lower()

    def test_lazy_load_called_when_fields_empty(self, retriever):
        ms = MSchema(db_id="db1")
        ms.add_table("db1.new_t")
        retriever.mschema = ms
        retriever.db_source = MagicMock()
        retriever.db_source._load_table_columns = MagicMock()
        retriever.build_sub_schema(["db1.new_t"])
        retriever.db_source._load_table_columns.assert_called_once_with("db1", "new_t")


class TestRetrieveTableNames:
    """retrieve_table_names"""

    def test_returns_lowercase_database_prefix(self, retriever):
        doc = MagicMock()
        doc.table_name = "sys_cpu"
        doc.database = "COCKROACHDB_METRICS"
        doc.score = 0.9
        doc.__getitem__ = lambda self, key: {
            "database": "COCKROACHDB_METRICS",
            "table_name": "sys_cpu",
        }[key]
        retriever.retrieve = MagicMock(return_value=[doc])
        result = retriever.retrieve_table_names("query", top_k=1)
        assert result == ["cockroachdb_metrics.sys_cpu"]


def _make_doc(table_name, database, distance, friendly_name="", description=""):
    doc = MagicMock()
    doc.table_name = table_name
    doc.database = database
    doc.score = distance
    doc.friendly_name = friendly_name
    doc.description = description
    return doc


def _make_search_results(*docs):
    results = MagicMock()
    results.docs = list(docs)
    return results


class TestRetrieveAsync:
    """retrieve_async / retrieve_table_names_async"""

    @pytest.mark.asyncio
    async def test_retrieve_async_matches_sync(self, retriever, mock_redis):
        mock_redis.ft.return_value.search.return_value = _make_search_results(
            _make_doc("t1", "db1", 0.1, "f1", "d1"),
            _make_doc("t2", "db1", 0.5, "f2", "d2"),
        )
        sync_result = retriever.retrieve("query", ignore_threshold=True)
        async_result = await retriever.retrieve_async("query", ignore_threshold=True)
        assert async_result == sync_result
        assert [r["table_name"] for r in async_result] == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_threshold_filtering_matches_sync(self, retriever, mock_redis):
        # 距离 0.9 -> 相似度 0.1，低于默认阈值 0.6，两条路径都应被过滤
        mock_redis.ft.return_value.search.return_value = _make_search_results(
            _make_doc("t1", "db1", 0.9),
            _make_doc("t2", "db1", 0.1),
        )
        sync_result = retriever.retrieve("query")
        async_result = await retriever.retrieve_async("query")
        assert async_result == sync_result
        assert [r["table_name"] for r in async_result] == ["t2"]

    @pytest.mark.asyncio
    async def test_retrieve_table_names_async_matches_sync(self, retriever, mock_redis):
        mock_redis.ft.return_value.search.return_value = _make_search_results(
            _make_doc("t1", "COCKROACHDB_METRICS", 0.1),
            _make_doc("t2", "COCKROACHDB_METRICS", 0.2),
        )
        sync_names = retriever.retrieve_table_names("query")
        async_names = await retriever.retrieve_table_names_async("query")
        assert async_names == sync_names
        assert async_names == ["cockroachdb_metrics.t1", "cockroachdb_metrics.t2"]

    @pytest.mark.asyncio
    async def test_uses_async_embedding_with_deadline(self, retriever, mock_embed, mock_redis):
        mock_redis.ft.return_value.search.return_value = _make_search_results()
        async_svc = MagicMock()
        async_svc.embed_single_async = AsyncMock(return_value=[0.4, 0.5, 0.6])
        deadline = Deadline.after(5)
        with patch(
            "xiyan_mcp_server.utils.schema_retriever.get_async_embedding",
            return_value=async_svc,
        ):
            await retriever.retrieve_async("query", deadline=deadline)
        async_svc.embed_single_async.assert_awaited_once_with("query", deadline=deadline)
        mock_embed.embed_single.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_deadline_falls_back_to_threaded_sync_embedding(
        self, retriever, mock_embed, mock_redis
    ):
        mock_redis.ft.return_value.search.return_value = _make_search_results()
        async_svc = MagicMock()
        async_svc.embed_single_async = AsyncMock(return_value=[0.4, 0.5, 0.6])
        seen_threads = []
        loop_thread = threading.get_ident()

        def _embed(text):
            seen_threads.append(threading.get_ident())
            return [0.1, 0.2, 0.3]

        mock_embed.embed_single.side_effect = _embed
        with patch(
            "xiyan_mcp_server.utils.schema_retriever.get_async_embedding",
            return_value=async_svc,
        ):
            await retriever.retrieve_async("query")
        async_svc.embed_single_async.assert_not_called()
        assert seen_threads and seen_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_missing_async_service_falls_back_to_thread(
        self, retriever, mock_embed, mock_redis
    ):
        mock_redis.ft.return_value.search.return_value = _make_search_results()
        with patch(
            "xiyan_mcp_server.utils.schema_retriever.get_async_embedding",
            return_value=None,
        ):
            await retriever.retrieve_async("query", deadline=Deadline.after(5))
        mock_embed.embed_single.assert_called_once_with("query")


class TestRetrieveAndBuild:
    """retrieve_and_build"""

    def test_builds_sub_schema(self, retriever):
        retriever.retrieve_table_names_async = AsyncMock(
            return_value=["db1.t1", "db1.t2"]
        )
        retriever.build_sub_schema = MagicMock(return_value="sub schema")
        result = asyncio.run(retriever.retrieve_and_build("query"))
        names, schema, meta = result
        assert names == ["db1.t1", "db1.t2"]
        assert schema == "sub schema"
        assert "stage1_tables" in meta

    @pytest.mark.asyncio
    async def test_passes_deadline_to_stage2_filter(self, retriever):
        retriever.stage2_enabled = True
        retriever.stage1_top_n = 3
        retriever.stage2_top_m = 2
        stage1_item = {"table_name": "t1", "database": "db1", "score": 0.9}
        stage2_item = {"table_name": "t1", "database": "db1", "score": 0.9}
        stage2_filter = MagicMock()
        stage2_filter.model_name = "stage2-model"
        stage2_filter.filter = AsyncMock(return_value=[stage2_item])
        retriever.stage2_filter = stage2_filter
        deadline = Deadline.after(10)

        with patch.object(
            retriever, "retrieve_async", new=AsyncMock(return_value=[stage1_item])
        ), patch.object(retriever, "build_sub_schema", return_value="sub"):
            names, sub_schema, meta = await retriever.retrieve_and_build(
                "query", deadline=deadline
            )

        assert names == ["db1.t1"]
        assert sub_schema == "sub"
        stage2_filter.filter.assert_awaited_once()
        assert stage2_filter.filter.await_args.kwargs["deadline"] is deadline
        assert meta["stage2_tables"] == ["db1.t1"]
        assert meta["stage2_model"] == "stage2-model"

    @pytest.mark.asyncio
    async def test_build_sub_schema_runs_in_worker_thread(self, retriever):
        loop_thread = threading.get_ident()
        seen_threads = []

        def _build(table_names):
            seen_threads.append(threading.get_ident())
            return "sub"

        with patch.object(
            retriever,
            "retrieve_table_names_async",
            new=AsyncMock(return_value=["db1.t1"]),
        ), patch.object(retriever, "build_sub_schema", side_effect=_build):
            names, sub_schema, meta = await retriever.retrieve_and_build("query")

        assert names == ["db1.t1"]
        assert sub_schema == "sub"
        assert seen_threads and seen_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_single_stage_passes_deadline_to_async_embedding(
        self, retriever, mock_embed, mock_redis
    ):
        mock_redis.ft.return_value.search.return_value = _make_search_results(
            _make_doc("t1", "db1", 0.1)
        )
        async_svc = MagicMock()
        async_svc.embed_single_async = AsyncMock(return_value=[0.1, 0.2, 0.3])
        deadline = Deadline.after(10)
        with patch(
            "xiyan_mcp_server.utils.schema_retriever.get_async_embedding",
            return_value=async_svc,
        ), patch.object(retriever, "build_sub_schema", return_value="sub"):
            names, sub_schema, meta = await retriever.retrieve_and_build(
                "query", deadline=deadline
            )

        assert names == ["db1.t1"]
        assert sub_schema == "sub"
        assert meta["stage2_enabled"] is False
        async_svc.embed_single_async.assert_awaited_once_with("query", deadline=deadline)
        mock_embed.embed_single.assert_not_called()


class TestTagvalsCache:
    """FT.TAGVALS 结果 TTL 缓存"""

    def test_cache_hit_queries_redis_once(self, retriever, mock_redis):
        mock_redis.execute_command.return_value = [b"cockroachdb_metrics", b"other_db"]
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert mock_redis.execute_command.call_count == 1

    def test_prefix_matching_computed_per_call(self, retriever, mock_redis):
        mock_redis.execute_command.return_value = [b"cockroachdb_metrics", b"other_db"]
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert retriever._get_matched_database_tags("other") == ["other_db"]
        assert retriever._get_matched_database_tags("missing") == []
        assert mock_redis.execute_command.call_count == 1

    def test_ttl_expiry_requeries_redis(self, mock_redis, mock_embed):
        ms = MSchema(db_id="db1")
        retriever = SchemaRetriever(
            mock_redis,
            mock_embed,
            ms,
            {"index_name": "test_idx", "top_k": 5, "score_threshold": 0.6},
            tagvals_cache_ttl=0.05,
        )
        mock_redis.execute_command.return_value = [b"cockroachdb_metrics"]
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        time.sleep(0.1)
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert mock_redis.execute_command.call_count == 2

    def test_failure_not_cached(self, retriever, mock_redis):
        mock_redis.execute_command.side_effect = [
            Exception("redis down"),
            [b"cockroachdb_metrics"],
        ]
        assert retriever._get_matched_database_tags("cockroach") == []
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert mock_redis.execute_command.call_count == 2

    def test_empty_result_not_cached(self, retriever, mock_redis):
        mock_redis.execute_command.side_effect = [
            [],
            [b"cockroachdb_metrics"],
        ]
        assert retriever._get_matched_database_tags("cockroach") == []
        assert retriever._get_matched_database_tags("cockroach") == ["cockroachdb_metrics"]
        assert mock_redis.execute_command.call_count == 2

    @pytest.mark.asyncio
    async def test_async_path_cache_miss_queries_in_worker_thread(
        self, retriever, mock_redis
    ):
        loop_thread = threading.get_ident()
        seen_threads = []

        def _execute(*args, **kwargs):
            seen_threads.append(threading.get_ident())
            return [b"cockroachdb_metrics"]

        mock_redis.execute_command.side_effect = _execute
        assert await retriever._get_matched_database_tags_async("cockroach") == [
            "cockroachdb_metrics"
        ]
        assert seen_threads and seen_threads[0] != loop_thread

        # 第二次命中缓存，不再查询 Redis
        assert await retriever._get_matched_database_tags_async("cockroach") == [
            "cockroachdb_metrics"
        ]
        assert len(seen_threads) == 1


class TestRetrieveAsyncOffload:
    """retrieve_async 中的同步 I/O 移出事件循环"""

    @pytest.mark.asyncio
    async def test_redis_search_runs_in_worker_thread(self, retriever, mock_redis):
        loop_thread = threading.get_ident()
        seen_threads = []

        def _search(query_obj, query_params=None):
            seen_threads.append(threading.get_ident())
            results = MagicMock()
            results.docs = [_make_doc("t1", "db1", 0.1)]
            return results

        mock_redis.ft.return_value.search.side_effect = _search
        result = await retriever.retrieve_async("query")
        assert [item["table_name"] for item in result] == ["t1"]
        assert seen_threads and seen_threads[0] != loop_thread


class TestBuildSubSchemaConcurrency:
    """build_sub_schema 与并发延迟加载列信息的互斥"""

    class _SlowColumnLoader:
        """模拟 GreptimeDBSource：按表加载锁 + 在持锁期间逐列写入 fields"""

        def __init__(self, mschema, columns_by_table=None, delay=0.02):
            self.mschema = mschema
            self.columns_by_table = columns_by_table or {}
            self.delay = delay
            self._locks = {}
            self._locks_lock = threading.Lock()

        def _get_table_loading_lock(self, full_table_name):
            with self._locks_lock:
                if full_table_name not in self._locks:
                    self._locks[full_table_name] = threading.Lock()
                return self._locks[full_table_name]

        def _load_table_columns(self, schema_name, table_name):
            full_table_name = f"{schema_name}.{table_name}"
            # 与 GreptimeDBSource 一致：fields 非空直接快速返回
            if self.mschema.tables.get(full_table_name, {}).get("fields"):
                return
            lock = self._get_table_loading_lock(full_table_name)
            with lock:
                if self.mschema.tables.get(full_table_name, {}).get("fields"):
                    return
                for i, col in enumerate(self.columns_by_table.get(full_table_name, [])):
                    if i > 0:
                        time.sleep(self.delay)
                    self.mschema.add_field(
                        full_table_name, col, field_type="VARCHAR", comment=""
                    )

    @staticmethod
    def _make_retriever(mschema, db_source):
        cfg = {"index_name": "test_idx", "top_k": 5, "score_threshold": 0.6}
        return SchemaRetriever(
            MagicMock(), MagicMock(), mschema, cfg, db_source=db_source
        )

    @staticmethod
    def _capture_sub_mschema(retriever, table_names):
        """执行 build_sub_schema 并捕获其中的 sub_mschema 对象"""
        captured = []

        class CapturingMSchema(MSchema):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                captured.append(self)

        with patch("xiyan_mcp_server.utils.db_mschema.MSchema", CapturingMSchema):
            schema_str = retriever.build_sub_schema(table_names)
        assert captured, "build_sub_schema 未创建 sub_mschema"
        return schema_str, captured[-1]

    def test_reader_waits_for_partial_load_and_never_sees_partial_columns(self):
        ms = MSchema(db_id="db1")
        ms.add_table("db1.t_slow", fields={})
        loader = self._SlowColumnLoader(ms)
        retriever = self._make_retriever(ms, loader)

        partial_written = threading.Event()
        release_rest = threading.Event()

        def _writer():
            # 模拟加载方持有表级锁，先写入一列，再等待读方并发进入后写入剩余列
            with loader._get_table_loading_lock("db1.t_slow"):
                ms.add_field("db1.t_slow", "col_a", field_type="VARCHAR", comment="")
                partial_written.set()
                assert release_rest.wait(5)
                ms.add_field("db1.t_slow", "col_b", field_type="VARCHAR", comment="")
                ms.add_field("db1.t_slow", "col_c", field_type="VARCHAR", comment="")

        writer = threading.Thread(target=_writer)
        writer.start()
        assert partial_written.wait(5)

        result = {}

        def _reader():
            try:
                result["schema"] = retriever.build_sub_schema(["db1.t_slow"])
            except Exception as e:  # noqa: BLE001
                result["error"] = e

        reader = threading.Thread(target=_reader)
        reader.start()
        # 读方此时已看到部分列（col_a），应被表级锁挡住，等待加载完成
        time.sleep(0.1)
        assert reader.is_alive()
        release_rest.set()
        reader.join(timeout=5)
        writer.join(timeout=5)

        assert "error" not in result
        schema = result["schema"]
        assert "col_a" in schema
        assert "col_b" in schema
        assert "col_c" in schema

    def test_empty_table_reader_waits_for_lock_holder_and_gets_full_columns(self):
        ms = MSchema(db_id="db1")
        ms.add_table("db1.t_empty", fields={})
        loader = self._SlowColumnLoader(ms)
        retriever = self._make_retriever(ms, loader)

        lock = loader._get_table_loading_lock("db1.t_empty")
        holding = threading.Event()
        release = threading.Event()

        def _writer():
            with lock:
                holding.set()
                assert release.wait(5)
                ms.add_field("db1.t_empty", "col_x", field_type="VARCHAR", comment="")
                ms.add_field("db1.t_empty", "col_y", field_type="VARCHAR", comment="")

        writer = threading.Thread(target=_writer)
        writer.start()
        assert holding.wait(5)

        result = {}

        def _reader():
            try:
                result["schema"] = retriever.build_sub_schema(["db1.t_empty"])
            except Exception as e:  # noqa: BLE001
                result["error"] = e

        reader = threading.Thread(target=_reader)
        reader.start()
        # 表为空时读方会进入 _load_table_columns 并在其内部锁上等待加载方
        time.sleep(0.1)
        assert reader.is_alive()
        release.set()
        reader.join(timeout=5)
        writer.join(timeout=5)

        assert "error" not in result
        schema = result["schema"]
        assert "col_x" in schema
        assert "col_y" in schema

    def test_sub_schema_fields_is_not_same_object_as_main_mschema(self):
        ms = MSchema(db_id="db1")
        ms.add_table("db1.t_loaded", fields={})
        ms.add_field("db1.t_loaded", "id", field_type="INT", comment="")
        loader = self._SlowColumnLoader(ms)
        retriever = self._make_retriever(ms, loader)

        schema_str, sub_mschema = self._capture_sub_mschema(
            retriever, ["db1.t_loaded"]
        )

        assert "id" in schema_str
        main_fields = ms.tables["db1.t_loaded"]["fields"]
        sub_fields = sub_mschema.tables["db1.t_loaded"]["fields"]
        assert sub_fields is not main_fields

    def test_source_without_loading_lock_keeps_previous_behavior(self):
        ms = MSchema(db_id="db1")
        ms.add_table("db1.t_plain", fields={})
        ms.add_field("db1.t_plain", "id", field_type="INT", comment="")
        db_source = MagicMock(spec=["_load_table_columns"])
        db_source._load_table_columns = MagicMock()
        retriever = self._make_retriever(ms, db_source)

        schema_str, _ = self._capture_sub_mschema(retriever, ["db1.t_plain"])

        assert "id" in schema_str
        db_source._load_table_columns.assert_not_called()
