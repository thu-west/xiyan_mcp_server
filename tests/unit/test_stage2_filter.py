"""stage2_filter.py 单元测试（P2-GAP-14）"""

import inspect
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from xiyan_mcp_server.runtime import Deadline, DeadlineExceeded
from xiyan_mcp_server.utils import stage2_filter as stage2_filter_module
from xiyan_mcp_server.utils.llm_gateway import AsyncLLMGateway
from xiyan_mcp_server.utils.stage2_filter import Stage2Filter, Stage2FilterError


def _make_stage2_filter():
    f = Stage2Filter.__new__(Stage2Filter)
    return f


def _make_completion(raw: str = '["t1", "t2"]'):
    completion = MagicMock()
    completion.choices = [MagicMock()]
    completion.choices[0].message.content = raw
    return completion


class _TrackingSemaphore:
    """记录 _STAGE2_SEM 的进入/退出次数，用于验证限流上下文"""

    def __init__(self):
        self.entered = 0
        self.exited = 0

    async def __aenter__(self):
        self.entered += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.exited += 1
        return False


class TestBuildCandidatesBlock:
    """_build_candidates_block"""

    def test_table_name_only(self):
        f = _make_stage2_filter()
        candidates = [{"table_name": "t1"}]
        result = f._build_candidates_block(candidates)
        assert "1. t1" in result

    def test_with_embedding_content(self):
        f = _make_stage2_filter()
        candidates = [{"table_name": "t1", "embedding_content": "CPU 使用率表"}]
        result = f._build_candidates_block(candidates)
        assert "t1" in result
        assert "CPU 使用率表" in result

    def test_with_friendly_name_and_description(self):
        f = _make_stage2_filter()
        candidates = [
            {"table_name": "t1", "friendly_name": "CPU", "description": "A" * 300}
        ]
        result = f._build_candidates_block(candidates)
        assert "CPU" in result
        assert "..." in result

    def test_multiple_candidates(self):
        f = _make_stage2_filter()
        candidates = [{"table_name": f"t{i}"} for i in range(3)]
        result = f._build_candidates_block(candidates)
        assert "1. t0" in result
        assert "2. t1" in result
        assert "3. t2" in result


class TestParseTableNames:
    """_parse_table_names"""

    def test_plain_json_array(self):
        f = _make_stage2_filter()
        result = f._parse_table_names('["t1", "t2", "t3"]')
        assert result == ["t1", "t2", "t3"]

    def test_markdown_wrapped(self):
        f = _make_stage2_filter()
        result = f._parse_table_names('```json\n["t1", "t2"]\n```')
        assert result == ["t1", "t2"]

    def test_plain_list_string(self):
        f = _make_stage2_filter()
        result = f._parse_table_names('["t1", "t2"]')
        assert result == ["t1", "t2"]

    def test_think_tag_stripped(self):
        f = _make_stage2_filter()
        raw = "<think>分析</think>\n" + '["t1", "t2"]'
        result = f._parse_table_names(raw)
        assert result == ["t1", "t2"]

    def test_regex_fallback(self):
        f = _make_stage2_filter()
        result = f._parse_table_names('some text ["t1", "t2"] more text')
        assert result == ["t1", "t2"]

    def test_empty_raises(self):
        f = _make_stage2_filter()
        with pytest.raises(Stage2FilterError, match="输出为空"):
            f._parse_table_names("")

    def test_invalid_json_raises(self):
        f = _make_stage2_filter()
        with pytest.raises(Stage2FilterError, match="未能从模型输出中提取表名数组"):
            f._parse_table_names("not json at all")

    def test_non_list_json_raises(self):
        f = _make_stage2_filter()
        with pytest.raises(Stage2FilterError, match="未能从模型输出中提取表名数组"):
            f._parse_table_names('{"key": "value"}')


class TestFilterModelCall:
    """filter() 的模型调用路径：LLM 网关 / 内部客户端兜底"""

    CANDIDATES = [
        {"table_name": "t1", "description": "table one"},
        {"table_name": "t2", "description": "table two"},
        {"table_name": "t3", "description": "table three"},
    ]

    def _make_filter(self, **overrides):
        config = {
            "model_name": "qwen3-test",
            "api_url": "http://localhost:8001/v1/",
            "api_key": "test-key",
            "temperature": 0.3,
            "timeout": 120,
            "enable_thinking": False,
        }
        config.update(overrides)
        f = Stage2Filter(config)
        f._client = MagicMock()
        f._client.chat.completions.create = AsyncMock(
            return_value=_make_completion()
        )
        return f

    def _make_gateway_mock(self):
        gateway = MagicMock()
        gateway.chat_completion = AsyncMock(return_value=_make_completion())
        return gateway

    def test_filter_signature_deadline_keyword_only(self):
        """与 WP-D 约定的接口：deadline 为 keyword-only，默认 None"""
        params = inspect.signature(Stage2Filter.filter).parameters
        assert list(params) == ["self", "query", "candidates", "top_m", "deadline"]
        assert params["deadline"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["deadline"].default is None

    def test_init_client_disables_retries(self):
        """内部客户端关闭 SDK 重试，避免超时被重试放大"""
        f = Stage2Filter({"api_url": "http://localhost:8001/v1/", "timeout": 120})
        assert f._client.max_retries == 0

    @pytest.mark.asyncio
    async def test_uses_gateway_when_deadline_and_gateway_present(self, monkeypatch):
        """有 deadline 且有网关：走 gateway.chat_completion，不走内部客户端"""
        f = self._make_filter(timeout=120, temperature=0.3)
        gateway = self._make_gateway_mock()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)
        sem = _TrackingSemaphore()
        monkeypatch.setattr(stage2_filter_module, "_STAGE2_SEM", sem)

        deadline = Deadline.after(30)
        remaining_before = deadline.remaining()
        kept = await f.filter(
            "cpu usage", self.CANDIDATES, top_m=2, deadline=deadline
        )

        assert [c["table_name"] for c in kept] == ["t1", "t2"]
        gateway.chat_completion.assert_awaited_once()
        kwargs = gateway.chat_completion.await_args.kwargs
        assert kwargs["base_url"] == f.api_url
        assert kwargs["api_key"] == f.api_key
        assert kwargs["model"] == f.model_name
        assert kwargs["deadline"] is deadline
        assert kwargs["group"] == "stage2"
        assert kwargs["temperature"] == 0.3
        assert kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        # 请求级超时取配置 timeout 与 deadline 剩余时间的较小值
        assert kwargs["timeout"] <= min(f.timeout, remaining_before)
        assert kwargs["timeout"] > 0
        messages = kwargs["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "cpu usage" in messages[0]["content"]
        # 网关路径不触碰内部客户端与 _STAGE2_SEM
        f._client.chat.completions.create.assert_not_awaited()
        assert sem.entered == 0

    @pytest.mark.asyncio
    async def test_gateway_timeout_capped_by_config_timeout(self, monkeypatch):
        """配置 timeout 小于 deadline 剩余时间时，取配置 timeout"""
        f = self._make_filter(timeout=5)
        gateway = self._make_gateway_mock()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)

        deadline = Deadline.after(60)
        await f.filter("q", self.CANDIDATES, top_m=2, deadline=deadline)

        kwargs = gateway.chat_completion.await_args.kwargs
        assert kwargs["timeout"] == pytest.approx(5.0, abs=1e-6)

    @pytest.mark.asyncio
    async def test_gateway_request_timeout_overrides_default(self, monkeypatch):
        """传入的 timeout 经网关 **kwargs 覆盖 create_kwargs 默认 timeout"""
        f = self._make_filter(timeout=5)
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_make_completion()
        )
        gateway = AsyncLLMGateway(default_group_concurrency=2)
        gateway._get_or_create_client = lambda *a, **kw: mock_client
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)

        deadline = Deadline.after(60)
        kept = await f.filter("q", self.CANDIDATES, top_m=2, deadline=deadline)
        await gateway.close()

        assert [c["table_name"] for c in kept] == ["t1", "t2"]
        create_kwargs = mock_client.chat.completions.create.await_args.kwargs
        # 配置 timeout=5 小于 deadline 剩余约 60 秒，应覆盖网关默认值
        assert create_kwargs["timeout"] == pytest.approx(5.0, abs=1e-6)
        assert create_kwargs["timeout"] < deadline.remaining()
        assert create_kwargs["model"] == f.model_name
        assert create_kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }

    @pytest.mark.asyncio
    async def test_gateway_resolved_at_call_time(self, monkeypatch):
        """网关在调用时获取：构造后才初始化的网关也能生效"""
        state = {"gateway": None}
        monkeypatch.setattr(
            stage2_filter_module, "get_llm_gateway", lambda: state["gateway"]
        )

        f = self._make_filter()  # 构造时网关尚未初始化
        gateway = self._make_gateway_mock()
        state["gateway"] = gateway

        await f.filter("q", self.CANDIDATES, top_m=2, deadline=Deadline.after(30))

        gateway.chat_completion.assert_awaited_once()
        f._client.chat.completions.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fallback_to_client_when_no_deadline(self, monkeypatch):
        """deadline=None 时即使网关存在也走内部客户端，并受 _STAGE2_SEM 限流"""
        f = self._make_filter()
        gateway = self._make_gateway_mock()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)
        sem = _TrackingSemaphore()
        monkeypatch.setattr(stage2_filter_module, "_STAGE2_SEM", sem)

        sem_state = {}

        async def fake_create(**kwargs):
            sem_state["entered"] = sem.entered
            sem_state["exited"] = sem.exited
            return _make_completion()

        f._client.chat.completions.create = AsyncMock(side_effect=fake_create)

        kept = await f.filter("q", self.CANDIDATES, top_m=2)

        assert [c["table_name"] for c in kept] == ["t1", "t2"]
        f._client.chat.completions.create.assert_awaited_once()
        gateway.chat_completion.assert_not_awaited()
        # 模型调用发生在 _STAGE2_SEM 的上下文内
        assert sem_state == {"entered": 1, "exited": 0}
        assert sem.entered == 1
        assert sem.exited == 1
        create_kwargs = f._client.chat.completions.create.await_args.kwargs
        assert create_kwargs["model"] == f.model_name
        assert create_kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        assert "timeout" not in create_kwargs

    @pytest.mark.asyncio
    async def test_fallback_to_client_when_gateway_is_none(self, monkeypatch):
        """网关未初始化时退回内部客户端，并受 _STAGE2_SEM 限流"""
        f = self._make_filter()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: None)
        sem = _TrackingSemaphore()
        monkeypatch.setattr(stage2_filter_module, "_STAGE2_SEM", sem)

        deadline = Deadline.after(30)
        kept = await f.filter("q", self.CANDIDATES, top_m=2, deadline=deadline)

        assert [c["table_name"] for c in kept] == ["t1", "t2"]
        f._client.chat.completions.create.assert_awaited_once()
        assert sem.entered == 1
        assert sem.exited == 1

    @pytest.mark.asyncio
    async def test_gateway_deadline_exceeded_wrapped(self, monkeypatch, caplog):
        """网关抛出 DeadlineExceeded 时包装为 Stage2FilterError"""
        f = self._make_filter()
        gateway = MagicMock()
        gateway.chat_completion = AsyncMock(
            side_effect=DeadlineExceeded("请求处理超时")
        )
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)

        with caplog.at_level(logging.ERROR):
            with pytest.raises(Stage2FilterError, match="DeadlineExceeded") as exc:
                await f.filter(
                    "q", self.CANDIDATES, top_m=2, deadline=Deadline.after(30)
                )

        assert isinstance(exc.value.__cause__, DeadlineExceeded)
        assert "Stage2 模型调用失败" in caplog.text
        assert "Stage2 失败时 prompt 前 200 字符" in caplog.text
        assert "Stage2 失败时 prompt 末 200 字符" in caplog.text

    @pytest.mark.asyncio
    async def test_gateway_generic_error_wrapped(self, monkeypatch):
        """网关抛出一般异常时包装为 Stage2FilterError"""
        f = self._make_filter()
        gateway = MagicMock()
        gateway.chat_completion = AsyncMock(side_effect=RuntimeError("boom"))
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)

        with pytest.raises(Stage2FilterError, match="boom") as exc:
            await f.filter("q", self.CANDIDATES, top_m=2, deadline=Deadline.after(30))

        assert isinstance(exc.value.__cause__, RuntimeError)

    @pytest.mark.asyncio
    async def test_client_error_wrapped(self, monkeypatch):
        """兜底路径下内部客户端抛异常同样包装为 Stage2FilterError"""
        f = self._make_filter()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: None)
        monkeypatch.setattr(stage2_filter_module, "_STAGE2_SEM", _TrackingSemaphore())
        f._client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("client boom")
        )

        with pytest.raises(Stage2FilterError, match="client boom") as exc:
            await f.filter("q", self.CANDIDATES, top_m=2)

        assert isinstance(exc.value.__cause__, RuntimeError)

    @pytest.mark.asyncio
    async def test_skip_model_when_candidates_leq_top_m(self, monkeypatch):
        """候选数 ≤ top_m 时不调用任何模型"""
        f = self._make_filter()
        gateway = self._make_gateway_mock()
        monkeypatch.setattr(stage2_filter_module, "get_llm_gateway", lambda: gateway)
        sem = _TrackingSemaphore()
        monkeypatch.setattr(stage2_filter_module, "_STAGE2_SEM", sem)

        candidates = [{"table_name": "t1"}, {"table_name": "t2"}]
        kept = await f.filter("q", candidates, top_m=2, deadline=Deadline.after(30))

        assert kept == candidates
        gateway.chat_completion.assert_not_awaited()
        f._client.chat.completions.create.assert_not_awaited()
        assert sem.entered == 0
