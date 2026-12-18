"""运行时组件初始化（_ensure_runtime_initialized / app_lifespan / 启动时初始化）单元测试"""

import asyncio

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from xiyan_mcp_server import http_routes, lifespan, server
from xiyan_mcp_server import config, schema_env, state


class _FakeController:
    instances = 0

    def __init__(self, config):
        type(self).instances += 1
        self.config = config
        self.is_ready = False
        self.init_error = None

    async def start_lag_monitor(self):
        await asyncio.sleep(0)

    def mark_ready(self):
        self.is_ready = True

    def mark_init_failed(self, error):
        self.init_error = error


class _FakeTracker:
    async def start(self):
        # 让出事件循环，模拟真实初始化中的 await，暴露并发重复初始化问题
        await asyncio.sleep(0.01)


@pytest.fixture
def fake_runtime(monkeypatch):
    """替换所有运行时组件，记录调用次数，并在测试前后重置模块级状态"""
    calls = {"sql": 0, "gateway": 0, "tracker": 0}

    def _init_sql_manager(**kwargs):
        calls["sql"] += 1

    def _init_llm_gateway(**kwargs):
        calls["gateway"] += 1

    def _init_async_tracker(**kwargs):
        calls["tracker"] += 1
        return _FakeTracker()

    _FakeController.instances = 0
    monkeypatch.setattr(lifespan, "RuntimeController", _FakeController)
    monkeypatch.setattr(lifespan, "init_sql_manager", _init_sql_manager)
    monkeypatch.setattr(lifespan, "init_llm_gateway", _init_llm_gateway)
    monkeypatch.setattr(lifespan, "init_async_tracker", _init_async_tracker)
    monkeypatch.setattr(config, "hdfs_enabled", False)
    monkeypatch.setattr(schema_env, "schema_filter_enabled", False)
    monkeypatch.setattr(lifespan, "lifespan_initialized", False)
    monkeypatch.setattr(state, "runtime_controller", None)
    monkeypatch.setattr(lifespan, "runtime_init_error", None)
    monkeypatch.setattr(lifespan, "_runtime_init_lock", None)
    monkeypatch.setattr(lifespan, "_runtime_init_lock_loop", None)
    return calls


async def _enter_session_lifespan():
    async with lifespan.app_lifespan(None):
        await asyncio.sleep(0)


async def test_concurrent_sessions_initialize_only_once(fake_runtime):
    await asyncio.gather(*[_enter_session_lifespan() for _ in range(8)])

    assert fake_runtime == {"sql": 1, "gateway": 1, "tracker": 1}
    assert _FakeController.instances == 1
    assert lifespan.lifespan_initialized is True
    assert state.runtime_controller.is_ready is True


async def test_failed_init_is_recorded_and_retried(fake_runtime, monkeypatch):
    def _boom(**kwargs):
        raise RuntimeError("gateway down")

    monkeypatch.setattr(lifespan, "init_llm_gateway", _boom)
    with pytest.raises(RuntimeError, match="gateway down"):
        await lifespan._ensure_runtime_initialized()
    assert lifespan.lifespan_initialized is False
    assert lifespan.runtime_init_error == "gateway down"
    assert state.runtime_controller.init_error == "gateway down"

    # 故障恢复后，下一次调用会重新初始化并清除错误
    monkeypatch.setattr(lifespan, "init_llm_gateway", lambda **kwargs: None)
    await lifespan._ensure_runtime_initialized()
    assert lifespan.lifespan_initialized is True
    assert lifespan.runtime_init_error is None


def _build_app():
    """与 main() 相同的装配方式：健康检查路由 + 启动时初始化"""
    lifespan_events = []

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def original_lifespan(app):
        lifespan_events.append("enter")
        yield
        lifespan_events.append("exit")

    app = Starlette(lifespan=original_lifespan)
    http_routes.add_health_routes(app)
    lifespan.wrap_app_with_runtime_init(app)
    return app, lifespan_events


def test_ready_without_any_mcp_session(fake_runtime):
    app, lifespan_events = _build_app()
    with TestClient(app) as client:
        resp = client.get("/health/ready")
        assert resp.status_code == 200
        assert resp.text == "ready"
    # 原有 lifespan（MCP session manager）照常进入和退出
    assert lifespan_events == ["enter", "exit"]
    assert fake_runtime["sql"] == 1


def test_startup_init_failure_keeps_serving_and_reports_503(fake_runtime, monkeypatch):
    def _boom(**kwargs):
        raise ValueError("bad config")

    monkeypatch.setattr(lifespan, "init_sql_manager", _boom)
    app, lifespan_events = _build_app()
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        resp = client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.text == "init failed"
    assert lifespan_events == ["enter", "exit"]


def test_streamable_http_app_lifespan_can_be_wrapped():
    """FastMCP 的 streamable-http app 暴露 router.lifespan_context，可被包装"""
    app = server.mcp.streamable_http_app()
    assert callable(app.router.lifespan_context)
