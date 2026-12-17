"""运行时组件初始化：进程内只执行一次的 RuntimeController / SQL 执行管理器 / LLM Gateway 等初始化，
以及 FastMCP 的 per-session lifespan 和 streamable-http 启动时初始化包装。"""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional

from . import config, schema_env, state
from .runtime import RuntimeConfig, RuntimeController
from .utils.sql_executor import init_sql_manager
from .utils.tracker_async import init_async_tracker
from .utils.llm_gateway import init_llm_gateway
from .utils.hdfs_async import AsyncHDFSUploader
from .utils.embedding_async import init_async_embedding

logger = logging.getLogger("xiyan_mcp_server")

# ── 运行时组件初始化（进程内只执行一次） ──
# FastMCP 的 lifespan 是 per-session 的（每次客户端 initialize 触发一次），不是 per-server。
# 因此：
# - streamable-http 模式下，在 HTTP 服务启动时就初始化（见 wrap_app_with_runtime_init），
#   /health/ready 不必等到第一个 MCP 会话；
# - 各 session 的 lifespan 仍会调用 _ensure_runtime_initialized()（stdio / sse 模式靠它初始化），
#   已初始化时直接返回；初始化过程加锁，多个会话同时到达也只初始化一次；
# - 清理不在 session 结束时执行，而是由进程退出时的 signal handler 处理。
lifespan_initialized = False
runtime_init_error: Optional[str] = None
_runtime_init_lock: Optional[asyncio.Lock] = None
_runtime_init_lock_loop: Optional[asyncio.AbstractEventLoop] = None


def _get_runtime_init_lock() -> asyncio.Lock:
    """返回绑定到当前事件循环的初始化锁（事件循环变化时重建，便于测试）"""
    global _runtime_init_lock, _runtime_init_lock_loop
    loop = asyncio.get_running_loop()
    if _runtime_init_lock is None or _runtime_init_lock_loop is not loop:
        _runtime_init_lock = asyncio.Lock()
        _runtime_init_lock_loop = loop
    return _runtime_init_lock


async def _ensure_runtime_initialized() -> None:
    """初始化 RuntimeController、SqlExecutionManager、LLM Gateway、AsyncTracker 等（幂等、串行）

    初始化失败时记录错误并抛出；之后的调用会再次尝试初始化。
    """
    global lifespan_initialized, runtime_init_error
    if lifespan_initialized:
        return
    async with _get_runtime_init_lock():
        if lifespan_initialized:
            return
        try:
            # 1. 解析运行时配置
            runtime_config = RuntimeConfig.from_dict(config.global_config)
            runtime_config.validate()
            logger.info(f"运行时配置已加载: max_in_flight={runtime_config.max_in_flight}, "
                        f"max_waiters={runtime_config.max_waiters}")
            
            # 2. 创建 RuntimeController
            rc = RuntimeController(runtime_config)
            state.runtime_controller = rc
            
            # 3. 初始化 SqlExecutionManager
            init_sql_manager(
                sql_concurrency=runtime_config.concurrency.sql,
                slot_wait_seconds=runtime_config.admission_wait_seconds,
                query_timeout_seconds=runtime_config.database.query_timeout_seconds,
            )
            
            # 4. 初始化 LLM Gateway
            init_llm_gateway(default_group_concurrency=runtime_config.concurrency.llm)
            
            # 5. 初始化 AsyncQueryTracker
            tracker = init_async_tracker(
                queue_capacity=runtime_config.tracker.queue_capacity,
                batch_size=runtime_config.tracker.batch_size,
                flush_interval_seconds=runtime_config.tracker.flush_interval_seconds,
                shutdown_flush_seconds=runtime_config.tracker.shutdown_flush_seconds,
            )
            await tracker.start()
            
            # 6. 启动事件循环延迟监控
            await rc.start_lag_monitor()
            
            # 7. 初始化 Async HDFS 上传器（仅当 HDFS 启用时）
            if config.hdfs_enabled:
                state.async_hdfs_uploader = AsyncHDFSUploader(
                    config.hdfs_config,
                    timeouts=runtime_config.hdfs_timeouts,
                    max_concurrency=runtime_config.concurrency.hdfs,
                )
                logger.info("异步 HDFS 上传器已初始化")
            
            # 8. 初始化 Async Embedding（仅当 Schema 过滤启用时）
            if schema_env.schema_filter_enabled:
                embedding_svc = init_async_embedding(
                    config.embedding_config,
                    schema_metadata_concurrency=runtime_config.concurrency.schema_metadata,
                )
                await embedding_svc.start()
            
            # 9. 标记 ready
            rc.mark_ready()
            lifespan_initialized = True
            logger.info("运行时组件初始化完成，服务已就绪")
            
            runtime_init_error = None
        except Exception as e:
            logger.error(f"运行时组件初始化失败: {e}", exc_info=True)
            runtime_init_error = str(e)
            if state.runtime_controller is not None:
                state.runtime_controller.mark_init_failed(str(e))
            raise


@asynccontextmanager
async def app_lifespan(app):
    """FastMCP lifespan（per-session）：确保运行时组件已初始化"""
    await _ensure_runtime_initialized()

    yield

    # session 结束时不做任何清理。
    # FastMCP lifespan 是 per-session 的，客户端断开不应影响服务器状态。
    # 资源清理由进程退出时的 signal handler + sys.exit(0) 处理。


def wrap_app_with_runtime_init(app) -> None:
    """让 Starlette app 在启动时（而不是第一个 MCP 会话时）初始化运行时组件

    初始化失败不阻止服务启动：/health/ready 返回 503，后续会话会再次尝试初始化。
    """
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan_with_runtime_init(starlette_app):
        try:
            await _ensure_runtime_initialized()
        except Exception:
            logger.error("启动时初始化运行时组件失败，/health/ready 将返回 503，后续会话会重试初始化")
        async with original_lifespan(starlette_app) as lifespan_state:
            yield lifespan_state

    app.router.lifespan_context = lifespan_with_runtime_init
