"""进程级共享状态：关闭标志、运行时控制器、各组件单例

其余模块一律通过 ``state.<名字>`` 访问（例如 ``state.get_db_source()``、
``state.runtime_controller``），不要 ``from .state import ...``：
运行时控制器等属性会在初始化时被重新赋值，测试也在 ``state`` 上打补丁。
"""

import asyncio
import logging
import sys
import threading
from typing import Optional

from . import config
from .runtime import RuntimeController
from .utils.db_source import HITLSQLDatabase
from .utils.db_util import init_db_conn
from .utils.hdfs_async import AsyncHDFSUploader
from .utils.hdfs_util import HDFSUploader

logger = logging.getLogger("xiyan_mcp_server")


def create_db_source(db_engine, dialect: str, db_name: str = '', system_prefix: str = ''):
    """根据方言创建合适的数据源"""
    if dialect.lower() in ('greptimedb', 'greptimedb_mysql'):
        from .utils.greptimedb_source import GreptimeDBSource
        return GreptimeDBSource(db_engine, db_name=db_name, system_prefix=system_prefix)
    else:
        return HITLSQLDatabase(db_engine)


# ── 主 LLM 并发限流 ──
# 同步 OpenAI 客户端调 vLLM 时阻塞线程，包到 run_in_executor 后用 Semaphore
# 限制同时进行的 LLM 请求数（=同时打到 vLLM 的 query 数）。
# 默认 2：既能拆掉"两个 batch 排队"的瓶颈，又不压爆 vLLM KV cache；
# 如需更高吞吐，可按 vLLM 显存余量上调。
llm_semaphore = asyncio.Semaphore(2)

# 优雅关闭机制（由 RuntimeController 统一管理，保留兼容标志）
_shutting_down = False
_shutdown_lock = threading.Lock()

# 全局 RuntimeController（在 lifespan 中初始化）
runtime_controller: Optional[RuntimeController] = None

# 全局 Async HDFS 上传器（在 lifespan 中初始化）
async_hdfs_uploader: Optional[AsyncHDFSUploader] = None


def get_runtime_controller() -> Optional[RuntimeController]:
    """获取全局 RuntimeController"""
    return runtime_controller


def is_shutting_down():
    """检查服务器是否正在关闭"""
    rc = runtime_controller
    if rc is not None:
        return rc.admission.is_draining
    with _shutdown_lock:
        return _shutting_down


def signal_handler(sig, frame):
    """
    处理退出信号（兼容旧路径，新路径由 lifespan 管理）

    当 RuntimeController 存在时，仅设置 draining 标志，
    实际关闭由 FastMCP lifespan 和 Uvicorn 管理。
    """
    global _shutting_down

    rc = runtime_controller
    if rc is not None:
        # 新路径：标记 draining，然后退出（触发 lifespan 关闭流程）
        rc.admission.start_draining()
        logger.info(f"收到信号 {sig}，已标记 draining，等待 lifespan 关闭...")
        sys.exit(0)

    # 旧路径兼容（无 RuntimeController 时）
    with _shutdown_lock:
        if _shutting_down:
            return
        _shutting_down = True

    logger.info(f"收到信号 {sig}，开始优雅关闭服务器...")
    sys.exit(0)


# 全局数据库引擎单例（避免连接池泄漏）
_db_engine = None
_db_engine_lock = threading.Lock()  # 立即初始化，避免竞态条件


def get_db_engine():
    """获取全局数据库引擎单例，避免每次请求创建新引擎导致连接池泄漏"""
    global _db_engine
    if _db_engine is None:
        with _db_engine_lock:
            # Double-check locking
            if _db_engine is None:
                _db_engine = init_db_conn(config.global_xiyan_db_config, pool_config=config.DB_POOL_CONFIG)
                logger.info("全局数据库引擎已初始化")
    return _db_engine


# 全局 db_source 单例（避免每个请求重复创建数据源对象）
_db_source = None
_db_source_lock = threading.Lock()


def get_db_source():
    """获取全局数据源单例（线程安全）

    共享同一个 db_source 对象，底层的 SQLAlchemy Engine 连接池已共享，
    同时避免 HITLSQLDatabase/GreptimeDBSource 的重复初始化开销
    （如 MetaData reflect、表列表加载等）。
    """
    global _db_source
    if _db_source is None:
        with _db_source_lock:
            if _db_source is None:
                _db_source = create_db_source(
                    get_db_engine(), config.dialect,
                    config.global_db_config.get("database", ""),
                    system_prefix=config.global_system_prefix
                )
                logger.info("全局 db_source 已初始化")
    return _db_source


# 全局 Redis 客户端单例（线程安全）
_redis_client = None
_redis_client_lock = threading.Lock()  # 立即初始化，避免竞态条件


def get_redis_client():
    """获取全局 Redis 客户端单例（线程安全）"""
    global _redis_client
    if _redis_client is None:
        with _redis_client_lock:
            if _redis_client is None:
                try:
                    import redis
                    _redis_client = redis.Redis(
                        host=config.redis_config.get("host", "localhost"),
                        port=config.redis_config.get("port", 6379),
                        password=config.redis_config.get("password") or None,
                        decode_responses=False
                    )
                    _redis_client.ping()
                    logger.info("Redis 客户端已初始化")
                except Exception as e:
                    logger.error(f"Redis 连接失败: {e}")
                    raise
    return _redis_client


# 全局 Embedding 服务单例（线程安全）
_embedding_service = None
_embedding_service_lock = threading.Lock()  # 立即初始化，避免竞态条件


def get_embedding_service():
    """获取全局 Embedding 服务单例（线程安全）"""
    global _embedding_service
    if _embedding_service is None:
        with _embedding_service_lock:
            if _embedding_service is None:
                try:
                    from .utils.embedding_service import EmbeddingService
                    _embedding_service = EmbeddingService(config.embedding_config)
                    logger.info(f"Embedding 模型已加载: {config.embedding_config.get('model', 'default')}")
                except Exception as e:
                    logger.error(f"Embedding 服务初始化失败: {e}")
                    raise
    return _embedding_service


# 全局 HDFS 上传器单例（线程安全）
_hdfs_uploader = None
_hdfs_uploader_lock = threading.Lock()


def get_hdfs_uploader():
    """获取全局 HDFS 上传器单例（线程安全）"""
    global _hdfs_uploader
    if _hdfs_uploader is None:
        with _hdfs_uploader_lock:
            if _hdfs_uploader is None:
                try:
                    _hdfs_uploader = HDFSUploader(config.hdfs_config)
                    logger.info(f"HDFS 上传器已初始化: {config.hdfs_config.get('remote_host')}")
                except Exception as e:
                    logger.error(f"HDFS 上传器初始化失败: {e}")
                    raise
    return _hdfs_uploader


# 初始化 Schema 检索器（如果启用）
schema_retriever = None
_schema_retriever_lock = threading.Lock()  # 立即初始化，避免竞态条件

# 初始化 Stage 2 筛选器（如果启用）
_stage2_filter = None
_stage2_filter_lock = threading.Lock()


def get_stage2_filter():
    """获取全局 Stage2Filter 单例（线程安全）"""
    global _stage2_filter
    if _stage2_filter is None:
        with _stage2_filter_lock:
            if _stage2_filter is None:
                from .utils.stage2_filter import Stage2Filter
                _stage2_filter = Stage2Filter(config.STAGE2_CONFIG)
                logger.info("Stage2Filter 已初始化")
    return _stage2_filter


def get_schema_retriever(db_source):
    """获取全局 Schema 检索器单例（线程安全，避免重复初始化检查）"""
    global schema_retriever
    if schema_retriever is None:
        with _schema_retriever_lock:
            if schema_retriever is None:
                from .utils.schema_retriever import SchemaRetriever
                # 仅在 stage2 启用时构造 Stage2Filter
                stage2_filter = get_stage2_filter() if config.STAGE2_CONFIG.get("enabled") else None
                schema_retriever = SchemaRetriever(
                    get_redis_client(),
                    get_embedding_service(),
                    db_source.mschema,
                    config.RETRIEVER_CONFIG,
                    db_source=db_source,
                    stage2_filter=stage2_filter,
                )
                logger.info("Schema 检索器已初始化")
    return schema_retriever
