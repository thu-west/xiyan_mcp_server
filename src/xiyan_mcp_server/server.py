import argparse
import asyncio
import logging
import os
import signal
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, Optional

from starlette.middleware.trustedhost import TrustedHostMiddleware

from mcp.server import FastMCP
from mcp.types import TextContent

from . import config, schema_env, sql_pipeline, state
from .database_env import DataBaseEnv
from .runtime import (
    Deadline, DeadlineExceeded, ErrorCode, ServiceError,
    RuntimeConfig, RuntimeController, error_response,
)
from .utils.hdfs_util import HDFSUploader, convert_to_parquet_and_upload
from .utils.llm_util import call_openai_sdk_async
from .utils.query_tracker import (
    get_query_tracker, extract_relevant_schema, count_available_tables,
)
from .utils.sql_executor import init_sql_manager
from .utils.tracker_async import init_async_tracker, get_async_tracker
from .utils.llm_gateway import init_llm_gateway, get_llm_gateway
from .utils.hdfs_async import AsyncHDFSUploader
from .utils.embedding_async import init_async_embedding

# scripts/run_judge_batch.py 通过 server 导入 create_db_source，保留这个导出
from .state import create_db_source as create_db_source

logger = logging.getLogger("xiyan_mcp_server")

signal.signal(signal.SIGINT, state.signal_handler)
signal.signal(signal.SIGTERM, state.signal_handler)

logger.info("正在初始化 FastMCP...")

# ── 运行时组件初始化（进程内只执行一次） ──
# FastMCP 的 lifespan 是 per-session 的（每次客户端 initialize 触发一次），不是 per-server。
# 因此：
# - streamable-http 模式下，在 HTTP 服务启动时就初始化（见 _wrap_app_with_runtime_init），
#   /health/ready 不必等到第一个 MCP 会话；
# - 各 session 的 lifespan 仍会调用 _ensure_runtime_initialized()（stdio / sse 模式靠它初始化），
#   已初始化时直接返回；初始化过程加锁，多个会话同时到达也只初始化一次；
# - 清理不在 session 结束时执行，而是由进程退出时的 signal handler 处理。
_lifespan_initialized = False
_runtime_init_error: Optional[str] = None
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
    global _lifespan_initialized, _runtime_init_error
    if _lifespan_initialized:
        return
    async with _get_runtime_init_lock():
        if _lifespan_initialized:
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
            _lifespan_initialized = True
            logger.info("运行时组件初始化完成，服务已就绪")
            
            _runtime_init_error = None
        except Exception as e:
            logger.error(f"运行时组件初始化失败: {e}", exc_info=True)
            _runtime_init_error = str(e)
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


def _wrap_app_with_runtime_init(app) -> None:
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
        async with original_lifespan(starlette_app) as state:
            yield state

    app.router.lifespan_context = lifespan_with_runtime_init


mcp = FastMCP("xiyan", lifespan=app_lifespan, **config.mcp_config)
logger.info("FastMCP 初始化完成")

logger.info("正在注册资源和工具...")
@mcp.resource(
    config.dialect_scheme
    + "://"
    + (
        config.global_db_config.get("db_path", "")
        if config.dialect.lower() == "sqlite"
        else "/" + config.global_db_config.get("database", "")
    )
)
async def read_resource() -> str:
    """读取数据库 Schema，支持 TTL 缓存和表数量限制"""
    # 渲染 Schema 可能触发查库（延迟加载列信息），放到线程中执行，避免阻塞事件循环
    return await asyncio.to_thread(_read_schema_resource_sync)


def _read_schema_resource_sync() -> str:
    """read_resource 的同步实现（在工作线程中执行）"""
    if state.is_shutting_down():
        return "服务器正在关闭，暂时不接受新请求"

    # 检查缓存（带 TTL 检查）
    cache_key = schema_env.get_schema_cache_key(
        config.global_db_config.get("database", ""),
        config.global_system_prefix
    )

    # 尝试从缓存获取
    cached_schema = schema_env.get_schema_from_cache(cache_key)
    if cached_schema is not None:
        return cached_schema

    # 缓存未命中或已过期，生成新的 Schema
    logger.info(f"生成新的 Schema: {cache_key}")
    db_source = state.get_db_source()

    # 限制最大表数为 500
    schema_str = db_source.mschema.to_mschema(max_tables=500)

    # 添加提示信息
    num_tables = len(db_source.mschema.tables)
    if num_tables > 500:
        schema_str += (
            f"\n\n---\n"
            f"注意：数据库共有 {num_tables} 个表，但仅显示前 500 个。"
            f"如需完整 Schema，请使用 Schema 过滤功能筛选相关表。"
        )

    # 存入缓存（带 TTL）
    schema_env.set_schema_to_cache(cache_key, schema_str)

    return schema_str


@mcp.resource(config.dialect_scheme + "://{table_name}", name="read_resource")
async def read_table_resource(table_name: str) -> str:
    """Read table contents."""
    # 反射表结构和查询都是同步 DB I/O，放到线程中执行，避免阻塞事件循环
    return await asyncio.to_thread(_read_table_resource_sync, table_name)


def _read_table_resource_sync(table_name: str) -> str:
    """read_table_resource 的同步实现（在工作线程中执行）"""
    # 单次读取的行数上限，避免整表读入内存
    MAX_ROWS = 1000
    if state.is_shutting_down():
        return "服务器正在关闭，暂时不接受新请求"
    try:
        db_engine = state.get_db_engine()
        db_source = state.get_db_source()

        # 验证表名是否存在（防止SQL注入）- 白名单验证
        if table_name not in db_source.mschema.tables:
            available_tables = ", ".join(list(db_source.mschema.tables.keys())[:10])
            if len(db_source.mschema.tables) > 10:
                available_tables += ", ..."
            raise ValueError(
                f"表 '{table_name}' 不存在。可用的表: {available_tables}"
            )

        # 白名单验证后，使用参数化查询构建
        # 注意：由于 SQLAlchemy 的 text() 不支持表名参数化，我们依赖白名单验证
        # 白名单验证已经确保表名是安全的
        # 不做表反射（GreptimeDBSource 没有 metadata_obj，反射也会多一次查库）：
        # 用轻量 TableClause 构造 SELECT *，“schema.表名”形式拆成 schema 与表名，由方言负责加引号
        from sqlalchemy import literal_column, select, table as table_clause
        schema_name, _, bare_name = table_name.rpartition(".")
        table = table_clause(bare_name, schema=schema_name or None)
        query = select(literal_column("*")).select_from(table).limit(MAX_ROWS)
        # 直接 str(query) 会把 LIMIT 渲染成绑定参数占位符，按字面量编译成可执行 SQL
        query_sql = str(query.compile(dialect=db_engine.dialect, compile_kwargs={"literal_binds": True}))

        records, columns = db_source.fetch_with_column_name(query_sql)
        result = [",".join(map(str, row)) for row in records]
        return "\n".join([",".join(columns)] + result)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Database error: {str(e)}")




async def call_xiyan(
    query: str,
    format_type: str = "markdown",
    stage2_enabled: Optional[bool] = None,
    stage1_n: Optional[int] = None,
    stage2_m: Optional[int] = None,
    run_tag: Optional[str] = None,
    deadline: Optional[Deadline] = None,
) -> str:
    """Fetch the data from database through a natural language query

    Args:
        query: The query in natual language
        format_type: Output format (markdown, json, csv)
        stage2_enabled: 临时覆盖 schema_filter.stage2.enabled（None 走配置默认值）
        stage1_n: 临时覆盖 stage2.stage1_top_n
        stage2_m: 临时覆盖 stage2.stage2_top_m
        run_tag: 实验运行标签；当 batch test 不同 (N,M) 配比时区分用，
                 传入后该次记录会落到 query_tracker_{date}_{tag}.jsonl
    """
    # 检查服务器是否正在关闭
    if state.is_shutting_down():
        return "服务器正在关闭，暂时不接受新请求"

    logger.info(f"Calling tool with arguments: {query}")
    try:
        db_source = state.get_db_source()
    except Exception as e:
        return "数据库连接失败" + str(e)

    logger.info("Calling xiyan")

    # Schema 过滤
    filtered_table_names = []  # 记录传给 LLM 的候选表名
    retrieval_meta: Dict = {}  # 记录二级筛选元数据
    if schema_env.schema_filter_enabled:
        try:
            # 使用封装函数获取 Schema 检索器（线程安全）
            retriever = state.get_schema_retriever(db_source)

            # 检索相关表并构建 Sub-Schema
            table_names, sub_schema, retrieval_meta = await retriever.retrieve_and_build(
                query,
                database=config.global_db_config.get("database"),
                system_prefix=config.global_system_prefix,
                stage2_enabled=stage2_enabled,
                stage1_top_n=stage1_n,
                stage2_top_m=stage2_m,
                deadline=deadline,
            )
            filtered_table_names = table_names[:]  # 复制一份
            logger.info(f"Schema 过滤：检索到 {len(table_names)} 个表: {table_names}")
            logger.debug(f"生成的 Sub-Schema 长度: {len(sub_schema)} 字符")

            # 创建使用 Sub-Schema 的环境
            env = DataBaseEnv(db_source)
            env.mschema_str = sub_schema  # 覆盖为精简 Schema

        except DeadlineExceeded:
            # deadline 已到期时退回也来不及生成 SQL，直接交给入口按超时处理
            raise
        except Exception as e:
            env = schema_env.make_fallback_env(db_source, f"Schema 过滤失败: {e}")
    else:
        env = DataBaseEnv(db_source)
        if schema_env.FULL_TABLE_LIST:
            env.mschema_str = schema_env.build_table_only_mschema(schema_env.FULL_TABLE_LIST)
            logger.info(
                f"全量表模式: 使用 {len(schema_env.FULL_TABLE_LIST)} 张表名构建 M-Schema, "
                f"{len(env.mschema_str)} 字符"
            )

    res = await sql_pipeline.sql_gen_and_execute(env, query, deadline=deadline)

    # --- 记录追踪数据 ---
    tracking = res.pop("_tracking", {})
    if tracking:
        try:
            retries_data = tracking.get("retries", [])
            # 根据修复历史判断最终成功/失败
            if retries_data:
                exec_success = retries_data[-1].get("success", False)
            else:
                exec_success = tracking.get("exec_error") is None
            # result_preview 只取真正的列表数据
            rows = res.get("truncated_results", [])
            if isinstance(rows, list):
                result_rows = len(rows)
                result_preview = rows[:3] if rows else None
            else:
                result_rows = 0
                result_preview = None
            # Schema 过滤的表名列表（传给 LLM 的候选表）
            filtered_tables = filtered_table_names
            tables_used = tracking.get("tables_used", [])
            full_schema = tracking.get("schema_used", "")
            
            # 使用 Async Tracker（如果可用）
            async_tracker = get_async_tracker()
            if async_tracker is not None:
                async_tracker.record({
                    "timestamp": datetime.now().isoformat(),
                    "nl_query": query,
                    "tool": "get_data",
                    "database": config.global_db_config.get("database", ""),
                    "dialect": config.dialect,
                    "format": format_type,
                    "schema_filtered": schema_env.schema_filter_enabled,
                    "initial_sql": tracking.get("initial_sql", ""),
                    "exec_success": exec_success,
                    "exec_error": tracking.get("exec_error"),
                    "error_type": tracking.get("error_type"),
                    "result_rows": result_rows,
                    "result_preview": result_preview,
                    "retry_count": len(retries_data),
                    "retries": retries_data,
                    "total_latency_ms": tracking.get("total_latency_ms", 0),
                    "tables_used": tables_used,
                    "fields": res.get("fields", []),
                    "available_table_count": count_available_tables(full_schema),
                    "relevant_schema": extract_relevant_schema(full_schema, tables_used),
                    "filtered_table_names": filtered_tables,
                    "stage2_enabled": retrieval_meta.get("stage2_enabled"),
                    "stage1_top_n": retrieval_meta.get("stage1_top_n"),
                    "stage2_top_m": retrieval_meta.get("stage2_top_m"),
                    "stage1_tables": retrieval_meta.get("stage1_tables"),
                    "stage2_tables": retrieval_meta.get("stage2_tables"),
                    "stage2_model": retrieval_meta.get("stage2_model"),
                    "run_tag": run_tag,
                    "limit_injected": tracking.get("limit_injected"),
                })
            else:
                # 兼容路径：旧 Tracker
                tracker = get_query_tracker()
                tracker.record_query(
                    nl_query=query,
                    tool="get_data",
                    database=config.global_db_config.get("database", ""),
                    dialect=config.dialect,
                    format_type=format_type,
                    schema_filtered=schema_env.schema_filter_enabled,
                    initial_sql=tracking.get("initial_sql", ""),
                    exec_success=exec_success,
                    exec_error=tracking.get("exec_error"),
                    error_type=tracking.get("error_type"),
                    result_rows=result_rows,
                    result_preview=result_preview,
                    retry_count=len(retries_data),
                    retries=retries_data,
                    total_latency_ms=tracking.get("total_latency_ms", 0),
                    tables_used=tables_used,
                    fields=res.get("fields", []),
                    available_table_count=count_available_tables(full_schema),
                    relevant_schema=extract_relevant_schema(full_schema, tables_used),
                    filtered_table_names=filtered_tables,
                    stage2_enabled=retrieval_meta.get("stage2_enabled"),
                    stage1_top_n=retrieval_meta.get("stage1_top_n"),
                    stage2_top_m=retrieval_meta.get("stage2_top_m"),
                    stage1_tables=retrieval_meta.get("stage1_tables"),
                    stage2_tables=retrieval_meta.get("stage2_tables"),
                    stage2_model=retrieval_meta.get("stage2_model"),
                    run_tag=run_tag,
                    limit_injected=tracking.get("limit_injected"),
                )
        except Exception as e:
            logger.error(f"追踪记录写入失败: {e}", exc_info=True)

    # 检查是否为错误
    if "error" in res:
        return f"错误: {res['error']}"

    # 格式化正常结果
    if "truncated_results" in res:
        return sql_pipeline.format_result(res, format_type)

    # 不应该到达这里，但作为防御性编程
    return f"未知响应格式: {str(res)}"


@mcp.tool()
async def get_data(
    query: str,
    format: str = "markdown",
    stage2_enabled: Optional[bool] = None,
    stage1_n: Optional[int] = None,
    stage2_m: Optional[int] = None,
    run_tag: Optional[str] = None,
) -> list[TextContent]:
    """Fetch the data from database through a natural language query

    Args:
        query: The query in natural language
        format: Output format - 'markdown' (default), 'json', or 'csv'
        stage2_enabled: 临时覆盖配置中的二级筛选开关（None 表示用配置默认值）。
            实验中可逐条切换，例如 True 启用、False 关闭。
        stage1_n: 临时覆盖向量粗召回数量（仅在二级筛选启用时生效）
        stage2_m: 临时覆盖模型精筛保留数量（仅在二级筛选启用时生效）
        run_tag: 实验运行标签（如 "n20m5_flash"），同一天跑不同 (N,M) 配比时区分用；
            传入后追踪文件会变成 query_tracker_{date}_{tag}.jsonl，且每条记录会带 run_tag 字段。
    """
    # ── 准入控制 + 统一 deadline ──
    rc = state.runtime_controller
    if rc is not None:
        try:
            await rc.admission.acquire()
        except ServiceError as e:
            return [TextContent(type="text", text=str(e))]

        try:
            deadline = Deadline.after(rc.config.get_data_deadline_seconds)
            res = await deadline.wait_or_timeout(
                call_xiyan(
                    query,
                    format_type=format,
                    stage2_enabled=stage2_enabled,
                    stage1_n=stage1_n,
                    stage2_m=stage2_m,
                    run_tag=run_tag,
                    deadline=deadline,
                )
            )
            return [TextContent(type="text", text=res)]
        except DeadlineExceeded:
            rc.record_deadline_exceeded()
            return [TextContent(type="text", text=error_response(ErrorCode.DEADLINE_EXCEEDED))]
        except Exception as e:
            logger.error(f"get_data 未预期异常: {e}", exc_info=True)
            return [TextContent(type="text", text=f"内部错误: {str(e)}")]
        finally:
            rc.admission.release()
    else:
        # 兼容路径：无 RuntimeController 时直接调用
        res = await call_xiyan(
            query,
            format_type=format,
            stage2_enabled=stage2_enabled,
            stage1_n=stage1_n,
            stage2_m=stage2_m,
            run_tag=run_tag,
        )
        return [TextContent(type="text", text=res)]


async def extract_hdfs_path_from_query(query: str, deadline: Optional[Deadline] = None) -> str:
    """从自然语言查询中提取 HDFS 存储路径

    支持中文自然语言描述，LLM 会自动识别以下意图：
    - 无路径描述 → 返回空字符串（使用默认时间戳路径）
    - 仅文件名 → 如 "命名为my_report" → 返回 "my_report"
    - 仅目录 → 如 "上传到test_batch目录" → 返回 "test_batch/"
    - 完整路径 → 如 "保存到project/daily_report" → 返回 "project/daily_report"
    """
    import re as _re

    prompt = (
        "从用户查询中提取HDFS存储路径信息。\n"
        "\n"
        "输出格式（严格遵守，只输出路径本身，不要任何额外文字）：\n"
        "- 未指定路径 → 输出: NONE\n"
        "- 仅指定文件名 → 输出文件名（无/）\n"
        "- 仅指定目录 → 输出目录名加/结尾\n"
        "- 指定完整路径 → 输出目录/文件名\n"
        "\n"
        "示例：\n"
        "查询: \"查询数据并上传到HDFS\" → NONE\n"
        "查询: \"查询数据，命名为my_report上传\" → my_report\n"
        "查询: \"查询数据，上传到backup目录\" → backup/\n"
        "查询: \"查询数据，保存到proj/daily_report\" → proj/daily_report\n"
        "\n"
        "用户查询: " + query
    )

    def _parse_response(raw: str) -> str:
        """从 LLM 原始响应中提取路径"""
        if not raw:
            return ""
        # 拆分为行，从最后一行开始找有效内容
        lines = [ln.strip() for ln in raw.strip().split("\n")]
        for line in reversed(lines):
            if not line:
                continue
            # 去掉引号包裹
            line = line.strip("\"'`「」『』")
            # 去掉 markdown 代码块标记
            line = _re.sub(r'^```\w*', '', line)
            line = _re.sub(r'```$', '', line)
            # 去掉可能的前缀（如 "输出:"、"路径:"、"path:" 等）
            line = _re.sub(r'^(输出|路径|path|result)[：:]\s*', '', line, flags=_re.IGNORECASE)
            line = line.strip()
            if not line:
                continue
            if line.upper() in ("NONE", "NULL", "无", "默认", "空", "无路径"):
                return ""
            # 找到有效内容
            return line
        return ""

    try:
        messages = [
            {"role": "user", "content": prompt},
        ]
        param = {
            "model": config.model_config["name"],
            "messages": messages,
            "key": config.model_config["key"],
            "url": config.model_config["url"],
        }
        # 使用 LLM Gateway（如果可用）
        gateway = get_llm_gateway()
        if deadline is None:
            deadline = Deadline.after(30)  # 默认 30秒超时
        if gateway is not None:
            response = await gateway.chat_completion(
                base_url=config.model_config["url"],
                api_key=config.model_config["key"],
                model=config.model_config["name"],
                messages=messages,
                deadline=deadline,
            )
        else:
            async with state.llm_semaphore:
                response = await call_openai_sdk_async(**param)
        raw = response.choices[0].message.content
        logger.info(f"HDFS路径提取 LLM 原始响应: {repr(raw)}")

        content = _parse_response(raw)
        logger.info(f"HDFS路径提取 解析结果: {repr(content)}")

        if not content:
            return ""

        # 路径安全过滤
        content = HDFSUploader._sanitize_path(content)
        return content
    except Exception as e:
        logger.warning(f"提取 HDFS 路径失败（将使用默认路径）: {e}")
        return ""


def _strip_path_clauses(query: str) -> str:
    """从查询中剥离路径/存储相关的描述，保留纯数据查询部分用于 SQL 生成

    避免"存储到xxx路径下"、"命名为xxx上传"等描述被 LLM 误解析为表名或查询条件。
    """
    import re as _re

    path_keywords = [
        '上传', 'HDFS', 'hdfs', '导出', '保存', '存储', '命名', '文件名',
        '目录', '文件夹', '路径', '存放', '写入', '写出', '放在',
    ]
    data_keywords = ['查询', '查', '表格', '表', '数据', '前', '记录', '帮我']

    clauses = _re.split(r'[，,；;]', query)
    kept = []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        is_path = any(kw in clause for kw in path_keywords)
        has_data = any(kw in clause for kw in data_keywords)
        if is_path and not has_data:
            continue
        kept.append(clause)

    result = '，'.join(kept)
    return result if result else query


@mcp.tool()
async def query_and_upload_to_hdfs(query: str, session_id: str = "", hdfs_path: str = "", run_tag: Optional[str] = None) -> list[TextContent]:
    """Execute natural language query and upload results to HDFS in parquet format

    This tool performs the following steps:
    1. Translates natural language to SQL using LLM
    2. Executes the SQL query on the database
    3. Converts results to Parquet format
    4. Uploads the Parquet file to HDFS
    5. Returns the HDFS file path

    Args:
        query: The query in natural language. Can include HDFS path descriptions like:
            - "查询xxx的前10条数据，上传到HDFS" (default path)
            - "查询xxx的前10条数据，命名为my_report上传到HDFS" (custom filename)
            - "查询xxx的前10条数据，上传到HDFS的test_batch目录下" (custom dir)
            - "查询xxx的前10条数据，保存到project/report" (full path)
        session_id: Optional session ID for file naming (ignored if hdfs_path is provided)
        hdfs_path: Custom HDFS storage path. Supports:
            - Empty (default): auto-generate timestamp-based directory and filename
            - "filename": use as filename under timestamp directory
              e.g. "my_report" -> {root}/{ts}_batch_001/parquet/my_report.parquet
            - "dir/": trailing slash means directory, filename auto-generated
              e.g. "project_a/" -> {root}/project_a/{ts}.parquet
            - "dir/filename": full path with filename
              e.g. "project/report" -> {root}/project/report.parquet

    Returns:
        HDFS path where the parquet file is stored (e.g., "/user_custom_data/20250415_143022_batch_001/parquet/result.parquet")

    Raises:
        RuntimeError: If HDFS is not enabled or upload fails
    """
    if not config.hdfs_enabled:
        return [TextContent(
            type="text",
            text="错误: HDFS 功能未启用，请在配置文件中设置 hdfs.enabled = true"
        )]

    # ── 准入控制 + 统一 deadline（HDFS 默认 300s）──
    rc = state.runtime_controller
    if rc is not None:
        try:
            await rc.admission.acquire()
        except ServiceError as e:
            return [TextContent(type="text", text=str(e))]

        try:
            deadline = Deadline.after(rc.config.hdfs_deadline_seconds)
            result = await deadline.wait_or_timeout(
                _hdfs_upload_impl(query, session_id, hdfs_path, run_tag, deadline=deadline)
            )
            return result
        except DeadlineExceeded:
            rc.record_deadline_exceeded()
            return [TextContent(type="text", text=error_response(ErrorCode.DEADLINE_EXCEEDED))]
        except Exception as e:
            logger.error(f"HDFS 未预期异常: {e}", exc_info=True)
            return [TextContent(type="text", text=f"内部错误: {str(e)}")]
        finally:
            rc.admission.release()
    else:
        # 兼容路径：无 RuntimeController
        return await _hdfs_upload_impl(query, session_id, hdfs_path, run_tag)


async def _hdfs_upload_impl(query: str, session_id: str, hdfs_path: str, run_tag: Optional[str], deadline: Optional[Deadline] = None) -> list[TextContent]:
    """HDFS 上传内部实现（已包含准入控制）"""
    if state.is_shutting_down():
        return [TextContent(type="text", text="服务器正在关闭，暂时不接受新请求")]

    logger.info(f"HDFS Upload Query: {query}, hdfs_path: {hdfs_path}")

    try:
        # 获取数据库连接
        db_source = state.get_db_source()
    except Exception as e:
        logger.error(f"数据库连接失败: {e}")
        return [TextContent(type="text", text=f"数据库连接失败: {str(e)}")]

    # 如果没有显式提供 hdfs_path，尝试从自然语言查询中提取
    sql_query = query  # 默认用于 SQL 生成
    filtered_table_names = []
    retrieval_meta: Dict = {}
    sub_schema: Optional[str] = None

    retriever = None
    if schema_env.schema_filter_enabled:
        try:
            retriever = state.get_schema_retriever(db_source)
        except Exception as e:
            logger.warning(f"Schema 过滤失败: {e}")

    if not hdfs_path and schema_env.schema_filter_enabled and retriever is not None:
        # 路径提取与 Schema 检索互不依赖：并发执行（检索仍然使用原始 query）
        async def _retrieve_schema():
            try:
                return await retriever.retrieve_and_build(
                    query,
                    database=config.global_db_config.get("database"),
                    system_prefix=config.global_system_prefix,
                    deadline=deadline,
                )
            except DeadlineExceeded:
                raise
            except Exception as e:
                logger.warning(f"Schema 过滤失败: {e}")
                return None

        extracted_path, retrieval = await asyncio.gather(
            extract_hdfs_path_from_query(query, deadline=deadline),
            _retrieve_schema(),
        )
    else:
        # 其他组合（已给出 hdfs_path 或未启用 Schema 过滤）保持原有顺序
        extracted_path = (
            await extract_hdfs_path_from_query(query, deadline=deadline)
            if not hdfs_path else ""
        )
        retrieval = None
        if schema_env.schema_filter_enabled and retriever is not None:
            try:
                retrieval = await retriever.retrieve_and_build(
                    query,
                    database=config.global_db_config.get("database"),
                    system_prefix=config.global_system_prefix,
                    deadline=deadline,
                )
            except DeadlineExceeded:
                raise
            except Exception as e:
                logger.warning(f"Schema 过滤失败: {e}")

    if extracted_path:
        hdfs_path = extracted_path
        logger.info(f"从自然语言查询中提取到 HDFS 路径: {hdfs_path}")
        # 从 query 中剥离路径描述，避免干扰 SQL 生成
        sql_query = _strip_path_clauses(query)
        logger.info(f"剥离路径后的查询: {sql_query[:120]}")

    if retrieval is not None:
        table_names, sub_schema, retrieval_meta = retrieval
        filtered_table_names = table_names[:]
        logger.info(f"Schema 过滤：检索到 {len(table_names)} 个表: {table_names}")

    try:
        # 创建数据库环境
        if sub_schema is not None:
            # Schema 过滤成功：使用 Sub-Schema
            env = DataBaseEnv(db_source)
            env.mschema_str = sub_schema
        elif schema_env.schema_filter_enabled:
            # Schema 过滤启用但不可用：与 get_data 相同的退回策略
            env = schema_env.make_fallback_env(db_source, "Schema 过滤未产出 Sub-Schema")
        else:
            env = DataBaseEnv(db_source)
            if schema_env.FULL_TABLE_LIST:
                env.mschema_str = schema_env.build_table_only_mschema(schema_env.FULL_TABLE_LIST)

        # 执行 SQL 查询（使用剥离路径后的查询文本）
        res = await sql_pipeline.sql_gen_and_execute(env, sql_query, deadline=deadline)

        # --- 记录追踪数据 ---
        tracking = res.pop("_tracking", {})
        if tracking:
            try:
                retries_data = tracking.get("retries", [])
                if retries_data:
                    exec_success = retries_data[-1].get("success", False)
                else:
                    exec_success = tracking.get("exec_error") is None
                rows = res.get("truncated_results", [])
                result_rows = len(rows) if isinstance(rows, list) else 0
                full_schema = tracking.get("schema_used", "")
                tables_used = tracking.get("tables_used", [])
                
                # 使用 Async Tracker（如果可用）
                async_tracker = get_async_tracker()
                if async_tracker is not None:
                    async_tracker.record({
                        "timestamp": datetime.now().isoformat(),
                        "nl_query": query,
                        "tool": "query_and_upload_to_hdfs",
                        "database": config.global_db_config.get("database", ""),
                        "dialect": config.dialect,
                        "hdfs_path": hdfs_path,
                        "schema_filtered": schema_env.schema_filter_enabled,
                        "initial_sql": tracking.get("initial_sql", ""),
                        "exec_success": exec_success,
                        "exec_error": tracking.get("exec_error"),
                        "error_type": tracking.get("error_type"),
                        "result_rows": result_rows,
                        "retry_count": len(retries_data),
                        "retries": retries_data,
                        "total_latency_ms": tracking.get("total_latency_ms", 0),
                        "tables_used": tables_used,
                        "fields": res.get("fields", []),
                        "available_table_count": count_available_tables(full_schema),
                        "relevant_schema": extract_relevant_schema(full_schema, tables_used),
                        "filtered_table_names": filtered_table_names,
                        "stage2_enabled": retrieval_meta.get("stage2_enabled"),
                        "stage1_top_n": retrieval_meta.get("stage1_top_n"),
                        "stage2_top_m": retrieval_meta.get("stage2_top_m"),
                        "run_tag": run_tag,
                        "limit_injected": tracking.get("limit_injected"),
                    })
                else:
                    # 兼容路径：旧 Tracker
                    tracker = get_query_tracker()
                    tracker.record_query(
                        nl_query=query,
                        tool="query_and_upload_to_hdfs",
                        database=config.global_db_config.get("database", ""),
                        dialect=config.dialect,
                        hdfs_path=hdfs_path,
                        schema_filtered=schema_env.schema_filter_enabled,
                        initial_sql=tracking.get("initial_sql", ""),
                        exec_success=exec_success,
                        exec_error=tracking.get("exec_error"),
                        error_type=tracking.get("error_type"),
                        result_rows=result_rows,
                        result_preview=None,
                        retry_count=len(retries_data),
                        retries=retries_data,
                        total_latency_ms=tracking.get("total_latency_ms", 0),
                        tables_used=tables_used,
                        fields=res.get("fields", []),
                        available_table_count=count_available_tables(full_schema),
                        relevant_schema=extract_relevant_schema(full_schema, tables_used),
                        filtered_table_names=filtered_table_names,
                        stage2_enabled=retrieval_meta.get("stage2_enabled"),
                        stage1_top_n=retrieval_meta.get("stage1_top_n"),
                        stage2_top_m=retrieval_meta.get("stage2_top_m"),
                        stage1_tables=retrieval_meta.get("stage1_tables"),
                        stage2_tables=retrieval_meta.get("stage2_tables"),
                        stage2_model=retrieval_meta.get("stage2_model"),
                        run_tag=run_tag,
                        limit_injected=tracking.get("limit_injected"),
                    )
            except Exception as e:
                logger.error(f"追踪记录写入失败(hdfs): {e}", exc_info=True)

        # 检查是否为错误
        if "error" in res:
            logger.error(f"SQL 执行失败: {res['error']}")
            return [TextContent(type="text", text=f"SQL 执行失败: {res['error']}")]

        # 转换为 Parquet 并上传到 HDFS
        if state.async_hdfs_uploader is not None and deadline is not None:
            # 使用异步 HDFS 上传器
            hdfs_result_path = await state.async_hdfs_uploader.convert_and_upload_async(
                res,
                deadline=deadline,
                request_id=session_id or None,
                hdfs_path=hdfs_path or None,
            )
        else:
            # 兼容路径：旧同步上传器
            uploader = state.get_hdfs_uploader()
            hdfs_result_path = convert_to_parquet_and_upload(
                res,
                uploader,
                session_id=session_id if session_id else None,
                hdfs_path=hdfs_path if hdfs_path else None
            )

        logger.info(f"数据已上传到 HDFS: {hdfs_result_path}")

        return [TextContent(
            type="text",
            text=f"数据已成功上传到 HDFS: {hdfs_result_path}"
        )]

    except ValueError as e:
        logger.error(f"HDFS 路径验证失败: {e}")
        return [TextContent(type="text", text=f"HDFS 路径错误: {str(e)}")]
    except Exception as e:
        logger.error(f"HDFS 上传失败: {e}", exc_info=True)
        return [TextContent(type="text", text=f"HDFS 上传失败: {str(e)}")]


def _add_health_routes(mcp_app):
    """在 MCP app 上直接添加健康检查端点
    
    提供：
    - /health/live: 存活检查
    - /health/ready: 就绪检查（考虑初始化和 draining 状态）
    - /metrics: 运行时指标（JSON 格式）
    
    注意：不能用 Mount 包裹 MCP app，否则 MCP SDK 的 lifespan 不会被触发。
    """
    from starlette.routing import Route
    from starlette.responses import JSONResponse, PlainTextResponse
    
    async def health_live(request):
        return PlainTextResponse("ok")
    
    async def health_ready(request):
        rc = state.runtime_controller
        if _runtime_init_error is not None and not _lifespan_initialized:
            return PlainTextResponse("init failed", status_code=503)
        if rc is None:
            return PlainTextResponse("initializing", status_code=503)
        if rc.is_ready:
            return PlainTextResponse("ready")
        return PlainTextResponse("not ready", status_code=503)
    
    async def metrics_endpoint(request):
        rc = state.runtime_controller
        if rc is None:
            return JSONResponse({"error": "not initialized"}, status_code=503)
        return JSONResponse(rc.get_metrics_snapshot())
    
    # 直接在 MCP app 的 router 中插入健康检查路由（优先匹配）
    health_routes = [
        Route("/health/live", health_live),
        Route("/health/ready", health_ready),
        Route("/metrics", metrics_endpoint),
    ]
    # 插入到路由列表开头，确保优先匹配
    mcp_app.router.routes = health_routes + mcp_app.router.routes
    return mcp_app


def _get_allowed_hosts() -> list:
    """从环境变量或配置获取允许的 Host 列表
    
    环境变量 ALLOWED_HOSTS 用逗号分隔。
    默认允许所有 Host（向后兼容）。
    """
    env_hosts = os.getenv("ALLOWED_HOSTS", "")
    if env_hosts:
        return [h.strip() for h in env_hosts.split(",") if h.strip()]
    return ["*"]


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run MCP server.")
    parser.add_argument(
        "transport",
        nargs="?",
        default="stdio",
        choices=["stdio", "streamable-http", "sse"],
        help="Transport type (stdio, streamable-http or sse)",
    )
    parser.add_argument(
        "--host", default="localhost", help="host for the http transport"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="port for the http transport"
    )
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        # 禁用 MCP SDK 内置的 DNS rebinding protection
        mcp.settings.transport_security = None
        logger.info(f"MCP server running at {args.host}:{args.port}")

        # 获取原始 Starlette app
        app = mcp.streamable_http_app()

        # 添加健康检查路由（直接插入 router，不影响 SDK lifespan）
        _add_health_routes(app)

        # 服务启动时即初始化运行时组件（不等第一个 MCP 会话）
        _wrap_app_with_runtime_init(app)

        # 添加 TrustedHostMiddleware（Host 白名单）
        allowed_hosts = _get_allowed_hosts()
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
        logger.info(f"Host 白名单: {allowed_hosts}")

        # 使用 SDK 官方启动方式（anyio.run + await server.serve）
        import anyio

        async def _serve():
            config = uvicorn.Config(
                app,
                host=args.host,
                port=args.port,
                log_level="info",
                timeout_graceful_shutdown=40,
            )
            server = uvicorn.Server(config)
            await server.serve()

        anyio.run(_serve)

    elif args.transport == "sse":
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        logger.info(f"MCP server running at {args.host}:{args.port}")
        # SSE 使用 mcp.run() 的内置支持
        mcp.run(transport="sse")
    else:
        mcp.run(transport=args.transport)


logger.info("Server 模块加载完成")

if __name__ == "__main__":
    main()
