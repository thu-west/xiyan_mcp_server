"""get_data 工具的实现：自然语言查询 → SQL 生成与执行 → 格式化结果"""

import logging
from typing import Dict, Optional

from mcp.types import TextContent

from . import config, schema_env, sql_pipeline, state
from . import tracking as tracking_mod
from .database_env import DataBaseEnv
from .runtime import Deadline, DeadlineExceeded, ErrorCode, ServiceError, error_response
from .utils.query_tracker import count_available_tables, extract_relevant_schema, get_query_tracker
from .utils.tracker_async import get_async_tracker

logger = logging.getLogger("xiyan_mcp_server")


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
                async_tracker.record(tracking_mod.build_query_record(
                    tool="get_data",
                    query=query,
                    tracking=tracking,
                    res=res,
                    filtered_table_names=filtered_tables,
                    retrieval_meta=retrieval_meta,
                    run_tag=run_tag,
                    format_type=format_type,
                    include_result_preview=True,
                    include_stage2_details=True,
                ))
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


async def run_get_data(
    query: str,
    format: str = "markdown",
    stage2_enabled: Optional[bool] = None,
    stage1_n: Optional[int] = None,
    stage2_m: Optional[int] = None,
    run_tag: Optional[str] = None,
) -> list[TextContent]:
    """get_data 工具的实现：准入控制 + 统一 deadline，再调用 call_xiyan"""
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
