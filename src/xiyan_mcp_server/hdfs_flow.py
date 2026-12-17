"""query_and_upload_to_hdfs 工具的实现：自然语言查询 → SQL 生成与执行 → Parquet 上传到 HDFS"""

import asyncio
import logging
from typing import Dict, Optional

from mcp.types import TextContent

from . import config, schema_env, sql_pipeline, state
from . import tracking as tracking_mod
from .database_env import DataBaseEnv
from .runtime import Deadline, DeadlineExceeded, ErrorCode, ServiceError, error_response
from .utils.hdfs_util import HDFSUploader, convert_to_parquet_and_upload
from .utils.llm_gateway import get_llm_gateway
from .utils.llm_util import call_openai_sdk_async
from .utils.query_tracker import count_available_tables, extract_relevant_schema, get_query_tracker
from .utils.tracker_async import get_async_tracker

logger = logging.getLogger("xiyan_mcp_server")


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


async def run_hdfs_upload(query: str, session_id: str = "", hdfs_path: str = "", run_tag: Optional[str] = None) -> list[TextContent]:
    """query_and_upload_to_hdfs 工具的实现：HDFS 开关检查 + 准入控制 + 统一 deadline，再调用 _hdfs_upload_impl"""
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
                    async_tracker.record(tracking_mod.build_query_record(
                        tool="query_and_upload_to_hdfs",
                        query=query,
                        tracking=tracking,
                        res=res,
                        filtered_table_names=filtered_table_names,
                        retrieval_meta=retrieval_meta,
                        run_tag=run_tag,
                        hdfs_path=hdfs_path,
                    ))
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
