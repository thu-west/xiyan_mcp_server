"""SQL 生成流水线：生成、执行、按错误类型修复与重试、结果格式化"""

import asyncio
import difflib
import logging
import re
import time
from datetime import datetime
from typing import Optional

from . import config, prompts, schema_env, state
from .database_env import DataBaseEnv
from .runtime import Deadline
from .utils.file_util import extract_sql_from_qwen
from .utils.llm_gateway import get_llm_gateway
from .utils.llm_util import call_openai_sdk_async
from .utils.query_tracker import classify_error, extract_tables_from_sql

logger = logging.getLogger("xiyan_mcp_server")


# ── 按错误类型的 retry 策略 ──
# 目标：不是减少 token 开销，而是让每次 retry 有真实的修复成功率。
# base_sql="initial"  → 每次 retry 以原始 SQL 为基线（避免链式歪传播）
# base_sql="prev"    → 增量修复，每次基于上一次产物（仅 syntax_error）
RETRY_STRATEGY = {
    "syntax_error":         {"max_retries": 3, "base_sql": "prev"},
    "type_error":           {"max_retries": 3, "base_sql": "initial"},
    "column_not_found":     {"max_retries": 2, "base_sql": "initial"},
    "table_not_found":      {"max_retries": 2, "base_sql": "initial"},
    "function_not_found":   {"max_retries": 2, "base_sql": "initial"},
    "join_error":           {"max_retries": 2, "base_sql": "initial"},
    "distinct_orderby_error":{"max_retries": 2, "base_sql": "initial"},
    "object_not_found":     {"max_retries": 2, "base_sql": "initial"},
    "planner_error":        {"max_retries": 2, "base_sql": "initial"},
    "unsupported_statement":{"max_retries": 1, "base_sql": "initial"},
    "other":                {"max_retries": 1, "base_sql": "initial"},
    # 基础设施错误：prompt 无法修复，直接跳过
    "timeout":              {"max_retries": 0, "base_sql": None},
    "permission_denied":    {"max_retries": 0, "base_sql": None},
    "connection_error":     {"max_retries": 0, "base_sql": None},
}
DEFAULT_RETRY = {"max_retries": 1, "base_sql": "initial"}


def _get_retry_strategy(error_type: str) -> dict:
    return RETRY_STRATEGY.get(error_type, DEFAULT_RETRY)


def _inject_limit(sql: str) -> tuple:
    """
    如果 SQL 最外层没有 LIMIT，自动注入一个。

    返回 (可能修改后的 SQL, 是否注入了 LIMIT)。

    - 已有外层 LIMIT → 不改
    - 含聚合函数 (COUNT/SUM/AVG/GROUP BY/stddev/var_/approx_percentile) → LIMIT 1000
    - 其它 → LIMIT 500
    """
    import re

    if not sql or not sql.strip():
        return sql, False

    # 检查最外层是否有 LIMIT（去掉括号内容后检查，避免子查询/CTE 内的 LIMIT 干扰）
    stripped = re.sub(r'\([^()]*\)', '', sql, flags=re.IGNORECASE)
    if re.search(r'\bLIMIT\s+\d+', stripped, re.IGNORECASE):
        return sql, False

    # 检测聚合函数
    has_agg = bool(re.search(
        r'\b(COUNT|SUM|AVG|MAX|MIN|GROUP\s+BY|stddev|var_|approx_percentile|WITHIN\s+GROUP)\b',
        sql, re.IGNORECASE,
    ))
    limit_val = 1000 if has_agg else 500

    # 去掉末尾分号，追加 LIMIT
    sql_stripped = sql.rstrip().rstrip(';').rstrip()
    return f"{sql_stripped} LIMIT {limit_val}", True


async def sql_gen_and_execute(db_env: DataBaseEnv, query: str, deadline: Optional[Deadline] = None) -> dict:
    """
    Transfers the input natural language question to sql query (known as Text-to-sql) and executes it on the database.

    Args:
        db_env: Database environment
        query: natural language to query the database. e.g. 查询在2024年每个月，卡宴的各经销商销量分别是多少

    Returns:
        dict: 包含以下键之一：
            - 成功时: {"truncated_results": [...], "fields": [...]}
            - 失败时: {"error": "错误消息", "error_type": "异常类型名"}
    """

    # db_env = context_variables.get('db_env', None)
    t_start = time.time()

    # 注入当前时间，避免模型使用训练数据中的过期日期
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    time_rules = prompts.build_time_rules(now_str)

    # GreptimeDB/DataFusion 方言限制规则，告知 XiYan 避开不兼容的 PostgreSQL 语法
    dialect_rules = ""
    if "greptimedb" in db_env.dialect.lower():
        dialect_rules = prompts.GREPTIMEDB_DIALECT_RULES

    prompt = prompts.build_sql_gen_prompt(
        db_env.dialect, time_rules, dialect_rules, db_env.mschema_str
    )
    logger.debug(f"SQL generation prompt: {prompt}")

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": prompts.build_sql_gen_user_prompt(query)},
    ]
    param = {
        "model": config.model_config["name"],
        "messages": messages,
        "key": config.model_config["key"],
        "url": config.model_config["url"],
        "api_version": config.model_config.get("api_version"),
    }

    # --- 追踪数据 ---
    tracking = {
        "initial_sql": "",
        "schema_used": db_env.mschema_str,
        "exec_error": None,
        "error_type": None,
        "retries": [],
        "tables_used": [],
    }

    async def _fetch_sql(sql: str):
        """执行 SQL：有 deadline 走异步管理器，否则放线程池避免阻塞事件循环"""
        try:
            if deadline is not None:
                return await db_env.database.fetch_async(
                    sql, deadline=deadline, max_rows=config.MAX_RESULT_ROWS
                )
            return await asyncio.to_thread(
                db_env.database.fetch, sql, max_rows=config.MAX_RESULT_ROWS
            )
        except ValueError as e:
            return False, str(e)

    try:
        t_llm_queue = time.time()
        # 使用 LLM Gateway（支持分组限流 + deadline）
        gateway = get_llm_gateway()
        if gateway is not None and deadline is not None:
            t_llm_start = time.time()
            response = await gateway.chat_completion(
                base_url=config.model_config["url"],
                api_key=config.model_config["key"],
                model=config.model_config["name"],
                messages=messages,
                deadline=deadline,
                api_version=config.model_config.get("api_version"),
            )
        else:
            # 兼容路径：无 Gateway 时保留旧逻辑
            async with state.llm_semaphore:
                t_llm_start = time.time()
                response = await call_openai_sdk_async(**param)
        llm_latency_ms = (time.time() - t_llm_start) * 1000
        llm_queue_ms = (t_llm_start - t_llm_queue) * 1000
        content = response.choices[0].message.content
        logger.debug(f"LLM Raw Response: {content}")
        sql_query = extract_sql_from_qwen(content)
        logger.info(f"Extracted SQL: {sql_query}")

        # LLM 返回空 SQL（无有效代码块）时直接返回错误，不进入数据库执行
        if not sql_query or not sql_query.strip():
            logger.warning(f"LLM 生成空 SQL，跳过执行: {content[:200]}")
            raise ValueError("LLM 生成的 SQL 为空，需重新生成")

        # ── 自动注入 LIMIT（若 SQL 最外层无 LIMIT）──
        sql_query, limit_injected = _inject_limit(sql_query)
        if limit_injected:
            logger.info(f"自动注入 LIMIT → 新 SQL: {sql_query}")
        tracking["limit_injected"] = limit_injected

        tracking["initial_sql"] = sql_query or ""
        tracking["llm_latency_ms"] = round(llm_latency_ms, 2)
        tracking["llm_queue_ms"] = round(llm_queue_ms, 2)

        _data: list = []
        _columns: list = []
        fetch_result = await _fetch_sql(sql_query)
        status = fetch_result[0]
        if status:
            _data, _columns = fetch_result[1]
        else:
            res = fetch_result[1]
        if not status:
            logger.warning(f"Initial SQL execution failed: {res}. Starting fix loop...")
            tracking["exec_error"] = str(res) if res else "unknown"
            error_type = classify_error(str(res))
            tracking["error_type"] = error_type

            strategy = _get_retry_strategy(error_type)
            max_retries = strategy["max_retries"]
            base_sql = strategy["base_sql"]

            if max_retries == 0:
                logger.info(
                    f"错误类型 '{error_type}' 为基础设施错误，跳过修复循环"
                )
            else:
                prev_sql = sql_query
                initial_sql = sql_query  # 保留原始 SQL，大部分错误类型以此为基线
                for idx in range(max_retries):
                    if deadline is not None and deadline.expired():
                        logger.warning("deadline 已过期，停止 SQL 修复")
                        break
                    # 选基线：syntax_error 用上次产物增量修，其余类型从原始 SQL 出发
                    fix_base_sql = (
                        prev_sql if base_sql == "prev" else initial_sql
                    )

                    repaired_sql = await sql_fix(
                        db_env.dialect, db_env.mschema_str, query,
                        fix_base_sql, res, error_type=error_type,
                        dialect_rules=dialect_rules, time_rules=time_rules,
                        deadline=deadline,
                    )
                    repaired_sql, _ = _inject_limit(repaired_sql)
                    logger.info(
                        f"Fixed SQL (Attempt {idx+1}/{max_retries}, "
                        f"type={error_type}): {repaired_sql}"
                    )
                    fetch_result = await _fetch_sql(repaired_sql)
                    status = fetch_result[0]
                    if status:
                        _data, _columns = fetch_result[1]
                    else:
                        res = fetch_result[1]

                    retry_record = {
                        "attempt": idx + 1,
                        "error_type": error_type,
                        "failed_sql": fix_base_sql,
                        "error_msg": str(res) if not status and res else "",
                        "repaired_sql": repaired_sql,
                        "success": status,
                    }
                    tracking["retries"].append(retry_record)

                    if status:
                        logger.info("SQL fix successful.")
                        sql_query = repaired_sql
                        break
                    prev_sql = repaired_sql

                if not status:
                    logger.error(
                        f"SQL fix failed after {max_retries} attempts. "
                        f"Error type: {error_type}. Last error: {res}"
                    )
                    tracking["exec_error"] = str(res) if res else tracking["exec_error"]

        if status:
            # 内存截断代替 fetch_truncated 二次 SQL 执行
            truncated = []
            for row in _data[:config.MAX_RESULT_ROWS]:
                truncated.append(tuple(
                    str(v)[:30] if v is not None else "" for v in row
                ))
            sql_res = {"truncated_results": truncated, "fields": _columns}
            logger.info(f"SQL result count: {len(truncated)}")
        else:
            sql_res = {"truncated_results": str(res), "fields": [], "error": str(res)}
            logger.warning(f"SQL 执行失败: {error_type}")

        # 提取表名
        tracking["tables_used"] = extract_tables_from_sql(sql_query)
        tracking["total_latency_ms"] = round((time.time() - t_start) * 1000, 2)

        # 返回原始字典，让调用方根据 format 参数格式化
        sql_res["_tracking"] = tracking
        return sql_res

    except ValueError as e:
        err_msg = str(e)
        logger.warning(f"SQL validation failed: {err_msg}")
        tracking["exec_error"] = err_msg
        tracking["error_type"] = classify_error(err_msg)
        tracking["total_latency_ms"] = round((time.time() - t_start) * 1000, 2)
        return {
            "error": err_msg,
            "error_type": tracking["error_type"],
            "_tracking": tracking,
        }
    except Exception as e:
        logger.error(f"SQL generation or execution failed: {e}", exc_info=True)
        tracking["exec_error"] = str(e)
        tracking["error_type"] = type(e).__name__
        tracking["total_latency_ms"] = round((time.time() - t_start) * 1000, 2)
        return {
            "error": str(e),
            "error_type": type(e).__name__,
            "_tracking": tracking,
        }


async def sql_fix(
    dialect: str, mschema: str, query: str, sql_query: str, error_info: str,
    error_type: str = "other",
    dialect_rules: str = "", time_rules: str = "",
    deadline: Optional[Deadline] = None,
):
    """根据错误类型选择不同的修复 prompt，使每次 retry 都有真实修复概率"""

    # ── 按错误类型定制 system prompt ──
    system_prompt = prompts.build_sql_fix_system_prompt(
        error_type, dialect, mschema,
        dialect_rules=dialect_rules, time_rules=time_rules,
    )

    # ── 按错误类型注入额外上下文，提高修复成功率 ──

    # table_not_found: 注入候选表名列表（模糊匹配，带 schema 前缀）
    if error_type == "table_not_found" and schema_env.FULL_TABLE_LIST:
        wrong_tables = re.findall(r'table "([^"]+)"', error_info)
        if not wrong_tables:
            wrong_tables = extract_tables_from_sql(sql_query)
        table_map = {t.lower(): t for t in schema_env.FULL_TABLE_LIST}
        candidates = []
        for wt in wrong_tables:
            short = wt.split('.')[-1] if '.' in wt else wt
            matches = difflib.get_close_matches(
                short.lower(),
                list(table_map.keys()),
                n=5, cutoff=0.3,
            )
            for m in matches:
                candidates.append(schema_env.qualify_table_name(table_map[m]))
        if candidates:
            # 去重（保持顺序）
            candidates = list(dict.fromkeys(candidates))
            system_prompt += prompts.build_table_candidates_hint(candidates[:10])

    # column_not_found: 注入 DataFusion 返回的 valid fields 列表
    if error_type == "column_not_found":
        valid_match = re.search(r'[Vv]alid fields are (.+?)(?:\.|\[SQL)', error_info)
        if valid_match:
            system_prompt += prompts.build_valid_fields_hint(valid_match.group(1))

    user_prompt = prompts.build_sql_fix_user_prompt(query, sql_query, error_info)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    param = {
        "model": config.model_config["name"],
        "messages": messages,
        "key": config.model_config["key"],
        "url": config.model_config["url"],
        "api_version": config.model_config.get("api_version"),
    }

    # 使用 LLM Gateway（支持分组限流 + deadline）
    gateway = get_llm_gateway()
    if gateway is not None and deadline is not None:
        response = await gateway.chat_completion(
            base_url=config.model_config["url"],
            api_key=config.model_config["key"],
            model=config.model_config["name"],
            messages=messages,
            deadline=deadline,
            api_version=config.model_config.get("api_version"),
        )
    else:
        # 兼容路径
        async with state.llm_semaphore:
            response = await call_openai_sdk_async(**param)
    content = response.choices[0].message.content
    sql_query = extract_sql_from_qwen(content)

    return sql_query


def format_result(result: dict, format_type: str = "markdown") -> str:
    """将查询结果格式化为指定格式

    Args:
        result: 包含 truncated_results 和 fields 的字典
        format_type: 格式类型 (markdown, json, csv)
    """
    import json as json_module

    # result 应该始终是 dict 类型
    if not isinstance(result, dict):
        logger.error(f"Unexpected result type: {type(result)}, value: {result}")
        return f"Error: Unexpected result type {type(result).__name__}"

    fields = result.get("fields", [])
    rows = result.get("truncated_results", [])

    # 检查是否为错误结果（truncated_results 是字符串而非列表）
    if isinstance(rows, str):
        # 这是一个错误消息，直接返回
        return f"Error: {rows}"

    # 确保 rows 是列表格式
    if not isinstance(rows, list):
        return f"Unexpected result format: {str(result)}"

    if format_type == "json":
        # JSON 格式
        data = []
        for row in rows:
            row_dict = {}
            for i, field in enumerate(fields):
                row_dict[field] = row[i] if i < len(row) else None
            data.append(row_dict)
        return json_module.dumps({"data": data, "fields": fields}, ensure_ascii=False, indent=2)

    elif format_type == "csv":
        # CSV 格式
        if not fields:
            return "No data available"
        lines = [",".join(fields)]
        for row in rows:
            lines.append(",".join(str(v) for v in row))
        return "\n".join(lines)

    else:
        # 默认 Markdown 格式
        if not fields:
            return str(result)
        header = "| " + " | ".join(fields) + " |"
        separator = "| " + " | ".join(["---"] * len(fields)) + " |"
        data_rows = []
        for row in rows:
            data_rows.append("| " + " | ".join(str(v) for v in row) + " |")
        return "\n".join([header, separator] + data_rows)
