"""SQL 生成流水线：生成、执行、按错误类型修复与重试、结果格式化"""

import asyncio
import difflib
import logging
import re
import time
from datetime import datetime
from typing import Optional

from . import config, schema_env, state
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
    time_rules = f"""4、当前实际时间是 {now_str}。当用户问题包含相对时间表达（如"最近X小时/天/周"、"今天"、"昨天"、"今天和昨天"等）时，**必须**使用动态时间函数，**禁止**硬编码具体日期：
   4.1) "最近N小时" → greptime_timestamp >= NOW() - INTERVAL 'N hours'
   4.2) "最近N天" → greptime_timestamp >= NOW() - INTERVAL 'N days'
   4.3) "今天" → greptime_timestamp >= CURRENT_DATE AND greptime_timestamp < CURRENT_DATE + INTERVAL '1 day'
   4.4) "昨天" → greptime_timestamp >= CURRENT_DATE - INTERVAL '1 day' AND greptime_timestamp < CURRENT_DATE
   4.5) "今天和昨天"对比 → **禁止使用 UNION / UNION ALL / 多个 SELECT 用分号分隔**（GreptimeDB 不支持）。改写为：在同一条 SELECT 里用 SUM(CASE WHEN ...) 并行计算两列，例如 SUM(CASE WHEN greptime_timestamp >= CURRENT_DATE THEN greptime_value END) AS today_count, SUM(CASE WHEN greptime_timestamp >= CURRENT_DATE - INTERVAL '1 day' AND greptime_timestamp < CURRENT_DATE THEN greptime_value END) AS yesterday_count；从全部结果用一条 SELECT 输出
   4.6) 只有用户明确指定了绝对日期（如"2026-06-01到2026-06-02"）时，才使用硬编码日期字符串

"""

    # GreptimeDB/DataFusion 方言限制规则，告知 XiYan 避开不兼容的 PostgreSQL 语法
    dialect_rules = ""
    if "greptimedb" in db_env.dialect.lower():
        dialect_rules = """5、GreptimeDB 底层使用 DataFusion 查询引擎，以下 PostgreSQL 语法不兼容，必须避免：
   5.1) 没有 DATE() 函数，日期过滤用字符串比较或 NOW()/CURRENT_DATE 函数：greptime_timestamp >= '2026-06-01 00:00:00' 或 greptime_timestamp >= NOW() - INTERVAL '7 days'；需要按天聚合时用 date_trunc('day', 列) 替代 DATE(列)
   5.2) SELECT DISTINCT 时，ORDER BY 的所有列必须出现在 SELECT 列表中，否则 DataFusion 拒绝规划；常见错误示例：SELECT DISTINCT a.node_id FROM t1 a JOIN t2 b ... ORDER BY a.greptime_value DESC, b.greptime_value DESC → 报错 "must appear in select list"。修正方法：要么把 ORDER BY 的列加进 SELECT，要么把 ORDER BY 改为底层聚合（GROUP BY + ORDER BY SUM(...) / MAX(...)）而非 DISTINCT 后排序
   5.3) 时间戳之间不能做乘除运算（timestamp/timestamp 或 timestamp*n 等不支持）
   5.4) 多表 JOIN 或子查询中，列引用务必带表别名（如 t.node_id），避免仅写 node_id
   5.5) 时间戳值写成完整的 ISO 字符串 '2026-06-01 00:00:00'，不要简写为 '2026-06-01'
   5.6) 子查询中避免 SELECT *（DataFusion 可能无法正确展开），尽量显式列出所需列名
   5.7) date_part 等函数只能用于真正的时间戳列，不能对聚合后的数值列调用
   5.8) 部分聚合函数不支持下列 PostgreSQL 写法，必须使用对应的 DataFusion 版本：
      - 不支持 approx_percentile() → 用 approx_percentile_cont(分位数) WITHIN GROUP (ORDER BY 列)，格式为 approx_percentile_cont(0.95) WITHIN GROUP (ORDER BY greptime_value)，每个分位数单独计算一列；也支持 median(列) 作为 P50 简写
      - 不支持 variance() → 用 var_samp() 或 var_pop()
      - 不支持 percentile_disc() → 用 approx_percentile_cont() 近似替代
   5.9) 不支持 MERGE / UPDATE / DELETE 等 DML 语句，只允许 SELECT 查询
   5.10) 禁止使用 UNION / UNION ALL / INTERSECT / EXCEPT，也禁止用分号分隔多个 SELECT 语句（GreptimeDB 不支持），多时段对比改写为 SUM(CASE WHEN 条件 THEN 值 END) 同一查询内并列两列，INTERSECT/EXCEPT 改用 JOIN 或 CASE WHEN 改写
   5.11) 增量/趋势/变化类问题：优先使用自连接差分计算变化量（DataFusion 可能不支持 LAG() 窗口函数）。典型写法：SELECT a.greptime_value - b.greptime_value AS delta FROM t a JOIN t b ON a.node_id=b.node_id AND a.greptime_timestamp = b.greptime_timestamp - INTERVAL '1 hour'；如使用 LAG(GREPTIME_VALUE) OVER (PARTITION BY 维度列 ORDER BY greptime_timestamp) 报错，改用上述自连接方式；变化率：(a.greptime_value - b.greptime_value) / NULLIF(b.greptime_value, 0)。累计值指标（表名含 _total/_count_total）需特别警惕：直接 SUM/AVG 是常见错误
   5.12) 时间粒度聚合：当用户问题包含"每小时"、"每分钟"、"按小时汇总"、"按天汇总"等时间粒度词时，SQL **必须**使用 DATE_TRUNC 显式指定时间桶："每小时" → date_trunc('hour', greptime_timestamp)；"每分钟" → date_trunc('minute', greptime_timestamp)；"按天" → date_trunc('day', greptime_timestamp)。GreptimeDB 不支持 DATE()，DATE_TRUNC 是唯一合法的时间聚合方式
   5.13) 多指标联合查询：当用户问题包含"结合"、"对比"、"同时满足"、"比值"、"两边都"等词时，SQL **必须**从多个相关表 JOIN 查询，禁止只查一张表就声称"结合了两个指标"。Cockroach 监控表常成对出现：xxx_count（采样次数）+ xxx_sum（采样总和），"平均耗时/平均延迟"必须 SUM(_sum) / SUM(_count) JOIN 两张表，仅 AVG(_count) 是常见错误
   5.14) 分组聚合：当用户问题包含"每个X"、"按X分组"、"各类别"、"各节点"、"每个实例"等词时，SQL **必须**使用 GROUP BY 维度列。仅有 SUM/AVG/MAX 而无 GROUP BY 是常见错误，会导致返回单一聚合值而非按维度拆分的多行结果

"""

    prompt = f"""你现在是一名{db_env.dialect}数据分析专家，你的任务是根据参考的数据库schema和用户的问题，编写正确的SQL来回答用户的问题，生成的SQL用```sql 和```包围起来。
注意：
1、表名已经包含了完整的 schema 前缀（如 sundb_metrics.table_name），请直接引用这些表名，**禁止**添加 'public.' 或其他任何额外的库名/Schema 前缀。表名区分大小写，必须与 schema 中显示的完全一致（如 schedules_backup 而非 schedules_BACKUP）。
2、只生成一个 SQL 语句。
3、对于查询明细数据（不含 COUNT/SUM/AVG/GROUP BY 等聚合），请在 SQL 末尾加 LIMIT 500 限制返回行数。
{time_rules}{dialect_rules}【数据库schema】
{db_env.mschema_str}
"""
    logger.debug(f"SQL generation prompt: {prompt}")

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"用户的问题是: {query}"},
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
    #    prompt 里写 {dialect} 和 {schema} 两个占位符，format 后拼上完整 schema
    PROMPT_VARIANTS = {
        "syntax_error": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时出现了**语法错误**。"
            "请修复SQL中的语法问题。\n"
            "注意：\n"
            "1. 仅修复语法错误，不允许改变SQL的逻辑。\n"
            "2. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "column_not_found": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时报告**列不存在**。"
            "请仔细检查数据库schema，尝试替换为schema中实际存在的列名。\n"
            "注意：\n"
            "1. 只修改列名，不改变SQL的查询逻辑。\n"
            "2. 如果原列名在schema中找不到，尝试语义最接近的列名。\n"
            "3. 如果确实没有匹配的列，可以适当简化查询（如用 SELECT * 替代）。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "table_not_found": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时报告**表不存在**。"
            "请仔细检查数据库schema，尝试替换为schema中实际存在的表名。\n"
            "注意：\n"
            "1. 只修改表名，不改变SQL的查询逻辑。\n"
            "2. 在schema中查找语义最接近的表名。\n"
            "3. 如果确实没有匹配的表，请在输出中说明。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "function_not_found": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时报告**函数不存在**。"
            "请尝试用数据库实际支持的函数替换。\n"
            "GreptimeDB/DataFusion 支持的聚合函数：COUNT, SUM, AVG, MIN, MAX, STDDEV, var_samp, "
            "var_pop, approx_percentile_cont(分位数) WITHIN GROUP (ORDER BY 列), percentile_cont(分位数) WITHIN GROUP (ORDER BY 列)。\n"
            "注意：\n"
            "1. approx_percentile → 必须写成 approx_percentile_cont(0.95) WITHIN GROUP (ORDER BY col)，不是 approx_percentile(col, 0.95)\n"
            "2. variance → 用 var_samp 或 var_pop 替代\n"
            "3. 如果无法找到等价函数，可以简化查询逻辑（如用 ORDER BY + LIMIT 近似分位数）\n"
            "4. LAG()/LEAD() 等窗口函数可能不被 DataFusion 支持，改用自连接差分计算。\n"
            "5. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "type_error": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时出现了**类型/强制转换错误**。"
            "请添加或修正CAST类型转换。\n"
            "注意：\n"
            "1. 添加适当的 CAST(expr AS type) 转换不兼容的类型。\n"
            "2. 对于比较操作，确保两边类型一致。\n"
            "3. 对于聚合函数参数，确保类型正确。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "join_error": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时出现了**JOIN/歧义引用错误**。"
            "请给所有有歧义的列引用加上表名前缀。\n"
            "注意：\n"
            "1. 列名需要加上完整的表名前缀（如 table.column）。\n"
            "2. 如果使用了别名，请使用别名前缀。\n"
            "3. 如果使用了 SELECT DISTINCT + ORDER BY，确保 ORDER BY 的列都在 SELECT 列表中，或改用 GROUP BY + 聚合函数替代 DISTINCT。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "unsupported_statement": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时报告**语句不被支持**。"
            "请检查SQL开头是否有多余的关键词（如 'sql' 前缀），并清理SQL。\n"
            "注意：\n"
            "1. 确保SQL以 SELECT 开头，没有多余的前缀词。\n"
            "2. 确保只有一条SQL语句。\n"
            "3. 移除任何非标准的语法结构。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "planner_error": (
            "现在你是一个{dialect}数据分析专家。下面的SQL执行时数据库规划器返回了错误。"
            "请尝试简化SQL，可能涉及子查询重写、使用更简单的表达式。\n"
            "注意：\n"
            "1. 可以拆分子查询为更简单的形式。\n"
            "2. 简化 WHERE 子句中的复杂表达式。\n"
            "3. 如果使用了窗口函数或CTE，尝试重写为简单查询。\n"
            "4. 生成的SQL用```sql 和```包围起来。\n"
        ),
        "distinct_orderby_error": (
            "现在你是一个{dialect}数据分析专家。下面的SQL因 SELECT DISTINCT + ORDER BY 列不在 SELECT 列表中被拒绝。\n"
            "修复方法（优先用方法1）：\n"
            "1. 改用 GROUP BY + 聚合函数（MAX/SUM）替代 DISTINCT 后排序，如：\n"
            "   SELECT node_id, MAX(greptime_value) AS max_val FROM t GROUP BY node_id ORDER BY max_val DESC\n"
            "2. 或将 ORDER BY 的列加入 SELECT 列表。\n"
            "注意：\n"
            "1. 生成的SQL用```sql 和```包围起来。\n"
        ),
    }

    # 通用 prompt（other / object_not_found / unknown 等）
    DEFAULT_PROMPT = (
        "现在你是一个{dialect}数据分析专家。下面的SQL执行时数据库返回了错误。"
        "请根据错误信息修复SQL。\n"
        "注意：\n"
        "1. 只修改必要的部分，尽量保持原SQL的逻辑不变。\n"
        "2. 如果错误无法修复，可以尝试生成等价但语法不同的SQL。\n"
        "3. 生成的SQL用```sql 和```包围起来。\n"
    )

    prompt_template = PROMPT_VARIANTS.get(error_type, DEFAULT_PROMPT)
    system_prompt = prompt_template.format(dialect=dialect)
    if dialect_rules:
        system_prompt += f"\n{dialect_rules}"
    if time_rules:
        system_prompt += f"\n{time_rules}"
    system_prompt += f"\n【数据库schema】\n{mschema}"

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
            system_prompt += "\n【schema 中实际存在的相似表名（请从中选择）】\n"
            system_prompt += "\n".join(f"  - {c}" for c in candidates[:10])

    # column_not_found: 注入 DataFusion 返回的 valid fields 列表
    if error_type == "column_not_found":
        valid_match = re.search(r'[Vv]alid fields are (.+?)(?:\.|\[SQL)', error_info)
        if valid_match:
            system_prompt += f"\n【该表实际存在的字段】\n{valid_match.group(1)}\n"
            system_prompt += "请只使用上述字段。\n"

    user_prompt = (
        "【问题】\n"
        "{question}\n\n"
        "【待检查SQL】\n"
        "{sql}\n\n"
        "【错误信息】\n"
        "{sql_res}"
    ).format(question=query, sql=sql_query, sql_res=error_info)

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
