"""SQL 生成与修复提示词的渲染结果锁定测试

在固定输入下（固定当前时间、桩 db_env、截获传给 LLM 网关的 messages），
逐字断言 ``sql_gen_and_execute`` 首次生成调用与 ``sql_fix`` 各错误类型分支
实际发给 LLM 的 messages，保证提示词文本搬移或重构时渲染结果一字不变。

期望值全部是字面量，不从被测代码导入任何提示词常量。
"""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xiyan_mcp_server import schema_env, sql_pipeline
from xiyan_mcp_server.runtime import Deadline


FIXED_NOW = datetime(2026, 6, 1, 12, 34, 56)
MSCHEMA = "【DB_ID】 greptime\n# Table: cpu_usage\n[(host:String), (greptime_value:Float64)]"
QUERY = "最近1小时 CPU 使用率最高的 5 个节点"
INITIAL_SQL = "SELECT host FROM cpu_usge LIMIT 10"
REPAIRED_SQL = "SELECT host FROM cpu_usage LIMIT 10"
TABLE_LIST = ["cpu_usage", "cpu_user", "mem_usage"]


# ── 期望的提示词片段（字面量）────────────────────────────────────────

EXPECTED_GEN_HEAD_GREPTIMEDB = (
    "你现在是一名GreptimeDB数据分析专家，你的任务是根据参考的数据库schema和用户的问题，编写正确的SQL来回答用户的问题，生成的SQL用```sql 和```包围起来。\n"
    "注意：\n"
    "1、表名已经包含了完整的 schema 前缀（如 sundb_metrics.table_name），请直接引用这些表名，**禁止**添加 'public.' 或其他任何额外的库名/Schema 前缀。表名区分大小写，必须与 schema 中显示的完全一致（如 schedules_backup 而非 schedules_BACKUP）。\n"
    "2、只生成一个 SQL 语句。\n"
    "3、对于查询明细数据（不含 COUNT/SUM/AVG/GROUP BY 等聚合），请在 SQL 末尾加 LIMIT 500 限制返回行数。\n"
)

EXPECTED_TIME_RULES = (
    "4、当前实际时间是 2026-06-01 12:34:56。当用户问题包含相对时间表达（如\"最近X小时/天/周\"、\"今天\"、\"昨天\"、\"今天和昨天\"等）时，**必须**使用动态时间函数，**禁止**硬编码具体日期：\n"
    "   4.1) \"最近N小时\" → greptime_timestamp >= NOW() - INTERVAL 'N hours'\n"
    "   4.2) \"最近N天\" → greptime_timestamp >= NOW() - INTERVAL 'N days'\n"
    "   4.3) \"今天\" → greptime_timestamp >= CURRENT_DATE AND greptime_timestamp < CURRENT_DATE + INTERVAL '1 day'\n"
    "   4.4) \"昨天\" → greptime_timestamp >= CURRENT_DATE - INTERVAL '1 day' AND greptime_timestamp < CURRENT_DATE\n"
    "   4.5) \"今天和昨天\"对比 → **禁止使用 UNION / UNION ALL / 多个 SELECT 用分号分隔**（GreptimeDB 不支持）。改写为：在同一条 SELECT 里用 SUM(CASE WHEN ...) 并行计算两列，例如 SUM(CASE WHEN greptime_timestamp >= CURRENT_DATE THEN greptime_value END) AS today_count, SUM(CASE WHEN greptime_timestamp >= CURRENT_DATE - INTERVAL '1 day' AND greptime_timestamp < CURRENT_DATE THEN greptime_value END) AS yesterday_count；从全部结果用一条 SELECT 输出\n"
    "   4.6) 只有用户明确指定了绝对日期（如\"2026-06-01到2026-06-02\"）时，才使用硬编码日期字符串\n"
    "\n"
)

EXPECTED_DIALECT_RULES = (
    "5、GreptimeDB 底层使用 DataFusion 查询引擎，以下 PostgreSQL 语法不兼容，必须避免：\n"
    "   5.1) 没有 DATE() 函数，日期过滤用字符串比较或 NOW()/CURRENT_DATE 函数：greptime_timestamp >= '2026-06-01 00:00:00' 或 greptime_timestamp >= NOW() - INTERVAL '7 days'；需要按天聚合时用 date_trunc('day', 列) 替代 DATE(列)\n"
    "   5.2) SELECT DISTINCT 时，ORDER BY 的所有列必须出现在 SELECT 列表中，否则 DataFusion 拒绝规划；常见错误示例：SELECT DISTINCT a.node_id FROM t1 a JOIN t2 b ... ORDER BY a.greptime_value DESC, b.greptime_value DESC → 报错 \"must appear in select list\"。修正方法：要么把 ORDER BY 的列加进 SELECT，要么把 ORDER BY 改为底层聚合（GROUP BY + ORDER BY SUM(...) / MAX(...)）而非 DISTINCT 后排序\n"
    "   5.3) 时间戳之间不能做乘除运算（timestamp/timestamp 或 timestamp*n 等不支持）\n"
    "   5.4) 多表 JOIN 或子查询中，列引用务必带表别名（如 t.node_id），避免仅写 node_id\n"
    "   5.5) 时间戳值写成完整的 ISO 字符串 '2026-06-01 00:00:00'，不要简写为 '2026-06-01'\n"
    "   5.6) 子查询中避免 SELECT *（DataFusion 可能无法正确展开），尽量显式列出所需列名\n"
    "   5.7) date_part 等函数只能用于真正的时间戳列，不能对聚合后的数值列调用\n"
    "   5.8) 部分聚合函数不支持下列 PostgreSQL 写法，必须使用对应的 DataFusion 版本：\n"
    "      - 不支持 approx_percentile() → 用 approx_percentile_cont(分位数) WITHIN GROUP (ORDER BY 列)，格式为 approx_percentile_cont(0.95) WITHIN GROUP (ORDER BY greptime_value)，每个分位数单独计算一列；也支持 median(列) 作为 P50 简写\n"
    "      - 不支持 variance() → 用 var_samp() 或 var_pop()\n"
    "      - 不支持 percentile_disc() → 用 approx_percentile_cont() 近似替代\n"
    "   5.9) 不支持 MERGE / UPDATE / DELETE 等 DML 语句，只允许 SELECT 查询\n"
    "   5.10) 禁止使用 UNION / UNION ALL / INTERSECT / EXCEPT，也禁止用分号分隔多个 SELECT 语句（GreptimeDB 不支持），多时段对比改写为 SUM(CASE WHEN 条件 THEN 值 END) 同一查询内并列两列，INTERSECT/EXCEPT 改用 JOIN 或 CASE WHEN 改写\n"
    "   5.11) 增量/趋势/变化类问题：优先使用自连接差分计算变化量（DataFusion 可能不支持 LAG() 窗口函数）。典型写法：SELECT a.greptime_value - b.greptime_value AS delta FROM t a JOIN t b ON a.node_id=b.node_id AND a.greptime_timestamp = b.greptime_timestamp - INTERVAL '1 hour'；如使用 LAG(GREPTIME_VALUE) OVER (PARTITION BY 维度列 ORDER BY greptime_timestamp) 报错，改用上述自连接方式；变化率：(a.greptime_value - b.greptime_value) / NULLIF(b.greptime_value, 0)。累计值指标（表名含 _total/_count_total）需特别警惕：直接 SUM/AVG 是常见错误\n"
    "   5.12) 时间粒度聚合：当用户问题包含\"每小时\"、\"每分钟\"、\"按小时汇总\"、\"按天汇总\"等时间粒度词时，SQL **必须**使用 DATE_TRUNC 显式指定时间桶：\"每小时\" → date_trunc('hour', greptime_timestamp)；\"每分钟\" → date_trunc('minute', greptime_timestamp)；\"按天\" → date_trunc('day', greptime_timestamp)。GreptimeDB 不支持 DATE()，DATE_TRUNC 是唯一合法的时间聚合方式\n"
    "   5.13) 多指标联合查询：当用户问题包含\"结合\"、\"对比\"、\"同时满足\"、\"比值\"、\"两边都\"等词时，SQL **必须**从多个相关表 JOIN 查询，禁止只查一张表就声称\"结合了两个指标\"。Cockroach 监控表常成对出现：xxx_count（采样次数）+ xxx_sum（采样总和），\"平均耗时/平均延迟\"必须 SUM(_sum) / SUM(_count) JOIN 两张表，仅 AVG(_count) 是常见错误\n"
    "   5.14) 分组聚合：当用户问题包含\"每个X\"、\"按X分组\"、\"各类别\"、\"各节点\"、\"每个实例\"等词时，SQL **必须**使用 GROUP BY 维度列。仅有 SUM/AVG/MAX 而无 GROUP BY 是常见错误，会导致返回单一聚合值而非按维度拆分的多行结果\n"
    "\n"
)

EXPECTED_GEN_HEAD_POSTGRESQL = (
    "你现在是一名postgresql数据分析专家，你的任务是根据参考的数据库schema和用户的问题，编写正确的SQL来回答用户的问题，生成的SQL用```sql 和```包围起来。\n"
    "注意：\n"
    "1、表名已经包含了完整的 schema 前缀（如 sundb_metrics.table_name），请直接引用这些表名，**禁止**添加 'public.' 或其他任何额外的库名/Schema 前缀。表名区分大小写，必须与 schema 中显示的完全一致（如 schedules_backup 而非 schedules_BACKUP）。\n"
    "2、只生成一个 SQL 语句。\n"
    "3、对于查询明细数据（不含 COUNT/SUM/AVG/GROUP BY 等聚合），请在 SQL 末尾加 LIMIT 500 限制返回行数。\n"
)

EXPECTED_FIX_HEAD_SYNTAX_ERROR = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时出现了**语法错误**。请修复SQL中的语法问题。\n"
    "注意：\n"
    "1. 仅修复语法错误，不允许改变SQL的逻辑。\n"
    "2. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_COLUMN_NOT_FOUND = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时报告**列不存在**。请仔细检查数据库schema，尝试替换为schema中实际存在的列名。\n"
    "注意：\n"
    "1. 只修改列名，不改变SQL的查询逻辑。\n"
    "2. 如果原列名在schema中找不到，尝试语义最接近的列名。\n"
    "3. 如果确实没有匹配的列，可以适当简化查询（如用 SELECT * 替代）。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_TABLE_NOT_FOUND = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时报告**表不存在**。请仔细检查数据库schema，尝试替换为schema中实际存在的表名。\n"
    "注意：\n"
    "1. 只修改表名，不改变SQL的查询逻辑。\n"
    "2. 在schema中查找语义最接近的表名。\n"
    "3. 如果确实没有匹配的表，请在输出中说明。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_FUNCTION_NOT_FOUND = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时报告**函数不存在**。请尝试用数据库实际支持的函数替换。\n"
    "GreptimeDB/DataFusion 支持的聚合函数：COUNT, SUM, AVG, MIN, MAX, STDDEV, var_samp, var_pop, approx_percentile_cont(分位数) WITHIN GROUP (ORDER BY 列), percentile_cont(分位数) WITHIN GROUP (ORDER BY 列)。\n"
    "注意：\n"
    "1. approx_percentile → 必须写成 approx_percentile_cont(0.95) WITHIN GROUP (ORDER BY col)，不是 approx_percentile(col, 0.95)\n"
    "2. variance → 用 var_samp 或 var_pop 替代\n"
    "3. 如果无法找到等价函数，可以简化查询逻辑（如用 ORDER BY + LIMIT 近似分位数）\n"
    "4. LAG()/LEAD() 等窗口函数可能不被 DataFusion 支持，改用自连接差分计算。\n"
    "5. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_TYPE_ERROR = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时出现了**类型/强制转换错误**。请添加或修正CAST类型转换。\n"
    "注意：\n"
    "1. 添加适当的 CAST(expr AS type) 转换不兼容的类型。\n"
    "2. 对于比较操作，确保两边类型一致。\n"
    "3. 对于聚合函数参数，确保类型正确。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_JOIN_ERROR = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时出现了**JOIN/歧义引用错误**。请给所有有歧义的列引用加上表名前缀。\n"
    "注意：\n"
    "1. 列名需要加上完整的表名前缀（如 table.column）。\n"
    "2. 如果使用了别名，请使用别名前缀。\n"
    "3. 如果使用了 SELECT DISTINCT + ORDER BY，确保 ORDER BY 的列都在 SELECT 列表中，或改用 GROUP BY + 聚合函数替代 DISTINCT。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_UNSUPPORTED_STATEMENT = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时报告**语句不被支持**。请检查SQL开头是否有多余的关键词（如 'sql' 前缀），并清理SQL。\n"
    "注意：\n"
    "1. 确保SQL以 SELECT 开头，没有多余的前缀词。\n"
    "2. 确保只有一条SQL语句。\n"
    "3. 移除任何非标准的语法结构。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_PLANNER_ERROR = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时数据库规划器返回了错误。请尝试简化SQL，可能涉及子查询重写、使用更简单的表达式。\n"
    "注意：\n"
    "1. 可以拆分子查询为更简单的形式。\n"
    "2. 简化 WHERE 子句中的复杂表达式。\n"
    "3. 如果使用了窗口函数或CTE，尝试重写为简单查询。\n"
    "4. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_DISTINCT_ORDERBY_ERROR = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL因 SELECT DISTINCT + ORDER BY 列不在 SELECT 列表中被拒绝。\n"
    "修复方法（优先用方法1）：\n"
    "1. 改用 GROUP BY + 聚合函数（MAX/SUM）替代 DISTINCT 后排序，如：\n"
    "   SELECT node_id, MAX(greptime_value) AS max_val FROM t GROUP BY node_id ORDER BY max_val DESC\n"
    "2. 或将 ORDER BY 的列加入 SELECT 列表。\n"
    "注意：\n"
    "1. 生成的SQL用```sql 和```包围起来。\n"
)

EXPECTED_FIX_HEAD_DEFAULT = (
    "现在你是一个GreptimeDB数据分析专家。下面的SQL执行时数据库返回了错误。请根据错误信息修复SQL。\n"
    "注意：\n"
    "1. 只修改必要的部分，尽量保持原SQL的逻辑不变。\n"
    "2. 如果错误无法修复，可以尝试生成等价但语法不同的SQL。\n"
    "3. 生成的SQL用```sql 和```包围起来。\n"
)


EXPECTED_GEN_SYSTEM_GREPTIMEDB = (
    EXPECTED_GEN_HEAD_GREPTIMEDB
    + EXPECTED_TIME_RULES
    + EXPECTED_DIALECT_RULES
    + "【数据库schema】\n"
    + MSCHEMA
    + "\n"
)

EXPECTED_GEN_SYSTEM_POSTGRESQL = (
    EXPECTED_GEN_HEAD_POSTGRESQL
    + EXPECTED_TIME_RULES
    + "【数据库schema】\n"
    + MSCHEMA
    + "\n"
)

EXPECTED_GEN_USER = "用户的问题是: " + QUERY


def _expected_fix_user(error_info: str, sql: str = INITIAL_SQL) -> str:
    return (
        "【问题】\n"
        + QUERY
        + "\n\n【待检查SQL】\n"
        + sql
        + "\n\n【错误信息】\n"
        + error_info
    )


# ── 桩与截获 ─────────────────────────────────────────────────────────


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXED_NOW


def _llm_response(sql: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = f"```sql\n{sql}\n```"
    return response


def _make_db_env(dialect: str, first_error: str | None = None) -> MagicMock:
    env = MagicMock()
    env.dialect = dialect
    env.mschema_str = MSCHEMA
    ok = (True, ([(1,)], ["id"]))
    side_effect = [ok] if first_error is None else [(False, first_error), ok]
    env.database.fetch_async = AsyncMock(side_effect=side_effect)
    return env


@pytest.fixture
def gateway(monkeypatch):
    gw = MagicMock()
    gw.chat_completion = AsyncMock(
        side_effect=[_llm_response(INITIAL_SQL), _llm_response(REPAIRED_SQL)]
    )
    monkeypatch.setattr(sql_pipeline, "datetime", _FixedDatetime)
    monkeypatch.setattr(schema_env, "FULL_TABLE_LIST", list(TABLE_LIST))
    with patch(
        "xiyan_mcp_server.sql_pipeline.get_llm_gateway", return_value=gw
    ):
        yield gw


def _captured_messages(gw: MagicMock) -> list:
    return [call.kwargs["messages"] for call in gw.chat_completion.await_args_list]


async def _run(gw: MagicMock, dialect: str, first_error: str | None = None) -> list:
    env = _make_db_env(dialect, first_error)
    result = await sql_pipeline.sql_gen_and_execute(
        env, QUERY, deadline=Deadline.after(30)
    )
    assert "error" not in result
    return _captured_messages(gw)


# ── sql_gen_and_execute 首次生成 ─────────────────────────────────────


class TestSqlGenPrompt:
    @pytest.mark.asyncio
    async def test_greptimedb_first_call_messages(self, gateway):
        calls = await _run(gateway, "GreptimeDB")
        assert len(calls) == 1
        assert calls[0] == [
            {"role": "system", "content": EXPECTED_GEN_SYSTEM_GREPTIMEDB},
            {"role": "user", "content": EXPECTED_GEN_USER},
        ]

    @pytest.mark.asyncio
    async def test_non_greptimedb_has_no_dialect_rules(self, gateway):
        calls = await _run(gateway, "postgresql")
        assert len(calls) == 1
        assert calls[0] == [
            {"role": "system", "content": EXPECTED_GEN_SYSTEM_POSTGRESQL},
            {"role": "user", "content": EXPECTED_GEN_USER},
        ]


# ── sql_fix 经由修复循环的渲染结果 ───────────────────────────────────


class TestSqlFixPromptViaFixLoop:
    @pytest.mark.asyncio
    async def test_syntax_error(self, gateway):
        error = "sql parser error: syntax error at or near FROM"
        calls = await _run(gateway, "GreptimeDB", error)
        assert len(calls) == 2
        assert calls[0][0]["content"] == EXPECTED_GEN_SYSTEM_GREPTIMEDB
        assert calls[1] == [
            {
                "role": "system",
                "content": (
                    EXPECTED_FIX_HEAD_SYNTAX_ERROR
                    + "\n" + EXPECTED_DIALECT_RULES
                    + "\n" + EXPECTED_TIME_RULES
                    + "\n【数据库schema】\n" + MSCHEMA
                ),
            },
            {"role": "user", "content": _expected_fix_user(error)},
        ]

    @pytest.mark.asyncio
    async def test_syntax_error_without_dialect_rules(self, gateway):
        error = "sql parser error: syntax error at or near FROM"
        calls = await _run(gateway, "postgresql", error)
        assert len(calls) == 2
        assert calls[1] == [
            {
                "role": "system",
                "content": (
                    EXPECTED_FIX_HEAD_SYNTAX_ERROR.replace(
                        "GreptimeDB数据分析专家", "postgresql数据分析专家"
                    )
                    + "\n" + EXPECTED_TIME_RULES
                    + "\n【数据库schema】\n" + MSCHEMA
                ),
            },
            {"role": "user", "content": _expected_fix_user(error)},
        ]

    @pytest.mark.asyncio
    async def test_table_not_found_with_candidates(self, gateway):
        error = 'Error during planning: table "greptime.public.cpu_usge" not found'
        calls = await _run(gateway, "GreptimeDB", error)
        assert len(calls) == 2
        assert calls[1] == [
            {
                "role": "system",
                "content": (
                    EXPECTED_FIX_HEAD_TABLE_NOT_FOUND
                    + "\n" + EXPECTED_DIALECT_RULES
                    + "\n" + EXPECTED_TIME_RULES
                    + "\n【数据库schema】\n" + MSCHEMA
                    + "\n【schema 中实际存在的相似表名（请从中选择）】\n"
                    + "  - cockroach_metrics.cpu_usage\n"
                    + "  - cockroach_metrics.cpu_user\n"
                    + "  - cockroach_metrics.mem_usage"
                ),
            },
            {"role": "user", "content": _expected_fix_user(error)},
        ]

    @pytest.mark.asyncio
    async def test_column_not_found_with_valid_fields(self, gateway):
        error = (
            "Schema error: No field named hostt. "
            "Valid fields are host, greptime_timestamp, greptime_value."
        )
        calls = await _run(gateway, "GreptimeDB", error)
        assert len(calls) == 2
        assert calls[1] == [
            {
                "role": "system",
                "content": (
                    EXPECTED_FIX_HEAD_COLUMN_NOT_FOUND
                    + "\n" + EXPECTED_DIALECT_RULES
                    + "\n" + EXPECTED_TIME_RULES
                    + "\n【数据库schema】\n" + MSCHEMA
                    + "\n【该表实际存在的字段】\n"
                    + "host, greptime_timestamp, greptime_value\n"
                    + "请只使用上述字段。\n"
                ),
            },
            {"role": "user", "content": _expected_fix_user(error)},
        ]

    @pytest.mark.asyncio
    async def test_default_branch(self, gateway):
        error = "Internal error: something went wrong"
        calls = await _run(gateway, "GreptimeDB", error)
        assert len(calls) == 2
        assert calls[1] == [
            {
                "role": "system",
                "content": (
                    EXPECTED_FIX_HEAD_DEFAULT
                    + "\n" + EXPECTED_DIALECT_RULES
                    + "\n" + EXPECTED_TIME_RULES
                    + "\n【数据库schema】\n" + MSCHEMA
                ),
            },
            {"role": "user", "content": _expected_fix_user(error)},
        ]


# ── sql_fix 直接调用：覆盖每一种错误类型的提示词头 ────────────────────


FIX_HEADS = {
    "syntax_error": EXPECTED_FIX_HEAD_SYNTAX_ERROR,
    "column_not_found": EXPECTED_FIX_HEAD_COLUMN_NOT_FOUND,
    "table_not_found": EXPECTED_FIX_HEAD_TABLE_NOT_FOUND,
    "function_not_found": EXPECTED_FIX_HEAD_FUNCTION_NOT_FOUND,
    "type_error": EXPECTED_FIX_HEAD_TYPE_ERROR,
    "join_error": EXPECTED_FIX_HEAD_JOIN_ERROR,
    "unsupported_statement": EXPECTED_FIX_HEAD_UNSUPPORTED_STATEMENT,
    "planner_error": EXPECTED_FIX_HEAD_PLANNER_ERROR,
    "distinct_orderby_error": EXPECTED_FIX_HEAD_DISTINCT_ORDERBY_ERROR,
    "other": EXPECTED_FIX_HEAD_DEFAULT,
    "object_not_found": EXPECTED_FIX_HEAD_DEFAULT,
    "unknown": EXPECTED_FIX_HEAD_DEFAULT,
}


class TestSqlFixPromptDirect:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("error_type", sorted(FIX_HEADS))
    async def test_each_error_type(self, monkeypatch, error_type):
        gw = MagicMock()
        gw.chat_completion = AsyncMock(return_value=_llm_response(REPAIRED_SQL))
        monkeypatch.setattr(schema_env, "FULL_TABLE_LIST", None)
        with patch(
            "xiyan_mcp_server.sql_pipeline.get_llm_gateway", return_value=gw
        ):
            fixed = await sql_pipeline.sql_fix(
                "GreptimeDB", MSCHEMA, QUERY, INITIAL_SQL, "boom",
                error_type=error_type, deadline=Deadline.after(30),
            )
        assert fixed == REPAIRED_SQL
        assert _captured_messages(gw) == [[
            {
                "role": "system",
                "content": FIX_HEADS[error_type] + "\n【数据库schema】\n" + MSCHEMA,
            },
            {"role": "user", "content": _expected_fix_user("boom")},
        ]]
