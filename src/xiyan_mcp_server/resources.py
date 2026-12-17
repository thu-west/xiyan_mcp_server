"""MCP 资源（库 Schema、表内容）的同步实现，由 server.py 中注册的资源函数放到工作线程中调用。"""
import logging

from . import config, schema_env, state

logger = logging.getLogger("xiyan_mcp_server")


def read_schema_resource_sync() -> str:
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


def read_table_resource_sync(table_name: str) -> str:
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
