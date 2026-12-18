"""Schema 相关的进程级状态：过滤开关、表名清单、退回环境、Schema 资源缓存

其余模块一律通过 ``schema_env.<名字>`` 访问：``schema_filter_enabled`` 与
``FULL_TABLE_LIST`` 会在导入时按 Redis 可用性被改写，测试也在这里打补丁。
"""

import logging
import os
import threading
import time

from . import config, state
from .database_env import DataBaseEnv

logger = logging.getLogger("xiyan_mcp_server")

# Schema 过滤配置
schema_filter_enabled = config.schema_filter_config.get("enabled", False)
table_list_path = config.schema_filter_config.get("table_list", None)  # 可选：全量表模式用的表名清单

# 加载 table_list：
# - schema_filter 未启用时作为“全量表模式”的表名清单（FULL_TABLE_LIST，与 config.yml 注释一致）；
# - schema_filter 启用时仅作为检索失败的退回方案（FALLBACK_TABLE_LIST），避免退回完整 Schema
#   在表很多时超出模型上下文窗口。
FULL_TABLE_LIST = None
FALLBACK_TABLE_LIST = None
if table_list_path:
    if not os.path.isabs(table_list_path):
        table_list_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', '..', table_list_path
        )
    try:
        with open(table_list_path) as f:
            FALLBACK_TABLE_LIST = [line.strip() for line in f if line.strip()]
        logger.info(f"Loaded {len(FALLBACK_TABLE_LIST)} tables from {table_list_path}")
    except Exception as e:
        logger.warning(f"Failed to load table list from {table_list_path}: {e}")
        FALLBACK_TABLE_LIST = None
    if not schema_filter_enabled:
        FULL_TABLE_LIST = FALLBACK_TABLE_LIST


def qualify_table_name(name: str) -> str:
    """为裸表名添加 schema 前缀（cockroachdb* → cockroach_logs.，已含 '.' → 原样，其它 → cockroach_metrics.）"""
    if name.startswith("cockroachdb"):
        return f"cockroach_metrics.{name}"
    if "." in name:
        return name
    return f"cockroach_metrics.{name}"


def build_table_only_mschema(table_names: list, db_name: str = "cockroach") -> str:
    """构建极简 M-Schema：通用列说明 + 表名列表（无字段详情）"""
    COLUMN_LEGEND = (
        "【通用列说明】cockroach_metrics 下的表为 Prometheus 指标格式，列结构高度统一：\n"
        "- 所有表都有：greptime_timestamp (TIMESTAMP, 采集时间), greptime_value (FLOAT, 指标值),\n"
        "  instance (STRING, 采集实例), job (STRING, 采集任务名)\n"
        "- 99.7% 的表有：node_id (STRING, CockroachDB 节点 ID)\n"
        "- 约 30% 的表额外有：store (STRING, 存储 ID)\n"
        "- 约 6% 的表额外有：le (FLOAT, 直方图桶上界)\n"
    )
    lines = [COLUMN_LEGEND, f"【DB_ID】 {db_name}", "【Schema】"]
    for t in sorted(table_names):
        full_name = qualify_table_name(t)
        lines.append(f"# Table: {full_name}")
        lines.append("[")
        lines.append("]")
    return "\n".join(lines)


def make_fallback_env(db_source, reason: str) -> DataBaseEnv:
    """Schema 过滤不可用时的退回环境

    配置了 table_list 时使用表名清单模式的精简 M-Schema（与 schema_filter.enabled=false 相同）；
    否则沿用完整 Schema（原有行为）。
    """
    env = DataBaseEnv(db_source)
    if FALLBACK_TABLE_LIST:
        env.mschema_str = build_table_only_mschema(FALLBACK_TABLE_LIST)
        logger.warning(
            f"{reason}；退回表名清单模式: {len(FALLBACK_TABLE_LIST)} 张表, "
            f"{len(env.mschema_str)} 字符"
        )
    else:
        logger.warning(f"{reason}；使用完整 Schema")
    return env


logger.info(f"Schema 检索器索引名: {config.RETRIEVER_CONFIG['index_name']} (system={config.global_system_prefix})")
if config.STAGE2_CONFIG.get("enabled"):
    logger.info(
        f"二级筛选已启用: model={config.STAGE2_CONFIG.get('model_name')}, "
        f"N={config.STAGE2_CONFIG.get('stage1_top_n')}, M={config.STAGE2_CONFIG.get('stage2_top_m')}"
    )

# Schema 缓存配置
_SCHEMA_CACHE_TTL = 600  # TTL: 10 分钟（秒）
_schema_cache = {}  # {cache_key: (schema_str, expire_time)}
_schema_cache_lock = threading.Lock()


def get_schema_cache_key(db_name: str, system_prefix: str) -> str:
    """生成 Schema 缓存键"""
    return f"{db_name}:{system_prefix}"


def _is_cache_entry_valid(cache_entry, current_time: float) -> bool:
    """检查缓存条目是否有效"""
    if cache_entry is None:
        return False
    schema_str, expire_time = cache_entry
    return current_time < expire_time


def get_schema_from_cache(cache_key: str) -> str:
    """从缓存获取 Schema（线程安全，检查 TTL）"""
    with _schema_cache_lock:
        if cache_key in _schema_cache:
            cache_entry = _schema_cache[cache_key]
            current_time = time.time()

            if _is_cache_entry_valid(cache_entry, current_time):
                schema_str, expire_time = cache_entry
                logger.debug(f"返回缓存的 Schema (剩余 {int(expire_time - current_time)} 秒)")
                return schema_str
            else:
                # 缓存已过期，删除
                del _schema_cache[cache_key]
                logger.debug(f"Schema 缓存已过期: {cache_key}")
        return None


def set_schema_to_cache(cache_key: str, schema_str: str) -> None:
    """将 Schema 存入缓存（线程安全，设置过期时间）"""
    current_time = time.time()
    expire_time = current_time + _SCHEMA_CACHE_TTL

    with _schema_cache_lock:
        _schema_cache[cache_key] = (schema_str, expire_time)
        logger.debug(f"Schema 已缓存 (TTL: {_SCHEMA_CACHE_TTL} 秒)")


# 测试 Redis 连接（仅在启用时）
if schema_filter_enabled:
    try:
        state.get_redis_client()  # 测试连接
        logger.info("Schema 过滤已启用，Redis 连接测试成功")
    except Exception as e:
        logger.warning(
            f"Schema 过滤初始化失败，改为不过滤"
            f"（{'表名清单模式' if FALLBACK_TABLE_LIST else '完整 Schema'}）: {e}"
        )
        schema_filter_enabled = False
        # 与 schema_filter.enabled=false 保持一致：配置了 table_list 时走表名清单模式
        FULL_TABLE_LIST = FALLBACK_TABLE_LIST
