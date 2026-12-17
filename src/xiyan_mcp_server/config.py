"""配置加载与全局配置项

导入本模块即读取并校验 config.yml（路径可由环境变量 YML 指定），
其余模块通过 ``config.<名字>`` 读取这里的配置项。
"""

import logging
import os
import re

import yaml

from .runtime import RuntimeConfig
from .utils.db_config import DBConfig
from .utils.db_util import build_pool_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("xiyan_mcp_server")


def _expand_env_vars(obj):
    """
    递归展开配置中的环境变量

    支持格式：
    - ${VAR} - 必需的环境变量
    - ${VAR:-default} - 带默认值的环境变量
    """
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    elif isinstance(obj, str):
        # 匹配 ${VAR} 或 ${VAR:-default} 格式
        pattern = r'\$\{([^:}]+)(?::-([^}]*))?\}'

        def replace_env_var(match):
            var_name = match.group(1)
            default_value = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_value)

        return re.sub(pattern, replace_env_var, obj)
    else:
        return obj


def get_yml_config():
    config_path = os.getenv(
        "YML", os.path.join(os.path.dirname(__file__), "config.yml")
    )
    logger.info(f"Loading configuration from {config_path}")
    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        # 展开环境变量
        config = _expand_env_vars(config)
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file {config_path} not found.")
        raise
    except yaml.YAMLError as exc:
        logger.error(f"Error parsing configuration file {config_path}: {exc}")
        raise


def validate_config(config: dict) -> None:
    """验证配置文件的必需字段

    Args:
        config: 配置字典

    Raises:
        ValueError: 当缺少必需字段时
    """
    # 定义 SQLite 以外的数据库所需的必需字段
    db_required_fields = ["dialect", "host", "port", "user", "password", "database"]

    # 检查 model section
    if "model" not in config:
        raise ValueError("配置文件缺少必需的 section: [model]")

    model_config = config["model"]
    for field in ["name", "key", "url"]:
        if field not in model_config or model_config[field] is None:
            raise ValueError(f"配置文件 [model] 缺少必需字段: {field}")

    # 检查 database section（SQLite 除外）
    if "database" not in config:
        raise ValueError("配置文件缺少必需的 section: [database]")

    db_config = config["database"]
    dialect = db_config.get("dialect", "").lower()

    # SQLite 只需要 dialect 字段
    if dialect != "sqlite":
        for field in db_required_fields:
            if field not in db_config or db_config[field] is None:
                raise ValueError(f"配置文件 [database] 缺少必需字段: {field}")


def get_xiyan_config(db_config):
    dialect = db_config.get("dialect", "mysql")

    if dialect.lower() == "sqlite":
        xiyan_db_config = DBConfig(
            dialect=dialect,
            db_path=db_config.get("db_path"),
        )
    else:
        xiyan_db_config = DBConfig(
            dialect=dialect,
            db_name=db_config["database"],
            user_name=db_config["user"],
            db_pwd=db_config["password"],
            db_host=db_config["host"],
            port=db_config["port"],
        )
    return xiyan_db_config


global_config = get_yml_config()
validate_config(global_config)
mcp_config = global_config.get("mcp", {})
model_config = global_config["model"]
global_db_config = global_config["database"]
global_system_prefix = global_db_config.get("system", "")
global_xiyan_db_config = get_xiyan_config(global_db_config)
dialect = global_db_config.get("dialect", "mysql")

# ── 查询结果最大行数（同时作用于 get_data 与 HDFS 导出）──
STARTUP_RUNTIME_CONFIG = RuntimeConfig.from_dict(global_config)
MAX_RESULT_ROWS = STARTUP_RUNTIME_CONFIG.max_result_rows
# ── 数据库连接池参数（来自 config.yml 的 database_pool 段）──
DB_POOL_CONFIG = build_pool_config(
    pool_size=STARTUP_RUNTIME_CONFIG.database.pool_size,
    max_overflow=STARTUP_RUNTIME_CONFIG.database.max_overflow,
    pool_timeout=STARTUP_RUNTIME_CONFIG.database.pool_timeout_seconds,
)
# 规范化 dialect 作为 URL scheme（下划线不允许在 URL scheme 中）
dialect_scheme = dialect.replace("_", "-")

# Schema 过滤配置（是否启用见 schema_env.schema_filter_enabled：启动时 Redis 不可用会被关闭）
schema_filter_config = global_config.get("schema_filter", {})

embedding_config = global_config.get("embedding", {})
redis_config = global_config.get("redis", {})

# HDFS 配置
hdfs_config = global_config.get("hdfs", {})
hdfs_enabled = hdfs_config.get("enabled", False)

# Schema 检索器配置（延迟初始化）
# 索引名按 database.system 自动派生：xiyan_schema + "_" + system，实现多工作空间隔离
_base_index_name = redis_config.get("index_name", "xiyan_schema")
_workspace_index_name = (
    f"{_base_index_name}_{global_system_prefix.lower()}"
    if global_system_prefix else _base_index_name
)
STAGE2_CONFIG = schema_filter_config.get("stage2", {}) or {}
RETRIEVER_CONFIG = {
    "index_name": _workspace_index_name,
    "top_k": schema_filter_config.get("top_k", 5),
    "score_threshold": schema_filter_config.get("score_threshold", 0.6),
    "stage2": STAGE2_CONFIG,
    "knowledge_dir": schema_filter_config.get("knowledge_dir", "json"),
    "system_prefix": global_system_prefix,
}
