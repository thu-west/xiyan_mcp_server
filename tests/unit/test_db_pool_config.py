"""database_pool 配置作用到数据库引擎的单元测试"""

from types import SimpleNamespace

from xiyan_mcp_server import config, state
from xiyan_mcp_server.runtime import RuntimeConfig
from xiyan_mcp_server.utils import db_util


def test_build_pool_config_defaults_match_previous_hardcoded_values():
    assert db_util.build_pool_config() == db_util.POOL_CONFIG


def test_build_pool_config_overrides_only_pool_sizes():
    cfg = db_util.build_pool_config(pool_size=12, max_overflow=3, pool_timeout=7)
    assert cfg["pool_size"] == 12
    assert cfg["max_overflow"] == 3
    assert cfg["pool_timeout"] == 7
    # 其余参数沿用默认
    assert cfg["pool_recycle"] == db_util.POOL_CONFIG["pool_recycle"]
    assert cfg["pool_pre_ping"] is True
    # 不修改模块级默认值
    assert db_util.POOL_CONFIG["pool_size"] == 6


def test_init_db_conn_passes_pool_config_to_engine(monkeypatch):
    captured = {}

    def _fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return "ENGINE"

    monkeypatch.setattr(db_util, "create_engine", _fake_create_engine)
    db_config = SimpleNamespace(
        dialect="greptimedb_mysql", db_name="db", user_name="u", db_pwd="", db_host="h", port=4002,
    )
    pool = db_util.build_pool_config(pool_size=9, max_overflow=1, pool_timeout=2)
    assert db_util.init_db_conn(db_config, pool_config=pool) == "ENGINE"
    assert captured["kwargs"]["pool_size"] == 9
    assert captured["kwargs"]["max_overflow"] == 1
    assert captured["kwargs"]["pool_timeout"] == 2


def test_init_db_conn_without_pool_config_uses_defaults(monkeypatch):
    captured = {}
    monkeypatch.setattr(db_util, "create_engine", lambda url, **kw: captured.update(kw) or "ENGINE")
    db_config = SimpleNamespace(
        dialect="mysql", db_name="db", user_name="u", db_pwd="p", db_host="h", port=3306,
    )
    db_util.init_db_conn(db_config)
    assert captured["pool_size"] == db_util.POOL_CONFIG["pool_size"]


def test_server_pool_config_follows_database_pool_section():
    rc = RuntimeConfig.from_dict(config.global_config)
    assert config.DB_POOL_CONFIG["pool_size"] == rc.database.pool_size
    assert config.DB_POOL_CONFIG["max_overflow"] == rc.database.max_overflow
    assert config.DB_POOL_CONFIG["pool_timeout"] == rc.database.pool_timeout_seconds


def test_get_db_engine_uses_server_pool_config(monkeypatch):
    captured = {}

    def _fake_init_db_conn(db_config, pool_config=None):
        captured["pool_config"] = pool_config
        return "ENGINE"

    monkeypatch.setattr(state, "init_db_conn", _fake_init_db_conn)
    monkeypatch.setattr(state, "_db_engine", None)
    assert state.get_db_engine() == "ENGINE"
    assert captured["pool_config"] is config.DB_POOL_CONFIG
