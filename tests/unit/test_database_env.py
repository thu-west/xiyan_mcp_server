"""database_env.py 单元测试：mschema_str 惰性渲染"""

from unittest.mock import MagicMock

from xiyan_mcp_server.database_env import DataBaseEnv


def _make_db():
    db = MagicMock()
    db.dialect = "greptimedb"
    db.db_name = "public"
    db.mschema = MagicMock()
    db.mschema.to_mschema.return_value = "FULL SCHEMA"
    return db


class TestMschemaStrLazyRender:
    """mschema_str 惰性属性"""

    def test_constructor_does_not_render(self):
        db = _make_db()
        DataBaseEnv(db)
        db.mschema.to_mschema.assert_not_called()

    def test_assignment_before_read_skips_render(self):
        db = _make_db()
        env = DataBaseEnv(db)
        env.mschema_str = "SUB SCHEMA"
        assert env.mschema_str == "SUB SCHEMA"
        db.mschema.to_mschema.assert_not_called()

    def test_first_read_renders_once_with_default_args(self):
        db = _make_db()
        env = DataBaseEnv(db)
        assert env.mschema_str == "FULL SCHEMA"
        assert env.mschema_str == "FULL SCHEMA"
        db.mschema.to_mschema.assert_called_once_with()

    def test_assignment_after_read_overrides_and_stops_render(self):
        db = _make_db()
        env = DataBaseEnv(db)
        assert env.mschema_str == "FULL SCHEMA"
        env.mschema_str = "SUB SCHEMA"
        assert env.mschema_str == "SUB SCHEMA"
        assert db.mschema.to_mschema.call_count == 1

    def test_empty_string_assignment_does_not_trigger_render(self):
        db = _make_db()
        env = DataBaseEnv(db)
        env.mschema_str = ""
        assert env.mschema_str == ""
        db.mschema.to_mschema.assert_not_called()
