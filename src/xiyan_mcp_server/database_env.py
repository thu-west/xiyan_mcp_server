from typing import Optional

from .utils.db_source import HITLSQLDatabase


class DataBaseEnv:
    def __init__(self, database: HITLSQLDatabase):
        self.database = database
        self.dialect = database.dialect
        self.mschema = database.mschema
        self.db_name = database.db_name
        self._mschema_str: Optional[str] = None

    @property
    def mschema_str(self) -> str:
        """惰性渲染完整 M-Schema：首次读取且未被赋值时才调用 to_mschema() 并缓存"""
        if self._mschema_str is None:
            self._mschema_str = self.mschema.to_mschema()
        return self._mschema_str

    @mschema_str.setter
    def mschema_str(self, value: str) -> None:
        """赋值时直接覆盖（例如 Sub-Schema），之后不再触发完整渲染"""
        self._mschema_str = value
