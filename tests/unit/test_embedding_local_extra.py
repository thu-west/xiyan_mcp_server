"""本地 embedding 可选依赖缺失时的提示（WP-F）"""

import sys

import pytest

from xiyan_mcp_server.utils.embedding_service import EmbeddingService


def test_local_mode_missing_optional_dependency(monkeypatch):
    """未安装 sentence-transformers 时，本地模式应抛出带安装指引的 ImportError"""
    # 在 sys.modules 中放入 None 会让 `from sentence_transformers import ...` 抛 ImportError
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(ImportError) as exc_info:
        EmbeddingService({"use_api": False})

    message = str(exc_info.value)
    assert "local-embedding" in message
    assert "pip install 'xiyan_mcp_server[local-embedding]'" in message
    # 保留原始异常作为 __cause__
    assert isinstance(exc_info.value.__cause__, ImportError)


def test_api_mode_never_imports_sentence_transformers(monkeypatch):
    """API 模式不依赖本地模型库，构造时不应尝试导入 sentence_transformers"""
    # 若 API 模式尝试导入该模块会直接抛 ImportError，测试即失败
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    service = EmbeddingService({"use_api": True, "api_key": "test-key"})

    assert service.use_api is True
    assert service._model is None
