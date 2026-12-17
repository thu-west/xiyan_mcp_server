"""embedding_async.py 单元测试

验证 AsyncEmbeddingService 的 API 模式与同步 EmbeddingService 行为一致：
- 同一份 mock 响应下，异步与同步得到完全相同的向量（含归一化行为、维度）
- 请求体格式（use_vllm_format / encoding_format）与同步版一致
- deadline 过期与 HTTP 超时的行为
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from xiyan_mcp_server.runtime import Deadline, DeadlineExceeded
from xiyan_mcp_server.utils.embedding_service import EmbeddingService
from xiyan_mcp_server.utils.embedding_async import AsyncEmbeddingService


def _mock_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status = MagicMock()
    return resp


def _make_sync_service(use_vllm_format=False, api_url="https://api-inference.modelscope.cn/v1/"):
    svc = EmbeddingService.__new__(EmbeddingService)
    svc.model_name = "test-model"
    svc.use_api = True
    svc.api_key = "test-key"
    svc.api_url = api_url
    svc.use_vllm_format = use_vllm_format
    svc.vector_dim = 3
    svc._model = None
    svc._model_type = None
    svc._session = MagicMock()
    return svc


def _make_async_service(payload, use_vllm_format=False, api_url="https://api-inference.modelscope.cn/v1/"):
    config = {
        "model": "test-model",
        "use_api": True,
        "api_key": "test-key",
        "api_url": api_url,
        "use_vllm_format": use_vllm_format,
        "vector_dim": 3,
    }
    svc = AsyncEmbeddingService(config, schema_metadata_concurrency=2)
    svc._started = True
    svc._semaphore = asyncio.Semaphore(2)
    svc._http_client = MagicMock()
    svc._http_client.post = AsyncMock(return_value=_mock_response(payload))
    return svc


class TestApiModeConsistency:
    """API 模式：异步与同步向量、请求体保持一致"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "use_vllm_format,api_url",
        [
            (False, "https://api-inference.modelscope.cn/v1/"),
            (False, "http://localhost:10001/v1/"),
            (True, "http://localhost:10001/v1/"),
        ],
    )
    async def test_same_mock_response_yields_same_vector(
        self, use_vllm_format, api_url
    ):
        # 非单位长度向量：验证两边对归一化的处理完全一致（均原样返回 API 结果）
        payload = {"data": [{"embedding": [3.0, 4.0, 0.0]}]}
        sync_svc = _make_sync_service(use_vllm_format=use_vllm_format, api_url=api_url)
        sync_svc._session.post.return_value = _mock_response(payload)
        async_svc = _make_async_service(
            payload, use_vllm_format=use_vllm_format, api_url=api_url
        )

        sync_vec = sync_svc.embed_single("hello")
        async_vec = await async_svc.embed_single_async(
            "hello", deadline=Deadline.after(5)
        )

        assert async_vec == sync_vec
        assert len(async_vec) == len(sync_vec) == 3

        sync_body = sync_svc._session.post.call_args.kwargs["json"]
        async_body = async_svc._http_client.post.await_args.kwargs["json"]
        assert async_body == sync_body
        assert ("encoding_format" in async_body) is (not use_vllm_format)

    @pytest.mark.asyncio
    async def test_dimension_matches_sync(self):
        payload = {"data": [{"embedding": [0.1] * 8}]}
        sync_svc = _make_sync_service()
        sync_svc._session.post.return_value = _mock_response(payload)
        async_svc = _make_async_service(payload)

        sync_vec = sync_svc.embed_single("hello")
        async_vec = await async_svc.embed_single_async(
            "hello", deadline=Deadline.after(5)
        )

        assert len(async_vec) == len(sync_vec) == 8


class TestDeadlineBehavior:
    """deadline 约束"""

    @pytest.mark.asyncio
    async def test_expired_deadline_raises_without_http_call(self):
        svc = _make_async_service({"data": []})
        with pytest.raises(DeadlineExceeded):
            await svc.embed_single_async("hello", deadline=Deadline.after(0))
        svc._http_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_http_timeout_maps_to_deadline_exceeded(self):
        import httpx

        svc = _make_async_service({"data": []})
        svc._http_client.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(DeadlineExceeded):
            await svc.embed_single_async("hello", deadline=Deadline.after(5))

    @pytest.mark.asyncio
    async def test_waiting_for_semaphore_respects_deadline(self):
        svc = _make_async_service({"data": []})
        await svc._semaphore.acquire()
        await svc._semaphore.acquire()
        try:
            with pytest.raises(DeadlineExceeded):
                await svc.embed_single_async("hello", deadline=Deadline.after(0.05))
        finally:
            svc._semaphore.release()
            svc._semaphore.release()
