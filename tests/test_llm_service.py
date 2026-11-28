import pytest
from unittest.mock import AsyncMock
from app.services.fallback import complete_with_fallback
from types import SimpleNamespace
from unittest.mock import AsyncMock
from app.services.cache import CACHE_TTL_SECONDS, cache_response
from redis.asyncio import Redis

from app.services import llm_service


@pytest.mark.asyncio
async def test_generate_response(monkeypatch):

    mock_response = type(
        "MockResponse",
        (),
        {
            "choices": [
                type(
                    "MockChoice",
                    (),
                    {
                        "message": type(
                            "MockMessage",
                            (),
                            {"content": "Hello from the mock model"}
                        )()
                    }
                )()
            ]
        }
    )()

    mock_acompletion = AsyncMock(return_value=mock_response)

    monkeypatch.setattr(
        llm_service,
        "acompletion",
        mock_acompletion
    )

    result = await llm_service.chat_completions(
        model="ollama_chat/qwen2.5:1.5b",
        message="Hello"
    )

    assert result == "Hello from the mock model"
    mock_acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_completion_uses_fallback_after_primary_failure():
    completion = AsyncMock(
        side_effect=[
            ConnectionError("primary unavailable"),
            {"choices": [{"message": {"content": "fallback response"}}]},
        ]
    )

    result = await complete_with_fallback(
        completion,
        model="ollama_chat/qwen2.5:1.5b",
        fallback_model="openrouter/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
    )

    assert result.fallback_used is True
    assert result.attempted_model == "openrouter/test-model"
    assert result.response["choices"][0]["message"]["content"] == "fallback response"
    assert completion.await_count == 2


@pytest.mark.asyncio
async def test_stream_response_skips_usage_only_chunks(monkeypatch):
    usage_chunk = SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(total_tokens=12),
        model_dump=lambda: {"choices": [], "usage": {"total_tokens": 12}},
    )
    content_chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(delta=SimpleNamespace(content="Hello"))
        ],
        usage=None,
        model_dump=lambda: {
            "choices": [{"delta": {"content": "Hello"}}],
        },
    )

    async def mock_chunks():
        yield usage_chunk
        yield content_chunk

    async def mock_completion(**kwargs):
        return mock_chunks()

    monkeypatch.setattr(
        llm_service,
        "acompletion",
        mock_completion,
    )
    mock_cache_response = AsyncMock()
    mock_store_semantic_cache = AsyncMock()
    mock_record_tpm_usage = AsyncMock()
    monkeypatch.setattr(llm_service, "cache_response", mock_cache_response)
    monkeypatch.setattr(llm_service, "store_semantic_cache", mock_store_semantic_cache)
    monkeypatch.setattr(llm_service, "record_tpm_usage", mock_record_tpm_usage)
    redis = Redis.from_url("redis://localhost")

    output = [
        item
        async for item in llm_service.stream_response(
            model="openrouter/test-model",
            messages=[{"role": "user", "content": "Hello"}],
            redis=redis,
            cache_key="cache-key",
            cache_model="requested-model",
        )
    ]

    assert any("Hello" in item for item in output)
    assert output[-1] == "data: [DONE]\n\n"
    mock_cache_response.assert_awaited_once_with(redis, "cache-key", "Hello")
    mock_store_semantic_cache.assert_awaited_once_with(
        "requested-model",
        [{"role": "user", "content": "Hello"}],
        "Hello",
    )
    await redis.aclose()


@pytest.mark.asyncio
async def test_cache_response_uses_full_ttl():
    redis = SimpleNamespace(set=AsyncMock())

    await cache_response(redis, "nexus:chat_cache:test", "cached answer")

    redis.set.assert_awaited_once_with(
        "nexus:chat_cache:test",
        "cached answer",
        ex=CACHE_TTL_SECONDS,
    )


@pytest.mark.asyncio
async def test_stream_response_uses_fallback_on_primary_failure(monkeypatch):
    primary_called = False
    fallback_called = False

    async def mock_fallback_chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Fallback stream content"))],
            usage=None,
            model_dump=lambda: {"choices": [{"delta": {"content": "Fallback stream content"}}]},
        )

    async def mock_acompletion(*args, **kwargs):
        nonlocal primary_called, fallback_called
        model = kwargs.get("model")
        if model == "primary-model":
            primary_called = True
            raise ConnectionError("Primary model streaming connection failed")
        elif model == "fallback-model":
            fallback_called = True
            return mock_fallback_chunks()
        raise ValueError(f"Unexpected model: {model}")

    monkeypatch.setattr(llm_service, "acompletion", mock_acompletion)
    monkeypatch.setattr(llm_service.settings, "fallback_registry", {"primary-model": "fallback-model"})

    output = [
        item
        async for item in llm_service.stream_response(
            model="primary-model",
            messages=[{"role": "user", "content": "Hello"}],
        )
    ]

    assert primary_called is True
    assert fallback_called is True
    assert any("Fallback stream content" in item for item in output)
    assert output[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_chat_completions_streaming_sets_fallback_headers(monkeypatch):
    from app.schemas.chat import ChatRequest
    from fastapi.responses import StreamingResponse

    async def mock_fallback_chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Fallback stream content"))],
            usage=None,
            model_dump=lambda: {"choices": [{"delta": {"content": "Fallback stream content"}}]},
        )

    async def mock_acompletion(*args, **kwargs):
        model = kwargs.get("model")
        if model == "primary-model":
            raise ConnectionError("Primary model failed")
        elif model == "fallback-model":
            return mock_fallback_chunks()
        raise ValueError(f"Unexpected model: {model}")

    monkeypatch.setattr(llm_service, "acompletion", mock_acompletion)
    monkeypatch.setattr(llm_service.settings, "fallback_registry", {"primary-model": "fallback-model"})

    req = ChatRequest(
        model="primary-model",
        messages=[{"role": "user", "content": "test"}],
        stream=True,
    )
    res = await llm_service._chat_completions(req)
    assert isinstance(res, StreamingResponse)
    assert res.headers["X-Fallback-Used"] == "true"
    assert res.headers["X-Attempted-Model"] == "fallback-model"
    assert res._fallback_used is True
    assert res._attempted_model == "fallback-model"
