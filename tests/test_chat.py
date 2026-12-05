from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app.main import app
from app.services.router import select_model

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    """Keep tests off the real Redis limiter; individual tests can override this."""

    async def allow(*args, **kwargs):
        return None

    monkeypatch.setattr("app.api.chat.check_rpm_limit", allow)
    monkeypatch.setattr("app.api.chat.check_tpm_limit", allow)
    monkeypatch.setattr("app.api.chat.record_tpm_usage", allow)


@pytest.mark.asyncio
async def test_chat_endpoint(monkeypatch):

    async def mock_generate_response(model, message, *args, **kwargs):
        return "A transformer uses self-attention."

    monkeypatch.setattr(
        "app.api.chat.chat",
        mock_generate_response
    )

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "message": "Explain transformers."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "ollama_chat/qwen2.5:1.5b"
    assert data["response"] == "A transformer uses self-attention."
    assert "request_id" in data
    assert len(data["request_id"]) > 0

def test_chat_invalid_request():

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b"
        }
    )

    assert response.status_code == 422


def test_semantic_cache_hit_for_message_request(monkeypatch):
    observed = {}

    async def cache_miss(redis, key):
        return None

    async def semantic_hit(model, messages):
        observed["model"] = model
        observed["messages"] = messages
        return "semantic answer"

    monkeypatch.setattr("app.api.chat.get_cached_response", cache_miss)
    monkeypatch.setattr("app.api.chat.lookup_semantic_cache", semantic_hit)

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "message": "A similar prompt",
            "temperature": 0.1,
        },
    )

    assert response.status_code == 200
    assert response.json()["cache_type"] == "semantic"
    assert observed["messages"] == [
        {"role": "user", "content": "A similar prompt"}
    ]


def test_messages_request_is_stored_in_both_caches(monkeypatch):
    observed = {}

    async def cache_miss(redis, key):
        return None

    async def semantic_miss(model, messages):
        return None

    async def mock_chat_completions(request, *, redis, cache_key):
        return {
            "choices": [{"message": {"content": "generated answer"}}],
        }

    async def mock_cache_response(redis, key, response):
        observed["exact_response"] = response

    async def mock_store_semantic(model, messages, response):
        observed["semantic_messages"] = messages
        observed["semantic_response"] = response

    monkeypatch.setattr("app.api.chat.get_cached_response", cache_miss)
    monkeypatch.setattr("app.api.chat.lookup_semantic_cache", semantic_miss)
    monkeypatch.setattr("app.api.chat._chat_completions", mock_chat_completions)
    monkeypatch.setattr("app.api.chat.cache_response", mock_cache_response)
    monkeypatch.setattr("app.api.chat.store_semantic_cache", mock_store_semantic)

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "messages": [{"role": "user", "content": "A prompt"}],
            "temperature": 0.1,
        },
    )

    assert response.status_code == 200
    assert response.json()["cache_type"] == "none"
    assert observed["exact_response"] == "generated answer"
    assert observed["semantic_messages"] == [
        {"role": "user", "content": "A prompt"}
    ]
    assert observed["semantic_response"] == "generated answer"


def test_streaming_semantic_hit_reports_cache_type(monkeypatch):
    async def cache_miss(redis, key):
        return None

    async def semantic_hit(model, messages):
        return "semantic answer"

    monkeypatch.setattr("app.api.chat.get_cached_response", cache_miss)
    monkeypatch.setattr("app.api.chat.lookup_semantic_cache", semantic_hit)

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "message": "A similar prompt",
            "temperature": 0.1,
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["x-cache-type"] == "semantic"
    assert "semantic answer" in response.text


def test_exact_cache_key_includes_full_message_history(monkeypatch):
    cache_keys = []

    async def cache_miss(redis, key):
        cache_keys.append(key)
        return None

    async def semantic_miss(model, messages):
        return None

    async def mock_chat_completions(request, *, redis, cache_key):
        return {"choices": [{"message": {"content": "generated answer"}}]}

    async def mock_cache_response(redis, key, response):
        return None

    async def mock_store_semantic(model, messages, response):
        return None

    monkeypatch.setattr("app.api.chat.get_cached_response", cache_miss)
    monkeypatch.setattr("app.api.chat.lookup_semantic_cache", semantic_miss)
    monkeypatch.setattr("app.api.chat._chat_completions", mock_chat_completions)
    monkeypatch.setattr("app.api.chat.cache_response", mock_cache_response)
    monkeypatch.setattr("app.api.chat.store_semantic_cache", mock_store_semantic)

    for history in (
        [{"role": "user", "content": "Earlier context A"}],
        [{"role": "user", "content": "Earlier context B"}],
    ):
        response = client.post(
            "/v1/chat",
            json={
                "model": "ollama_chat/qwen2.5:1.5b",
                "messages": history + [{"role": "user", "content": "Same question"}],
                "temperature": 0.1,
            },
        )
        assert response.status_code == 200

    assert len(cache_keys) == 2
    assert cache_keys[0] != cache_keys[1]


def test_chat_rate_limited(monkeypatch):
    llm_calls = []

    async def over_limit(*args, **kwargs):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": "30"},
        )

    async def fake_llm(*args, **kwargs):
        llm_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fake answer"))],
            model=kwargs.get("model"),
        )

    monkeypatch.setattr("app.api.chat.check_rpm_limit", over_limit)
    monkeypatch.setattr("app.api.chat.litellm.acompletion", fake_llm)

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "message": "Hello",
            "temperature": 0.7,
        },
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert llm_calls == []


def test_cache_hit_and_model_reply_share_one_shape(monkeypatch):
    cached = {"value": None}

    async def exact_lookup(redis, key):
        return cached["value"]

    async def semantic_miss(model, messages):
        return None

    async def no_store(*args, **kwargs):
        return None

    async def fake_llm(*args, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fake answer"))],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )

    monkeypatch.setattr("app.api.chat.get_cached_response", exact_lookup)
    monkeypatch.setattr("app.api.chat.lookup_semantic_cache", semantic_miss)
    monkeypatch.setattr("app.api.chat.set_cached_completion", no_store)
    monkeypatch.setattr("app.api.chat.litellm.acompletion", fake_llm)

    body = {"model": "ollama_chat/qwen2.5:1.5b", "message": "Hello", "temperature": 0.1}
    miss = client.post("/v1/chat", json=body).json()
    cached["value"] = "fake answer"
    hit = client.post("/v1/chat", json=body).json()

    assert miss.keys() == hit.keys()
    assert miss["response"] == hit["response"] == "fake answer"
    assert (miss["cached"], hit["cached"]) == (False, True)
    assert miss["routing_strategy"] == hit["routing_strategy"] == "manual"
    assert miss["usage"]["total_tokens"] == 5


@pytest.mark.parametrize("length", [1, 29, 30, 31, 99, 100, 101])
def test_router_handles_every_length(length):
    assert select_model("a" * length)["model"]


@pytest.mark.parametrize("recording_fails", [False, True])
def test_non_streaming_reply_records_tokens(monkeypatch, recording_fails):
    recorded = []
    llm_calls = []

    async def fake_record(redis, api_key, tokens):
        recorded.append(tokens)
        if recording_fails:
            raise RuntimeError("redis broke")

    async def fake_llm(*args, **kwargs):
        llm_calls.append(kwargs["model"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fake answer"))],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )

    monkeypatch.setattr("app.api.chat.record_tpm_usage", fake_record)
    monkeypatch.setattr("app.api.chat.litellm.acompletion", fake_llm)

    response = client.post(
        "/v1/chat",
        json={"model": "ollama_chat/qwen2.5:1.5b", "message": "Hello", "temperature": 0.7},
    )

    assert response.status_code == 200
    assert recorded == [5]
    assert len(llm_calls) == 1


def test_ernie_alias_falls_back_when_it_fails(monkeypatch):
    calls = []

    async def fake_llm(*args, **kwargs):
        calls.append(kwargs["model"])
        if "ernie" in kwargs["model"]:
            raise RuntimeError("provider down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="backup answer"))],
        )

    monkeypatch.setattr("app.api.chat.litellm.acompletion", fake_llm)

    response = client.post("/v1/chat", json={"model": "ernie", "message": "Hello"})

    assert response.status_code == 200
    assert response.json()["fallback_used"] is True
    assert calls == [
        "openrouter/baidu/ernie-5.5-flash-preview:free",
        "openrouter/thinkingmachines/inkling-small",
    ]
