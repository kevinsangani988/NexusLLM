import litellm
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app

client = TestClient(app)


def sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0


def test_cache_hit_is_counted_and_timed(monkeypatch):
    async def allow(*args, **kwargs):
        return None

    async def exact_hit(redis, key):
        return "cached answer"

    monkeypatch.setattr("app.api.chat.check_rpm_limit", allow)
    monkeypatch.setattr("app.api.chat.check_tpm_limit", allow)
    monkeypatch.setattr("app.api.chat.get_cached_response", exact_hit)
    requests_before = sample("nexus_requests_total", {"cache_type": "exact"})
    timed_before = sample("nexus_request_duration_seconds_count")

    response = client.post("/v1/chat", json={"message": "Hello", "temperature": 0.1})

    assert response.status_code == 200
    assert sample("nexus_requests_total", {"cache_type": "exact"}) == requests_before + 1
    assert sample("nexus_request_duration_seconds_count") == timed_before + 1
    assert "nexus_requests_total" in client.get("/metrics/").text


@pytest.mark.parametrize(
    "error, expected",
    [
        (RuntimeError("provider down"), 502),
        (litellm.RateLimitError("slow down", llm_provider="openrouter", model="x"), 429),
    ],
)
def test_provider_failure_returns_clear_status_and_is_counted(monkeypatch, error, expected):
    async def allow(*args, **kwargs):
        return None

    async def failing_llm(*args, **kwargs):
        raise error

    monkeypatch.setattr("app.api.chat.check_rpm_limit", allow)
    monkeypatch.setattr("app.api.chat.check_tpm_limit", allow)
    monkeypatch.setattr("app.api.chat.litellm.acompletion", failing_llm)
    before = sample("nexus_responses_total", {"status": str(expected)})

    response = client.post("/v1/chat", json={"model": "openrouter/test/no-fallback", "message": "Hi"})

    assert response.status_code == expected
    assert "All model providers failed" in response.json()["detail"]
    assert sample("nexus_responses_total", {"status": str(expected)}) == before + 1

