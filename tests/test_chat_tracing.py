import pytest
from unittest.mock import AsyncMock
from types import SimpleNamespace
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import app.api.chat as chat_module
from app.main import app

@pytest.fixture
def memory_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    chat_module.tracer = provider.get_tracer("nexusllm.chat")
    return exporter

def test_litellm_provider_call_tracing(monkeypatch, memory_exporter):
    client = TestClient(app)

    async def mock_acompletion(*args, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Mocked response text")
                )
            ],
            model=kwargs.get("model", "test-model"),
        )

    monkeypatch.setattr(chat_module.litellm, "acompletion", mock_acompletion)

    response = client.post(
        "/v1/chat",
        json={
            "model": "ollama_chat/qwen2.5:1.5b",
            "message": "Hello world",
            "temperature": 0.7,
        },
    )

    assert response.status_code == 200
    spans = memory_exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    assert "litellm_provider_call" in span_names

    provider_span = next(s for s in spans if s.name == "litellm_provider_call")
    assert "llm.provider_model" in provider_span.attributes
    assert "llm.fallback_used" in provider_span.attributes
    assert "llm.provider_duration_ms" in provider_span.attributes
