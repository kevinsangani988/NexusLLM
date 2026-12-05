# NexusLLM

An LLM gateway with two-layer caching, model routing, fallback and observability.

![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/framework-FastAPI-blue)
![Redis](https://img.shields.io/badge/cache-Redis%20Stack-blue)
![OpenTelemetry](https://img.shields.io/badge/tracing-OpenTelemetry-blue)
![Prometheus](https://img.shields.io/badge/metrics-Prometheus-blue)

NexusLLM provides one API in front of local and hosted language models. Repeated questions are answered from cache, failed calls can fall back to a backup model, and requests are traced and measured.

## Table of Contents

- [Features](#features)
- [Dashboard](#dashboard)
- [Architecture](#architecture)
- [Observability](#observability)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)

## Features

| Feature | Description |
|---|---|
| **Unified API** | One `/v1/chat` endpoint for Ollama and OpenRouter models through LiteLLM |
| **Routing** | Pick a model or an alias, or let the gateway choose by prompt length |
| **Exact cache** | Identical requests are served from Redis |
| **Semantic cache** | Reworded questions can reuse an answer, using vector similarity |
| **Fallback** | Registered models switch to a backup when the first one fails |
| **Rate limiting** | Requests and tokens per minute, counted atomically with Redis Lua |
| **Streaming** | Server-Sent Events with `"stream": true` |
| **Observability** | OpenTelemetry traces, Prometheus metrics and Grafana dashboards |

## Dashboard

![NexusLLM gateway observability dashboard in Grafana](docs/images/gateway-observability.png)

*Last 5 minutes of a synthetic load test using deliberately repeated and reworded prompts (`mistral-nemo` via OpenRouter). Real traffic will have a different cache hit rate.*

| Requests | Cache hit rate | Model calls avoided | p95 latency |
|---|---|---|---|
| 71 | 60.9% | 43 | 947 ms |

## Architecture

```mermaid
flowchart LR
    C([Client]) -->|POST /v1/chat| G

    subgraph G[NexusLLM Gateway · FastAPI]
        direction TB
        RL[Rate limiter] --> R[Model router] --> CA{Cache hit?}
        CA -->|no| P[LiteLLM call<br/>with fallback]
    end

    CA -->|yes| C
    P --> O[(Ollama<br/>local)]
    P --> OR[(OpenRouter<br/>hosted)]

    RL <--> RD[(Redis Stack)]
    CA <--> RD

    G -. OTLP traces .-> GC[Grafana Cloud]
    PR[Prometheus] -->|scrapes /metrics/| G
    PR -. remote write .-> GC
```

### Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant M as Model

    C->>G: prompt
    G->>R: check rate limits
    G->>G: choose model
    alt temperature ≤ 0.2
        G->>R: exact lookup
        G->>R: semantic lookup (if no exact match)
    end
    alt cache hit
        G-->>C: cached answer
    else cache miss
        G->>M: completion
        Note over G,M: on failure, try the fallback model
        M-->>G: answer
        G->>R: record tokens, store answer
        G-->>C: answer
    end
```

## Observability

| Signal | Pipeline | What you see |
|---|---|---|
| **Traces** | App → OTLP/HTTP → Grafana Cloud | Spans for routing, cache lookup and the provider call |
| **Metrics** | App `/metrics/` → Prometheus → remote write → Grafana Cloud | Traffic, hit rate, latency, errors |

### Metrics

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `nexus_requests_total` | Counter | `cache_type`: `none`, `exact`, `semantic` | Chat requests by cache result |
| `nexus_responses_total` | Counter | `status` | Chat responses by HTTP status |
| `nexus_request_duration_seconds` | Histogram | none | Request duration (for streams, time until the response starts) |

### Ready-made dashboards

| File | Purpose |
|---|---|
| [`nexusllm-gateway.json`](grafana/dashboards/nexusllm-gateway.json) | Detailed view with cache trends and recent traces (shown above) |
| [`nexusllm-readme.json`](grafana/dashboards/nexusllm-readme.json) | Compact live view with error rate and HTTP status |

Import them in Grafana with **Dashboards → New → Import**. They expect the Grafana Cloud data source IDs `grafanacloud-prom` and `grafanacloud-traces`; change these if yours differ.

### How fast is a cache hit?

Measured in one small local test, so treat these as indicative:

| Path | Average time |
|---|---|
| Exact cache hit | ~10 ms |
| Semantic cache hit | ~30 ms |
| Model call | ~1.4 s |

## Getting Started

### Prerequisites

- Python 3.12
- Docker
- An [OpenRouter](https://openrouter.ai/) API key for hosted models
- [Ollama](https://ollama.com/) for local models (optional)

### 1. Install

```powershell
git clone https://github.com/kevinsangani988/NexusLLM.git
cd NexusLLM
python -m venv venv
.\venv\Scripts\Activate.ps1        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your-key-here
```

### 3. Start Redis Stack

```powershell
docker run -d --name redis-stack -p 127.0.0.1:6379:6379 redis/redis-stack:latest
```

### 4. (Optional) Start a local model

```powershell
ollama run qwen2.5:1.5b
```

### 5. Run the gateway

```powershell
uvicorn app.main:app --reload
```

The API is now at `http://127.0.0.1:8000`, with interactive docs at `/docs`. The first start downloads the embedding model.

<details>
<summary><b>Enable traces and metrics (Grafana Cloud)</b></summary>

<br>

**Traces.** Set these in the same shell before starting the app, using the values from your Grafana Cloud OpenTelemetry setup page:

```powershell
$env:OTEL_EXPORTER_OTLP_ENDPOINT = "<your OTLP endpoint>"
$env:OTEL_EXPORTER_OTLP_HEADERS  = "Authorization=Basic%20<base64 of instanceID:token>"
```

**Metrics.**

1. In `prometheus/prometheus.yml`, set your own `remote_write` URL and username.
2. Save a token with the `metrics:write` scope in `prometheus/grafana_token` (this file is git-ignored).
3. Start Prometheus:

```powershell
docker compose up -d prometheus
```

Prometheus is then available at `http://127.0.0.1:9090`.

</details>

## API Reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat` | Chat completion |
| `GET` | `/health` | Health check |
| `GET` | `/metrics/` | Prometheus metrics |

### Request

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"model": "local-small", "message": "What is a reverse proxy?", "temperature": 0.1}'
```

| Field | Default | Notes |
|---|---|---|
| `message` or `messages` | required | A single string, or a chat history |
| `model` | auto | A model alias or any LiteLLM model ID |
| `temperature` | `0.7` | Caching applies at **0.2 or lower** |
| `stream` | `false` | Server-Sent Events |

### Response

```json
{
  "request_id": "…",
  "model": "ollama_chat/qwen2.5:1.5b",
  "response": "A reverse proxy is…",
  "routing_strategy": "manual",
  "routing_reason": "Model specified in request",
  "fallback_used": false,
  "cache_type": "none",
  "cached": false,
  "choices": [{ "index": 0, "message": { "role": "assistant", "content": "A reverse proxy is…" } }],
  "usage": { "prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52 }
}
```

### Errors

| Status | Meaning |
|---|---|
| `422` | Invalid request |
| `429` | Gateway limit reached, or the provider is rate limiting |
| `502` | All model providers failed |

## Configuration

<details>
<summary><b>Automatic routing</b> (when no model is given)</summary>

<br>

| Prompt length | Model |
|---|---|
| Under 30 characters | `ollama_chat/qwen2.5:1.5b` |
| 30 to 100 characters | `openrouter/thinkingmachines/inkling-small` |
| Over 100 characters | `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` |

Length is applied to the `message` field.

</details>

<details>
<summary><b>Model aliases and fallbacks</b></summary>

<br>

| Alias | Model | Fallback |
|---|---|---|
| `local-small` | `ollama_chat/qwen2.5:1.5b` | `inkling-small` |
| `ernie` | `openrouter/baidu/ernie-5.5-flash-preview:free` | `inkling-small` |
| `openrouter` | `openrouter/nvidia/nemotron-3.5-super-vl:free` | `inkling-small` |

`inkling-small` itself falls back to the local model. Models without an entry have no fallback. Edit [`app/core/config.py`](app/core/config.py) to change this. Check provider pricing, because a fallback may be a paid model.

</details>

<details>
<summary><b>Caching and limits</b></summary>

<br>

| Setting | Value |
|---|---|
| Exact cache key | SHA-256 of prompt, model and temperature |
| Semantic embedding model | `all-MiniLM-L6-v2` |
| Semantic distance threshold | `0.12` |
| Cache lifetime | 1 hour |
| Request limit | 30 per minute |
| Token limit | 100,000 per minute |

Limits are currently shared by all callers. If Redis is unreachable, the rate limiter lets requests through.

</details>

## Testing

```powershell
pip install pytest pytest-asyncio
pytest
```

Redis must be running. Two older tests in `tests/test_chat.py` still use outdated mocks and are due for an update.

## Project Structure

```text
NexusLLM/
├── app/
│   ├── api/          # /v1/chat endpoint
│   ├── core/         # config, Redis, metrics, telemetry
│   ├── schemas/      # request and response models
│   ├── services/     # routing, caching, rate limiting, fallback
│   └── main.py
├── grafana/          # dashboards and data source provisioning
├── prometheus/       # scrape and remote-write config
├── tempo/            # local Tempo config
├── tests/
└── docker-compose.yml
```

## Roadmap

- [x] Unified gateway with streaming
- [x] Routing, exact and semantic caching, fallback
- [x] Distributed tracing with OpenTelemetry
- [x] Prometheus metrics and Grafana dashboards
- [ ] Alerting
- [ ] Provider call timeouts
- [ ] Per-client API keys and limits
- [ ] Consistent semantic cache keys after a fallback
- [ ] Shadow evaluation with Celery and DeepEval
- [ ] Docker image, Kubernetes and Helm
- [ ] CI/CD and load testing with Locust

## About

Built as a hands-on project for learning LLM infrastructure.
