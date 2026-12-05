import uuid
import time
import litellm
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
import json
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm_service import _chat_completions, stream_response
from app.logger import logger
from app.services.router import select_model
from app.core.redis import get_redis
from redis.asyncio import Redis
from app.services.cache import build_cache_key, cache_response, get_cached_response
from app.services.rate_limit import (
    check_rpm_limit,
    check_tpm_limit,
    record_tpm_usage,
)
from app.services.semantic_cache import lookup_semantic_cache, store_semantic_cache
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from app.core.config import settings
from app.core.metrics import REQUESTS

router = APIRouter()
tracer = trace.get_tracer("nexusllm.chat")

async def chat(
    model: str | None,
    message: str,
    routing_strategy: str = "auto",
    temperature: float = 0.7,
    stream: bool = False,
    use_cache: bool = False,
    x_api_key: str = "kevin",
    redis: Redis = Depends(get_redis),
):
    reason = "manual"
    if routing_strategy == "auto":
        model_info = select_model(message)
        model = model_info["model"]
        reason = model_info["reason"]

    request = ChatRequest(
        model=model,
        messages=[{"role": "user", "content": message}],
        routing_strategy=routing_strategy,
        reason=reason if routing_strategy == "auto" else "manual",
        temperature=temperature,
        stream=stream,
    )

    cache_key = None
    if stream and use_cache and redis is not None:
        cache_key = await build_cache_key(message, request.model or "", temperature)

    result = await _chat_completions(
        request,
        redis=redis,
        cache_key=cache_key,
        x_api_key="kevin",
    )

    fallback_used = (
        result.get("_fallback_used", False)
        if isinstance(result, dict)
        else getattr(result, "_fallback_used", False)
    )
    attempted_model = (
        result.get("_attempted_model", request.model)
        if isinstance(result, dict)
        else getattr(result, "_attempted_model", request.model)
    )
    return result, request.model, reason, request.routing_strategy, fallback_used, attempted_model


async def resolve_route(requested_model: str, messages: list[dict]):
    fallback_val = settings.fallback_registry.get(requested_model)
    if isinstance(fallback_val, str):
        fallbacks = [fallback_val]
    elif isinstance(fallback_val, list):
        fallbacks = fallback_val
    else:
        fallbacks = []
    return requested_model, fallbacks


async def set_cached_completion(redis: Redis | None, cache_key: str | None, text: str, model: str | None = None, messages: list[dict] | None = None):
    if redis is not None and cache_key is not None and text:
        await cache_response(redis, cache_key, text)
    if model and messages and text:
        await store_semantic_cache(model, messages, text)

def build_chat_response(
    *,
    request_id: str,
    model: str,
    text: str,
    routing_strategy: str,
    routing_reason: str,
    fallback_used: bool = False,
    cache_type: str = "none",
    usage=None,
) -> ChatResponse:
    """Build the single response shape used by every non-streaming reply."""
    token_counts = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        token_counts[name] = value or 0

    return ChatResponse(
        request_id=request_id,
        model=model,
        response=text,
        routing_strategy=routing_strategy,
        routing_reason=routing_reason,
        fallback_used=fallback_used,
        cache_type=cache_type,
        cached=cache_type != "none",
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}}],
        usage=token_counts,
    )


@router.post("/v1/chat")
async def chat_endpoint(request: ChatRequest, redis: Redis = Depends(get_redis)):
    request_id = str(uuid.uuid4())
    root_span = trace.get_current_span()

    temperature = request.temperature
    use_cache = temperature <= 0.2
    requested_model = request.model

    messages = (
        [{"role": "user", "content": request.message}]
        if request.message is not None
        else [message.model_dump() for message in request.messages]
    )

    if redis is not None:
        await check_rpm_limit(redis, "kevin")
        await check_tpm_limit(redis, "kevin")

    if requested_model:
        resolved_model = settings.model_registry.get(requested_model, requested_model)
        routing_strategy = "manual"
        reason = request.reason or "Model specified in request"
    else:
        model_info = select_model(request.message or "")
        resolved_model = model_info["model"]
        routing_strategy = "auto"
        reason = model_info["reason"]

    with tracer.start_as_current_span("model_router") as router_span:
        selected_model, fallbacks = await resolve_route(resolved_model, messages)
        router_span.set_attribute("llm.requested_model", requested_model or "auto")
        router_span.set_attribute("llm.selected_model", selected_model)
        if root_span and root_span.is_recording():
            root_span.set_attribute("llm.selected_model", selected_model)

    resolved_model = selected_model
    request.model = resolved_model

    cache_messages = messages
    cache_prompt = next(
        (
            message["content"]
            for message in reversed(cache_messages)
            if message.get("role") == "user"
            and isinstance(message.get("content"), str)
        ),
        None,
    )
    cache_input = (
        request.message
        if request.message is not None
        else json.dumps(cache_messages, sort_keys=True)
    )
    cache_key = (
        await build_cache_key(cache_input, resolved_model, temperature)
        if use_cache and cache_prompt
        else None
    )
    cache_type = "none"
    cached_response = None

    with tracer.start_as_current_span("redis_cache_check") as cache_span:
        cache_span.set_attribute("cache.enabled", use_cache)

        if use_cache and redis is not None and cache_key is not None:
            cached_response = await get_cached_response(redis, cache_key)
            if cached_response is not None:
                cache_type = "exact"
            else:
                cached_response = await lookup_semantic_cache(resolved_model, cache_messages)
                if cached_response is not None:
                    cache_type = "semantic"

        cache_hit = cached_response is not None
        cache_span.set_attribute("cache.hit", cache_hit)
        cache_span.set_attribute("cache.type", cache_type)
        if root_span and root_span.is_recording():
            root_span.set_attribute("cache.hit", cache_hit)

    REQUESTS.labels(cache_type=cache_type).inc()

    if cached_response is not None:
        logger.info(f"Cache hit for request_id: {request_id}, model: {resolved_model}")

        if not request.stream:
            return build_chat_response(
                request_id=request_id,
                model=resolved_model,
                text=cached_response,
                routing_strategy=routing_strategy,
                routing_reason=reason,
                cache_type=cache_type,
            )

        async def cached_sse():
            yield f"data: {json.dumps({'choices': [{'delta': {'content': cached_response}}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            cached_sse(),
            media_type="text/event-stream",
            headers={"X-Cache-Type": cache_type},
        )

    

    fallbacks = [fallbacks] if isinstance(fallbacks, str) else (fallbacks or [])
    candidate_models = [selected_model] + fallbacks

    with tracer.start_as_current_span("litellm_provider_call") as provider_span:
        provider_start = time.perf_counter()
        last_err = None

        for idx, candidate in enumerate(candidate_models):
            fallback_used = idx > 0
            try:
                provider_span.set_attribute("llm.provider_model", candidate)
                provider_span.set_attribute("llm.fallback_used", fallback_used)
                if root_span and root_span.is_recording():
                    root_span.set_attribute("llm.fallback_used", fallback_used)

                if request.stream:
                    resp = await litellm.acompletion(
                        model=candidate,
                        messages=messages,
                        temperature=temperature,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                    provider_span.set_attribute(
                        "llm.provider_duration_ms",
                        round((time.perf_counter() - provider_start) * 1000, 2),
                    )
                    provider_span.set_status(Status(StatusCode.OK))
                    return StreamingResponse(
                        stream_response(
                            model=candidate,
                            messages=messages,
                            temperature=temperature,
                            redis=redis,
                            cache_key=cache_key,
                            cache_model=candidate,
                            response_stream=resp,
                            fallback_used=fallback_used,
                            attempted_model=candidate,
                        ),
                        media_type="text/event-stream",
                        headers={
                            "X-Cache-Type": cache_type,
                            "X-Fallback-Used": str(fallback_used).lower(),
                            "X-Attempted-Model": candidate,
                        },
                    )

                resp = await litellm.acompletion(
                    model=candidate,
                    messages=messages,
                    temperature=temperature,
                )
                provider_span.set_attribute(
                    "llm.provider_duration_ms",
                    round((time.perf_counter() - provider_start) * 1000, 2),
                )
                provider_span.set_status(Status(StatusCode.OK))

                text = resp.choices[0].message.content if hasattr(resp, "choices") else (resp.get("choices", [{}])[0].get("message", {}).get("content", "") if isinstance(resp, dict) else str(resp))
                if temperature <= 0.2 and text:
                    await set_cached_completion(redis, cache_key, text, model=candidate, messages=messages)

                usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
                total_tokens = (
                    usage.get("total_tokens") if isinstance(usage, dict) else getattr(usage, "total_tokens", None)
                )
                if redis is not None and total_tokens:
                    try:
                        await record_tpm_usage(redis, "kevin", total_tokens)
                    except Exception:
                        # The model already answered: a bookkeeping error must not trigger a fallback.
                        logger.warning(f"Could not record token usage for request_id: {request_id}", exc_info=True)
                return build_chat_response(
                    request_id=request_id,
                    model=candidate,
                    text=text or "",
                    routing_strategy=routing_strategy,
                    routing_reason=reason,
                    fallback_used=fallback_used,
                    cache_type=cache_type,
                    usage=usage,
                )

            except Exception as exc:
                last_err = exc
                provider_span.record_exception(exc)

        provider_span.set_attribute(
            "llm.provider_duration_ms",
            round((time.perf_counter() - provider_start) * 1000, 2),
        )
        provider_span.set_status(Status(StatusCode.ERROR, str(last_err)))
        if root_span and root_span.is_recording():
            root_span.set_status(Status(StatusCode.ERROR, "All LLM providers failed"))
        # A provider failure is an upstream problem, not a crash in the gateway.
        status_code = 429 if isinstance(last_err, litellm.RateLimitError) else 502
        raise HTTPException(
            status_code=status_code,
            detail=f"All model providers failed: {type(last_err).__name__}",
        ) from last_err