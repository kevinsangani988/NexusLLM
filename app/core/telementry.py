import os
import uuid
from fastapi import FastAPI, Request
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

def setup_telementry(app: FastAPI) :
    service_name = os.getenv("SERVICE_NAME" , "NexusLLM-fastapi")
    otlp_endpoint = os.getenv("EXPORTER_OTLP_ENDPOINT", "http://localhost:14317")

    resource = Resource.create({"service.name" : service_name})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    FastAPIInstrumentor.instrument_app(app)

    @app.middleware("http")
    async def trace_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id

        span = trace.get_current_span()
        trace_id_hex = "none"
        if span and span.get_span_context().is_valid:
            trace_id_hex = format(span.get_span_context().trace_id, "032x")
            span.set_attribute("nexus.request_id", request_id)
            span.set_attribute("nexus.trace_id", trace_id_hex)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id_hex
        return response

    return trace.get_tracer("nexusllm.gateway")