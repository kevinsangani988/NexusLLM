from fastapi import FastAPI, Request
from app.api.chat import router as chat_router
from time import time
from app.logger import logger
from app.core.redis import lifespan
from app.core.telementry import setup_telementry
from prometheus_client import make_asgi_app
from app.core.metrics import LATENCY, RESPONSES

app = FastAPI(lifespan=lifespan)

app.include_router(chat_router)
app.mount("/metrics", make_asgi_app())

@app.middleware("http")
async def log_latency(request: Request, call_next):
    start_time = time()
    status = 500  # stays 500 if the request raises
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        process_time = time() - start_time
        # Covers cache hits and failures. For streams, this is time until the response starts.
        if request.url.path == "/v1/chat":
            LATENCY.observe(process_time)
            RESPONSES.labels(status=str(status)).inc()
    logger.info(f"Request: {request.method} {request.url.path} completed in {process_time:.4f} seconds")
    return response

@app.get("/")
def health_check():
    return {"status": "ok"}

@app.get("/health")
def health():
    return {"status": "healthy"}


setup_telementry(app)
