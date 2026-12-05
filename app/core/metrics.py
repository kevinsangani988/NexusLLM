from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "nexus_requests_total", "Chat requests", ["cache_type"]
)
RESPONSES = Counter(
    "nexus_responses_total", "Chat responses by HTTP status", ["status"]
)
# Create the common series at startup so graphs begin at zero.
for _cache_type in ("none", "exact", "semantic"):
    REQUESTS.labels(cache_type=_cache_type)
for _status in ("200", "429", "502"):
    RESPONSES.labels(status=_status)
LATENCY = Histogram(
    "nexus_request_duration_seconds",
    "Chat request duration",
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
)
