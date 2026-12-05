from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "nexus_requests_total", "Chat requests", ["cache_type"]
)
LATENCY = Histogram(
    "nexus_request_duration_seconds", "Chat request duration"
)
