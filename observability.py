import contextvars
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from prometheus_client import Counter, Histogram


request_id_var = contextvars.ContextVar("request_id", default="-")
OPERATIONAL_PATHS = frozenset({"/health", "/ready", "/metrics"})

HTTP_REQUESTS = Counter(
    "router_http_requests_total",
    "HTTP requests handled by the router API.",
    ("method", "path", "status"),
)
HTTP_LATENCY = Histogram(
    "router_http_request_duration_seconds",
    "Router API request latency.",
    ("method", "path"),
)
ROUTED_REQUESTS = Counter(
    "router_model_routes_total",
    "Completed model-routing decisions.",
    ("category", "tier", "model", "fallback"),
)
MODEL_TOKENS = Counter(
    "router_model_tokens_total",
    "Model tokens reported by OpenRouter.",
    ("model", "type"),
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


def new_request_id(supplied: str | None = None) -> str:
    return supplied[:128] if supplied else str(uuid.uuid4())


def metric_path(path: str) -> str:
    return "/session/{session_id}" if path.startswith("/session/") else path


def should_observe_http_path(path: str) -> bool:
    """Return whether a path represents user-facing API traffic."""
    return path not in OPERATIONAL_PATHS


def observe_route(result: dict) -> None:
    model = str(result.get("model", "unknown"))
    ROUTED_REQUESTS.labels(
        category=str(result.get("category", "unknown")),
        tier=str(result.get("tier", "unknown")),
        model=model,
        fallback=str(bool(result.get("fallback_used", False))).lower(),
    ).inc()
    usage = result.get("usage") or {}
    for token_type in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(token_type, 0)
        if isinstance(value, (int, float)) and value > 0:
            MODEL_TOKENS.labels(model=model, type=token_type).inc(value)


class RequestTimer:
    def __init__(self):
        self.started = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.started
