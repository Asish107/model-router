import json
import logging

import app as app_module
from fastapi.testclient import TestClient

from app import app, client
from observability import JsonFormatter, metric_path, should_observe_http_path


test_client = TestClient(app)


class RecordingMetric:
    def __init__(self):
        self.labels_calls = []

    def labels(self, *labels):
        self.labels_calls.append(labels)
        return self

    def inc(self):
        return None

    def observe(self, _value):
        return None


def test_request_id_is_generated_and_returned():
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.headers["x-request-id"]


def test_supplied_request_id_is_propagated():
    response = test_client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.headers["x-request-id"] == "trace-123"


def test_metrics_require_service_token_when_configured(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")
    assert test_client.get("/metrics").status_code == 401

    response = test_client.get(
        "/metrics", headers={"Authorization": "Bearer test-secret"}
    )
    assert response.status_code == 200
    assert "router_http_requests_total" in response.text


def test_readiness_requires_model_client(monkeypatch):
    monkeypatch.setattr(client, "is_available", lambda: False)
    assert test_client.get("/ready").status_code == 503


def test_session_metric_path_has_bounded_cardinality():
    assert metric_path("/session/private-session-id") == "/session/{session_id}"


def test_operational_paths_are_excluded_from_http_traffic_metrics():
    for path in ("/health", "/ready", "/metrics"):
        assert not should_observe_http_path(path)
    assert should_observe_http_path("/route")
    assert should_observe_http_path("/upload_route")


def test_middleware_does_not_count_operational_requests(monkeypatch):
    requests = RecordingMetric()
    latency = RecordingMetric()
    monkeypatch.setattr(app_module, "HTTP_REQUESTS", requests)
    monkeypatch.setattr(app_module, "HTTP_LATENCY", latency)

    assert test_client.get("/health").status_code == 200
    assert test_client.get("/not-an-operational-path").status_code == 404

    assert requests.labels_calls == [("GET", "/not-an-operational-path", "404")]
    assert latency.labels_calls == [("GET", "/not-an-operational-path")]


def test_json_formatter_contains_metadata_not_arguments():
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request completed",
        args=(),
        exc_info=None,
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "request completed"
    assert set(payload) >= {"timestamp", "level", "logger", "request_id"}
