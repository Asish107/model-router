import json
import logging

from fastapi.testclient import TestClient

from app import app, client
from observability import JsonFormatter, metric_path


test_client = TestClient(app)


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
