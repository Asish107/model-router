import pytest
from fastapi.testclient import TestClient

import config
from app import app, validate_production_settings


client = TestClient(app)


def test_health_is_public_and_reports_auth(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["service_auth_configured"] is True


def test_route_rejects_missing_service_token(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")

    response = client.post("/route", json={"prompt": "hello"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_route_accepts_valid_service_token(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")

    response = client.post(
        "/route",
        json={"prompt": ""},
        headers={"Authorization": "Bearer test-secret"},
    )

    # Authentication passed; request validation then rejects the empty prompt.
    assert response.status_code == 400


def test_route_rejects_oversized_prompt(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")
    monkeypatch.setattr("config.MAX_PROMPT_CHARS", 5)

    response = client.post(
        "/route",
        json={"prompt": "too long"},
        headers={"Authorization": "Bearer test-secret"},
    )

    assert response.status_code == 413


def test_production_rejects_requests_when_service_token_is_missing(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.delenv("ROUTER_SERVICE_TOKEN", raising=False)

    response = client.post("/route", json={"prompt": "hello"})

    assert response.status_code == 503


def test_production_startup_fails_when_service_token_is_missing(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.delenv("ROUTER_SERVICE_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="ROUTER_SERVICE_TOKEN"):
        validate_production_settings()


def test_production_settings_accept_configured_service_token(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")

    validate_production_settings()


def test_upload_rejects_file_over_byte_limit(monkeypatch):
    monkeypatch.setenv("ROUTER_SERVICE_TOKEN", "test-secret")
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 5)

    response = client.post(
        "/upload_route",
        files={"file": ("large.txt", b"123456", "text/plain")},
        headers={"Authorization": "Bearer test-secret"},
    )

    assert response.status_code == 413
