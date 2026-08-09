from fastapi.testclient import TestClient

from app import app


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
