import pytest

from start import get_port


def test_port_defaults_to_8000(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert get_port() == 8000


def test_port_uses_deployment_environment(monkeypatch):
    monkeypatch.setenv("PORT", "9123")
    assert get_port() == 9123


@pytest.mark.parametrize("value", ["invalid", "0", "65536"])
def test_port_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("PORT", value)
    with pytest.raises(RuntimeError, match="PORT"):
        get_port()
