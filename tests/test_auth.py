from fastapi.testclient import TestClient

from tracemark.api import create_app
from tracemark.core.config import Settings


def test_bearer_api_key_enforcement(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
        api_key="tm_test_secret_123",
    )
    client = TestClient(create_app(settings))

    # Public liveness/model endpoints remain accessible
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/model").status_code == 200

    # Protected endpoints reject missing or wrong Bearer token
    assert client.get("/v1/issuers").status_code == 401
    assert client.get("/v1/issuers", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Valid Bearer token succeeds
    res = client.get("/v1/issuers", headers={"Authorization": "Bearer tm_test_secret_123"})
    assert res.status_code == 200
    assert res.json() == []


def test_rate_limiter_enforces_429(tmp_path):
    settings = Settings(
        watermark_engine="dsp",
        storage_root=str(tmp_path / "objects"),
        database_path=str(tmp_path / "tracemark.db"),
        rate_limit_per_minute=2,
    )
    client = TestClient(create_app(settings))
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/health").status_code == 200
    limited = client.get("/v1/health")
    assert limited.status_code == 429
    assert limited.headers.get("retry-after") == "60"
