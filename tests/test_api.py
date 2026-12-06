from fastapi.testclient import TestClient
from tracemark.api import create_app


def test_api_health_and_model_unconfigured():
    client = TestClient(create_app())
    assert client.get("/v1/health").json() == {"status": "ok"}
    model = client.get("/v1/model")
    assert model.status_code == 200
    assert model.json()["loaded"] is False
