from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["gemini_key_set"], bool)
    # Secrets must never leak through the endpoint
    assert "api_key" not in str(body).lower()
