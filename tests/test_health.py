from fastapi.testclient import TestClient

from app.main import app


def test_health_returns_ok():
    with TestClient(app) as client:  # "with" also runs the startup/shutdown (lifespan) code
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app"] == "Drishti AI"


def test_docs_page_available():
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
