import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


def _png_bytes(size: int = 64) -> bytes:
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body
    assert "threshold_set" in body


def test_detect_rejects_non_image(client):
    resp = client.post(
        "/detect",
        files={"file": ("data.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_detect_without_model_returns_503_or_200(client):
    # Without a trained checkpoint the server returns 503; with one it returns 200.
    # Either is acceptable depending on the environment running the tests.
    resp = client.post(
        "/detect",
        files={"file": ("test.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code in (200, 503)
