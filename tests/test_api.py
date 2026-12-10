"""FastAPI endpoints (TestClient against the temporary test database)."""
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client(ctx):
    from api.main import app

    return TestClient(app)


@pytest.mark.parametrize("path", ["/health", "/kpis", "/skus", "/backtest/summary", "/inventory/policy",
                                  "/replenishment", "/suppliers", "/assistant/status", "/approvals", "/data-quality"])
def test_get_endpoints(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text
    assert r.json() is not None


def test_sku_and_forecast(client, ctx):
    sku = ctx.selection["sku_id"].iloc[0]
    assert client.get(f"/skus/{sku}").status_code == 200
    r = client.get(f"/forecast/{sku}", params={"horizon": 14})
    assert r.status_code == 200
    body = r.json()
    assert body  # forecast payload returned
    assert "SKU" in str(body)


def test_input_validation(client):
    assert client.get("/skus/SKU-99999").status_code == 404
    assert client.get("/forecast/SKU-10000", params={"horizon": 13}).status_code == 422
    assert client.post("/scenarios/run", json={"demand_change_pct": 10_000}).status_code == 422
    assert client.post("/approvals/999999/decision", json={"approve": True, "decided_by": "Test Planner"}).status_code == 404
    assert client.post("/approvals/1/decision", json={"approve": True, "decided_by": "x"}).status_code == 422


def test_scenario_and_assistant(client):
    r = client.post("/scenarios/run", json={"demand_change_pct": 20})
    assert r.status_code == 200
    r = client.post("/assistant/ask", json={"question": "Which products have excessive inventory?"})
    assert r.status_code == 200 and r.json()["mode"] == "fallback"


def test_upload_validation(client):
    csv = b"sku_id,product_name\nSKU-1,Widget\n"
    r = client.post("/data/validate/products", files={"file": ("p.csv", csv, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["fatal"] is True
    assert client.post("/data/validate/not_a_table", files={"file": ("p.csv", csv, "text/csv")}).status_code in (400, 404, 422)
