import os
os.environ.setdefault("ADMIN_TOKEN", "secret")
from fastapi.testclient import TestClient
import app

def client():
    c = TestClient(app.app)
    c.cookies.set("session", app.auth.make_token("tester"))
    return c

def fake_db(sql, params=(), many=False):
    if "from budgets" in sql:
        return [{"dept": "Cloud", "amount": 3000}]
    if "from transactions" in sql:
        return [{"date": "2026-12-15", "dept": "Cloud", "amount": a, "note": ""} for a in [100] * 9 + [2000]]
    return []

def test_data(monkeypatch):
    monkeypatch.setattr(app, "db", fake_db)
    d = client().get("/data").json()
    assert d["rows"][0]["spent"] == 2900
    assert d["anomalies"][0]["amount"] == 2000

def test_import_needs_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client().post("/import", json={"csv": "x"}).status_code == 401
