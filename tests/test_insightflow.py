import os, sqlite3
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "t.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE transactions (invoice TEXT, stock_code TEXT, description TEXT, quantity INTEGER, invoice_date TEXT, price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    rows = [(f"5{i}", "A", "HEART", 2, f"2011-{m:02d}-15 10:00:00", 10.0, 1, "United Kingdom", 20.0)
            for i, m in enumerate(range(1, 13))]
    rows.append(("C1", "A", "HEART", -1, "2011-01-16 10:00:00", 10.0, 1, "United Kingdom", -10.0))
    c.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", rows)
    c.commit(); c.close()
    os.environ["DATA_AGENT_DB"] = str(db)
    import importlib, app.main as m
    importlib.reload(m)
    return TestClient(m.app)

def test_ask_full_pipeline(client):
    r = client.post("/ask", json={"question": "2011年每月销售额趋势"})
    assert r.status_code == 200
    d = r.json()
    assert d["rows"] and d["chart"]["type"] == "line"
    assert [t["agent"] for t in d["trace"]] == ["planner","sql","sql_execute","analyst","verifier","visualizer","reporter"]
    assert all(c["pass"] for c in d["verification"])
    assert d["sources"][0]["table"] == "transactions"

def test_ask_reject_prediction(client):
    assert client.post("/ask", json={"question": "预测下个月销售额"}).status_code == 422

def test_session_followup(client):
    r1 = client.post("/ask", json={"question": "2011年总销售额是多少"})
    sid = r1.json()["session_id"]
    r2 = client.post("/ask", json={"question": "那订单数呢", "session_id": sid})
    assert r2.status_code in (200, 422)  # 继承逻辑不崩溃
    assert client.delete(f"/sessions/{sid}").json()["deleted"] is True

def test_quality_dictionary(client):
    q = client.get("/quality").json()
    assert q["rows_total"] == 13 and q["cancel_rows"] == 1
    assert "transactions" in client.get("/dictionary").json()["tables"]

def test_rag_endpoints(client):
    r = client.post("/rag/search", json={"query": "客单价怎么算"})
    assert r.status_code == 200
    assert client.get("/rag/stats").json()
    client.post("/rag/docs", json={"id": "x1", "title": "测试", "text": "复购率口径说明测试文档"})
    assert client.delete("/rag/docs/x1").json()["deleted"] is True

def test_query_guard(client):
    assert client.post("/query", json={"sql": "DELETE FROM transactions"}).status_code == 422
    assert client.post("/query", json={"sql": "SELECT COUNT(*) AS n FROM transactions"}).status_code == 200
