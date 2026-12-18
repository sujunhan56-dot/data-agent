"""CSV 数据集 + 报告导出接口集成测试（TestClient，临时小库）。"""
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.main as main

CSV = "城市,销售额,订单数\n北京,100.5,10\n上海,200,20\n北京,50,5\n"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE transactions (invoice TEXT, stock_code TEXT, "
        "description TEXT, quantity INTEGER, invoice_date TEXT, price REAL, "
        "customer_id INTEGER, country TEXT, revenue REAL)")
    con.executemany(
        "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)",
        [("1", "S", "x", 1, "2011-01-01 10:00:00", 10.0, 1,
          "United Kingdom", 10.0),
         ("2", "S", "x", 2, "2011-02-01 10:00:00", 10.0, 2,
          "France", 20.0)])
    con.commit()
    con.close()
    monkeypatch.setattr(main, "DB_PATH", db)
    monkeypatch.delenv("INSIGHTFLOW_API_KEY", raising=False)
    from app.datasets import DatasetStore
    main.app.state.dataset_store = DatasetStore()
    return TestClient(main.app)


def test_dataset_upload_profile_aggregate_delete(client):
    r = client.post("/datasets", json={"name": "销售.csv", "csv_text": CSV})
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["row_count"] == 3 and meta["column_count"] == 3
    ds_id = meta["id"]

    got = client.get(f"/datasets/{ds_id}").json()
    assert got["preview"][0]["城市"] == "北京"
    assert got["profile"]["销售额"]["mean"] == pytest.approx(116.833, abs=0.01)

    agg = client.post(f"/datasets/{ds_id}/aggregate", json={
        "group_by": "城市", "metric": "销售额", "agg": "sum"})
    assert agg.status_code == 200, agg.text
    rows = {r["城市"]: r["sum_销售额"] for r in agg.json()["rows"]}
    assert rows["北京"] == pytest.approx(150.5)

    bad = client.post(f"/datasets/{ds_id}/aggregate", json={
        "group_by": "城市; DROP TABLE x", "agg": "count"})
    assert bad.status_code == 422

    assert client.delete(f"/datasets/{ds_id}").json() == {"deleted": True}
    assert client.get(f"/datasets/{ds_id}").status_code == 404


def test_dataset_rejects_garbage(client):
    r = client.post("/datasets", json={"name": "x", "csv_text": ""})
    assert r.status_code == 422


def test_report_export_formats(client):
    for fmt, needle in [("md", "## 结论"), ("html", "<html"),
                        ("csv", "month")]:
        r = client.post("/report/export", json={
            "question": "2011年每月销售额趋势", "format": fmt})
        assert r.status_code == 200, r.text
        assert needle in r.text
        assert "attachment" in r.headers["content-disposition"]
    bad = client.post("/report/export", json={
        "question": "2011年每月销售额趋势", "format": "pdf"})
    assert bad.status_code == 422
