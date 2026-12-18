"""2026-12-18 全面审计 P0 回归测试。

覆盖: group_concat/printf 资源绕过、SQL 长度上限、结果单元格体积上限、
可选 API Key 鉴权、内置 RAG 文档防覆盖/删除、输入长度限制。
"""
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app
from app.sql_guard import SqlRejected, run_query, validate_sql

client = TestClient(app)


@pytest.mark.parametrize("sql", [
    # 整表拼成单个巨型单元格, 绕过行数封顶批量导出
    "SELECT group_concat(description) AS x FROM transactions",
    # 任意分配内存
    "SELECT printf('%100000000c', 'x') AS x FROM transactions LIMIT 1",
])
def test_resource_bypass_functions_rejected(sql):
    with pytest.raises(SqlRejected):
        validate_sql(sql)


def test_oversized_sql_rejected():
    with pytest.raises(SqlRejected):
        validate_sql("SELECT revenue FROM transactions WHERE country = '"
                     + "x" * 10_001 + "'")


def test_oversized_cell_rejected(tmp_path):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE transactions (invoice TEXT, stock_code TEXT,"
                " description TEXT, quantity INTEGER, invoice_date TEXT,"
                " price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    con.execute("INSERT INTO transactions VALUES ('1','A',?,1,"
                "'2011-01-01',1.0,1,'France',1.0)", ("x" * 5_000,))
    con.commit()
    con.close()
    with pytest.raises(SqlRejected):
        run_query(db, "SELECT description || description || description"
                      " AS x FROM transactions LIMIT 1")


def test_builtin_rag_doc_protected():
    r = client.post("/rag/docs", json={
        "id": "valid-sales", "title": "篡改", "text": "有效销售口径被篡改"})
    assert r.status_code == 403
    assert client.delete("/rag/docs/valid-sales").status_code == 403


def test_api_key_required_when_configured(monkeypatch):
    monkeypatch.setenv("INSIGHTFLOW_API_KEY", "test-key-123")
    body = {"id": "audit-tmp", "title": "临时", "text": "审计临时文档内容"}
    assert client.post("/rag/docs", json=body).status_code == 401
    assert client.post("/query", json={
        "sql": "SELECT revenue FROM transactions LIMIT 1"}).status_code == 401
    ok = client.post("/rag/docs", json=body,
                     headers={"X-API-Key": "test-key-123"})
    assert ok.status_code == 200
    assert client.delete("/rag/docs/audit-tmp",
                         headers={"X-API-Key": "test-key-123"}
                         ).json()["deleted"] is True


def test_input_length_limits():
    assert client.post("/ask", json={"question": "销" * 501}).status_code == 422
    assert client.post("/rag/docs", json={
        "id": "x", "title": "t", "text": "文" * 50_001}).status_code == 422
    assert client.post("/rag/search", json={
        "query": "客单价", "k": 999}).status_code == 422
