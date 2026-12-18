"""RAG 接入 /ask + 限流/并发闸回归测试（2026-12-18 新增）。"""
import os
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from app.ratelimit import RateLimiter


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "t.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE transactions (invoice TEXT, stock_code TEXT, "
              "description TEXT, quantity INTEGER, invoice_date TEXT, "
              "price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    rows = [(f"5{i}", "A", "HEART", 2, f"2011-{m:02d}-15 10:00:00",
             10.0, 1, "United Kingdom", 20.0)
            for i, m in enumerate(range(1, 13))]
    c.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", rows)
    c.commit()
    c.close()
    os.environ["DATA_AGENT_DB"] = str(db)
    import importlib

    import app.main as m
    importlib.reload(m)
    return TestClient(m.app), m, db


def test_ask_carries_rag_citations(client):
    tc, _, _ = client
    d = tc.post("/ask", json={"question": "2011年客单价是多少"}).json()
    ids = [c["doc_id"] for c in d["citations"]]
    assert "avg-order-value" in ids
    assert d["knowledge_refused"] is False
    assert "口径依据" in d["conclusion"]
    assert "[avg-order-value]" in d["conclusion"]
    assert "knowledge" in [t["agent"] for t in d["trace"]]
    assert any(s.get("doc_id") == "avg-order-value" for s in d["sources"])
    # 引用必须带原文 chunk，可追溯而非只有标题
    hit = next(c for c in d["citations"] if c["doc_id"] == "avg-order-value")
    assert "客单价" in hit["chunk"] and hit["chunk_id"].startswith("avg-order-value#")


def test_user_doc_visible_to_ask(client):
    """经 /rag/docs 新增的口径文档，/ask 必须能引到（同一知识库实例）。"""
    tc, _, _ = client
    tc.post("/rag/docs", json={
        "id": "custom-sales-note", "title": "总销售额说明",
        "text": "总销售额说明：总销售额按有效销售口径汇总，"
                "总销售额是经营分析的核心指标，总销售额引用时注明英镑。"})
    try:
        d = tc.post("/ask", json={"question": "2011年总销售额是多少"}).json()
        assert "custom-sales-note" in [c["doc_id"] for c in d["citations"]]
    finally:
        tc.delete("/rag/docs/custom-sales-note")


def test_knowledge_disabled_refuses_not_fabricates(client):
    _, _, db = client
    from app.agents import InsightFlow
    d = InsightFlow(db, kb=False).ask("2011年总销售额是多少")
    assert d["citations"] == [] and d["knowledge_refused"] is True
    assert "口径依据" not in d["conclusion"]


def test_rate_limiter_sliding_window():
    now = [1000.0]
    rl = RateLimiter(limit=2, window_seconds=60, clock=lambda: now[0])
    assert rl.allow("1.1.1.1")[0] is True
    assert rl.allow("1.1.1.1")[0] is True
    ok, retry = rl.allow("1.1.1.1")
    assert ok is False and 0 < retry <= 60
    assert rl.allow("2.2.2.2")[0] is True  # 按 key 隔离
    now[0] += 61  # 窗口滑过后恢复
    assert rl.allow("1.1.1.1")[0] is True


def test_rate_limiter_disabled():
    rl = RateLimiter(limit=0)
    assert all(rl.allow("x")[0] for _ in range(100))


def test_api_rate_limit_429_and_health_exempt(client):
    tc, m, _ = client
    old = m.app.state.rate_limiter
    m.app.state.rate_limiter = RateLimiter(limit=2, window_seconds=60)
    try:
        assert tc.post("/rag/search", json={"query": "客单价"}).status_code == 200
        assert tc.post("/rag/search", json={"query": "客单价"}).status_code == 200
        r = tc.post("/rag/search", json={"query": "客单价"})
        assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
        assert tc.get("/health").status_code == 200  # 健康检查不限流
    finally:
        m.app.state.rate_limiter = old


def test_query_concurrency_gate_503(client):
    tc, m, _ = client
    old_sem, old_wait = m.app.state.query_semaphore, m.app.state.query_wait_seconds
    sem = threading.BoundedSemaphore(1)
    sem.acquire()  # 占满唯一并发位
    m.app.state.query_semaphore, m.app.state.query_wait_seconds = sem, 0.1
    try:
        r = tc.post("/query", json={"sql": "SELECT COUNT(*) AS n FROM transactions"})
        assert r.status_code == 503
    finally:
        sem.release()
        m.app.state.query_semaphore = old_sem
        m.app.state.query_wait_seconds = old_wait
    # 释放后恢复可用
    r = tc.post("/query", json={"sql": "SELECT COUNT(*) AS n FROM transactions"})
    assert r.status_code == 200


def test_future_prediction_rejected(client):
    """留出评测首跑缺陷回归：「明年会涨吗」不得返回历史数冒充预测。"""
    tc, _, _ = client
    assert tc.post("/ask", json={"question": "明年销售额会涨吗"}).status_code == 422
    assert tc.post("/ask", json={"question": "后年订单数是多少"}).status_code == 422
