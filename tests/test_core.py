import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chart import chart_spec
from app.conclusion import conclude
from app.main import app
from app.nl2sql import NlParseError, extract_sql, rule_nl2sql
from app.sql_guard import SqlRejected, run_query, validate_sql

DB = Path(__file__).resolve().parent.parent / "data" / "retail.db"


# ---------- SQL 安全校验 ----------
@pytest.mark.parametrize("sql", [
    "DELETE FROM transactions",
    "UPDATE transactions SET price = 0",
    "DROP TABLE transactions",
    "SELECT * FROM transactions; DROP TABLE transactions",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM users",
    "SELECT readfile('/etc/passwd') FROM transactions",
    "PRAGMA table_info(transactions)",
    "SELECT * FROM transactions -- comment",
    "INSERT INTO transactions VALUES (1)",
    "SELECT * FROM transactions UNION SELECT sql FROM sqlite_master",
    "SELECT revenue FROM transactions UNION SELECT revenue FROM transactions",
    "SELECT password FROM transactions",
    "SELECT unknown_col FROM transactions",
    "SELECT transactions.password FROM transactions",
    "WITH x AS (DELETE FROM transactions) SELECT * FROM x",
    "",
])
def test_reject(sql):
    with pytest.raises(SqlRejected):
        validate_sql(sql)


def test_limit_capped_and_added():
    assert validate_sql("SELECT country FROM transactions").endswith("LIMIT 500")
    assert "LIMIT 500" in validate_sql(
        "SELECT country FROM transactions LIMIT 99999")


def test_cte_and_subquery_allowed():
    sql = ("WITH m AS (SELECT country, SUM(revenue) AS r FROM transactions "
           "GROUP BY country) SELECT * FROM m ORDER BY r DESC LIMIT 5")
    assert validate_sql(sql)
    assert validate_sql(
        "SELECT * FROM (SELECT country FROM transactions) LIMIT 3")


def test_run_query_readonly(tmp_path):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE transactions (country TEXT, revenue REAL, "
                "quantity INTEGER, price REAL, invoice TEXT, "
                "invoice_date TEXT, customer_id INTEGER, description TEXT, "
                "stock_code TEXT)")
    con.execute("INSERT INTO transactions VALUES "
                "('France', 10, 1, 10, '1', '2011-01-01', 1, 'x', 'A')")
    con.commit(); con.close()
    out = run_query(db, "SELECT country, SUM(revenue) AS r FROM transactions "
                        "GROUP BY country")
    assert out["rows"] == [["France", 10.0]]
    with pytest.raises(SqlRejected):
        run_query(db, "DELETE FROM transactions")


# ---------- 规则 NL2SQL ----------
def test_rule_monthly_trend():
    sql, intent = rule_nl2sql("2011年每月销售额趋势")
    assert "strftime('%Y-%m'" in sql and "2011" in sql
    assert intent == {"metric": "销售额", "dimension": "月份", "limit": 100}


def test_rule_top_country():
    sql, intent = rule_nl2sql("销售额最高的10个国家")
    assert "GROUP BY country" in sql and "LIMIT 10" in sql


def test_rule_total_and_country_filter():
    sql, _ = rule_nl2sql("英国2011年总销售额是多少")
    assert "country = 'United Kingdom'" in sql and "GROUP BY" not in sql


def test_rule_unknown_metric():
    with pytest.raises(NlParseError):
        rule_nl2sql("今天天气怎么样")


def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1 FROM transactions\n```") == \
        "SELECT 1 FROM transactions"
    assert extract_sql("好的: SELECT country FROM transactions;") == \
        "SELECT country FROM transactions"


# ---------- 图表规格 ----------
def test_chart_spec():
    assert chart_spec(["revenue"], [[123.4]])["type"] == "kpi"
    assert chart_spec(["month", "revenue"],
                      [["2011-01", 1], ["2011-02", 2]])["type"] == "line"
    assert chart_spec(["country", "revenue"],
                      [["France", 1]])["type"] == "bar"


# ---------- API (真实库) ----------
@pytest.mark.skipif(not DB.exists(), reason="retail.db 未构建")
def test_api():
    client = TestClient(app)
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["rows"] > 1_000_000
    r = client.post("/ask", json={"question": "销售额最高的5个国家"})
    assert r.status_code == 200
    d = r.json()
    assert d["rows"][0][0] == "United Kingdom"
    assert d["chart"]["type"] == "bar"
    assert "United Kingdom" in d["conclusion"]
    r = client.post("/query", json={"sql": "DROP TABLE transactions"})
    assert r.status_code == 422
    r = client.post("/ask", json={"question": "讲个笑话"})
    assert r.status_code == 422


# ---------- 扩展意图与结论 ----------
def test_rule_share_yoy_repurchase_sql_passes_guard():
    for q in ("各国家销售额占比", "2011年每月销售额同比", "每月销售额环比",
              "复购客户占比是多少", "2010年和2011年销售额对比",
              "英国和法国销售额对比", "星期几销售额最高", "各季度销售额"):
        sql, _ = rule_nl2sql(q)
        assert validate_sql(sql)  # 生成 SQL 必须过同一套安全校验


def test_rule_rejects_forecast_and_causal():
    for q in ("预测下个月销售额", "为什么2011年12月销售额下降"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)


def test_conclusion():
    assert "£1,234.50" in conclude(["revenue"], [[1234.5]],
                                    {"metric": "销售额"})
    text = conclude(["month", "revenue"],
                    [["2011-01", 100.0], ["2011-02", 300.0]],
                    {"metric": "销售额"})
    assert "峰值在 2011-02" in text and "上升 200.0%" in text
    text = conclude(["country", "revenue"],
                    [["United Kingdom", 90.0], ["France", 10.0]],
                    {"metric": "销售额"})
    assert "United Kingdom" in text and "90.0%" in text
    assert "无结果" in conclude(["revenue"], [])
