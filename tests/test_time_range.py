"""时间过滤区间谓词 (P1-2): 语义等价 + 索引可用。

旧写法 strftime('%Y', invoice_date) = '2011' 对列套函数, 用不上索引
全扫有效销售行。现改为 invoice_date 半开区间 + 月份表达式区间双谓词。
本文件锁三件事: 生成形态、与旧写法的结果等价 (含边界时刻)、
重建库的 idx_valid_month 能被月度查询走 SEARCH。
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nl2sql import _time_filter, rule_nl2sql
from app.sql_guard import validate_sql

ROOT = Path(__file__).resolve().parent.parent


def test_filter_shapes():
    june = _time_filter("2011年6月订单数")
    assert "invoice_date >= '2011-06-01'" in june
    assert "invoice_date < '2011-07-01'" in june
    assert "strftime('%Y-%m', invoice_date) >= '2011-06'" in june
    dec = _time_filter("2011年12月销售额")  # 12 月跨年进位
    assert "invoice_date < '2012-01-01'" in dec
    assert "strftime('%Y-%m', invoice_date) < '2012-01'" in dec
    half1 = _time_filter("2011年上半年销售额")
    assert "'2011-01-01'" in half1 and "'2011-07-01'" in half1
    half2 = _time_filter("2011年下半年销售额")
    assert "'2011-07-01'" in half2 and "'2012-01-01'" in half2
    year = _time_filter("2011年总销售额")
    assert "'2011-01-01'" in year and "'2012-01-01'" in year
    # 连续多年合并单区间; 不连续只给日期区间 OR
    cont = _time_filter("2010年和2011年销售额对比")
    assert "'2010-01-01'" in cont and "'2012-01-01'" in cont
    assert " OR " not in cont
    gap = _time_filter("2009年和2011年销售额对比")
    assert " OR " in gap and "strftime" not in gap
    # 非法月份保持旧语义 (等值匹配不到行), 不生成错误区间
    assert _time_filter("2011年13月销售额") == \
        "strftime('%Y-%m', invoice_date) = '2011-13'"
    assert _time_filter("销售额最高的国家") is None


def _boundary_db():
    """跨年/跨月/半年边界时刻各一行有效销售, revenue 用序号区分。"""
    con = sqlite3.connect(":memory:")
    con.execute(
        "CREATE TABLE transactions (invoice TEXT, stock_code TEXT, "
        "description TEXT, quantity INTEGER, invoice_date TEXT, "
        "price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    dates = [
        "2009-12-31 23:59:59", "2010-01-01 00:00:00",
        "2011-06-01 00:00:00", "2011-06-30 23:59:59",
        "2011-07-01 00:00:00", "2011-12-31 23:59:59",
        "2012-01-01 00:00:00",
    ]
    for i, d in enumerate(dates):
        con.execute(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)",
            (f"INV{i}", "S1", "item", 1, d, float(i + 1), 10001,
             "United Kingdom", float(i + 1)))
    return con


# (问题, 旧 strftime 写法的等价参考 SQL)
EQUIV = [
    ("2011年6月销售额",
     "SELECT ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y-%m', invoice_date) = '2011-06' LIMIT 1"),
    ("2011年12月销售额",
     "SELECT ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y-%m', invoice_date) = '2011-12' LIMIT 1"),
    ("2011年上半年销售额",
     "SELECT ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y', invoice_date) = '2011' "
     "AND CAST(strftime('%m', invoice_date) AS INTEGER) <= 6 LIMIT 1"),
    ("2011年下半年销售额",
     "SELECT ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y', invoice_date) = '2011' "
     "AND CAST(strftime('%m', invoice_date) AS INTEGER) >= 7 LIMIT 1"),
    ("2011年总销售额",
     "SELECT ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y', invoice_date) = '2011' LIMIT 1"),
    ("2010年和2011年销售额对比",
     "SELECT strftime('%Y', invoice_date) AS year, "
     "ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y', invoice_date) IN ('2010', '2011') "
     "GROUP BY year ORDER BY year ASC LIMIT 100"),
    ("2009年和2011年销售额对比",
     "SELECT strftime('%Y', invoice_date) AS year, "
     "ROUND(SUM(revenue),2) AS revenue FROM transactions "
     "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' "
     "AND strftime('%Y', invoice_date) IN ('2009', '2011') "
     "GROUP BY year ORDER BY year ASC LIMIT 100"),
]


def test_equivalent_to_old_strftime_form():
    con = _boundary_db()
    for question, ref_sql in EQUIV:
        sql, _ = rule_nl2sql(question)
        validate_sql(sql)  # 新形态仍须过 sql_guard
        assert con.execute(sql).fetchall() == \
            con.execute(ref_sql).fetchall(), question


def test_monthly_query_uses_month_index():
    """build_db DDL 含 idx_valid_month, 且逐月查询走它 SEARCH 而非全扫。"""
    ddl_src = (ROOT / "scripts" / "build_db.py").read_text(encoding="utf-8")
    assert "idx_valid_month" in ddl_src
    con = _boundary_db()
    con.execute(
        "CREATE INDEX idx_valid_month ON transactions("
        "strftime('%Y-%m', invoice_date), invoice_date, revenue, invoice, "
        "customer_id, quantity, price) WHERE quantity > 0 AND price > 0")
    sql, _ = rule_nl2sql("2011年每月销售额趋势")
    plan = " ".join(r[-1] for r in con.execute("EXPLAIN QUERY PLAN " + sql))
    assert "SEARCH" in plan and "idx_valid_month" in plan, plan
