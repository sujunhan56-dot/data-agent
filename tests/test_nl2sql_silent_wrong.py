"""规则路径静默答错回归 (2026-12-18 晚探针审计)。

用未在既有评测集出现过的新句式探针发现: 占比被忽略返回绝对值、
「客单价最高」被子串「单价最高」抢成最高单价、客户/商品编号过滤
丢失给全量、中文 Top N 无后缀不解析、相对时间词 (过去一年/上个月)
被忽略等。合成小库逐项核对数值, 不依赖真实 retail.db。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nl2sql import NlParseError, rule_nl2sql
from app.sql_guard import run_query, validate_sql

ROWS = [
    ("1", "10001A", "HEART MUG", 2, "2011-01-03 10:00:00", 10, 1, "France", 20),
    ("2", "10002B", "PLAIN", 1, "2011-01-04 13:00:00", 30, 1, "France", 30),
    ("3", "10001A", "HEART PLATE", 3, "2011-02-05 10:00:00", 10, 2, "Germany", 30),
    ("4", "10003C", "CUP", 1, "2011-02-06 19:00:00", 5, 3, "Germany", 5),
    ("C5", "10001A", "HEART MUG", -1, "2011-02-07 10:00:00", 10, 1, "France", -10),
    ("6", "10004D", "BOX", 10, "2011-03-01 15:00:00", 10, None,
     "United Kingdom", 100),
]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE transactions (invoice TEXT, stock_code TEXT, "
                "description TEXT, quantity INTEGER, invoice_date TEXT, "
                "price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", ROWS)
    con.commit()
    con.close()
    return path


def ask(db, q):
    sql, intent = rule_nl2sql(q)
    assert validate_sql(sql)
    return run_query(db, sql)["rows"], intent


def test_avg_order_value_phrasings(db):
    assert ask(db, "平均订单金额")[0] == [[37.0]]
    # 「客单价最高」含子串「单价最高」, 不能答成最高单价 30
    assert ask(db, "客单价最高的国家")[0] == [["United Kingdom", 100.0]]
    assert ask(db, "最高单价是多少")[0] == [[30.0]]


def test_share(db):
    assert ask(db, "英国销售额占比")[0] == [[100.0, 54.05]]
    rows, _ = ask(db, "各国销售额占比")
    assert rows[0] == ["United Kingdom", 100.0, 54.05]
    assert round(sum(r[2] for r in rows), 1) == 100.0
    rows, _ = ask(db, "每月销售额占比")  # 时间维度也要给占比列
    assert rows[-1] == ["2011-03", 100.0, 54.05]
    with pytest.raises(NlParseError):  # 无参照占比拒绝, 不返回绝对值冒充
        rule_nl2sql("销售额占比")
    with pytest.raises(NlParseError):
        rule_nl2sql("各国家每月销售额占比")


def test_specific_filters_not_dropped(db):
    assert ask(db, "客户1消费了多少")[0] == [[50.0]]
    assert ask(db, "客户编号1消费了多少")[0] == [[50.0]]
    assert ask(db, "编号10001A卖了多少")[0] == [[5]]
    rows, _ = ask(db, "HEART商品销售额")
    assert {r[0] for r in rows} == {"HEART MUG", "HEART PLATE"}


def test_topn_and_superlative(db):
    rows, intent = ask(db, "销售额排名前二的国家")
    assert len(rows) == 2 and intent["limit"] == 2
    assert ask(db, "哪个月订单最多")[0] == [["2011-02", 2]]
    assert ask(db, "最畅销的月份")[0] == [["2011-03", 10]]
    assert ask(db, "卖得最好的商品是哪个")[0] == [["BOX", 10]]


def test_relative_time(db):
    sql, _ = rule_nl2sql("过去一年销售额")
    assert "-1 years" in sql
    sql, _ = rule_nl2sql("前两个月销售额")
    assert "-2 months" in sql
    # 本月/上个月按数据集最后月份 2011-12 推算, 合成库无数据应为空
    assert ask(db, "本月销售额")[0] == [[None]]
    assert ask(db, "上个月销售额")[0] == [[None]]


def test_lifecycle_phrasing(db):
    assert ask(db, "买过两次以上的客户有多少")[0] == [[1]]
