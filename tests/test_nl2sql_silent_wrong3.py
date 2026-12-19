"""规则路径静默答错回归三 (2026-12-18 23:04 探针审计)。

新句式探针约 60 题发现: 「不含HEART」答成含、「三月/一月份」裸月
被忽略给全量或当维度、「平均每单销售额」给总额、「倒数第一」给
降序全排名、两国「合计」仍分组、「法国占德国比例」给两国占比、
「商品10001A」编码过滤丢失、「数量超过5」误报多指标阈值等。
合成小库逐项核对数值, 不依赖真实 retail.db。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nl2sql import rule_nl2sql
from app.sql_guard import run_query, validate_sql

ROWS = [
    ("1", "10001A", "HEART MUG", 2, "2011-01-03 10:00:00", 10, 1, "France", 20),
    ("2", "10002B", "PLAIN", 1, "2011-01-04 13:00:00", 30, 1, "France", 30),
    ("3", "10001A", "HEART PLATE", 3, "2011-02-05 10:00:00", 10, 2, "Germany", 30),
    ("4", "10003C", "CUP", 1, "2011-02-06 19:00:00", 5, 3, "Germany", 5),
    ("C5", "10001A", "HEART MUG", -1, "2011-02-07 10:00:00", 10, 1, "France", -10),
    ("6", "10004D", "BOX", 10, "2011-03-01 15:00:00", 10, None,
     "United Kingdom", 100),
    ("7", "10005E", "THING", 4, "2011-03-02 09:00:00", 10, None,
     "Unspecified", 40),
]
# 有效销售合计 225: France 50 / Germany 35 / UK 100 / Unspecified 40
# 1月 50 / 2月 35 / 3月 140


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db3") / "t.db"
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


def test_negated_keyword(db):
    rows, _ = ask(db, "不含HEART的商品销售额")
    assert rows == [["BOX", 100.0], ["THING", 40.0],
                    ["PLAIN", 30.0], ["CUP", 5.0]]
    rows, _ = ask(db, "含HEART的商品销售额")
    assert rows == [["HEART PLATE", 30.0], ["HEART MUG", 20.0]]


def test_bare_month_filter(db):
    assert ask(db, "三月销售额")[0] == [[140.0]]       # 此前给全量 225
    assert ask(db, "二月销售额")[0] == [[35.0]]
    assert ask(db, "一月份销售额")[0] == [[50.0]]     # 此前当月份维度
    assert ask(db, "12月销售额")[0] == [[None]]
    _, intent = ask(db, "三月销售额")
    assert "跨年" in intent["note"]
    # 每月/最近N月不被裸月误吃
    rows, _ = ask(db, "每月销售额")
    assert rows == [["2011-01", 50.0], ["2011-02", 35.0], ["2011-03", 140.0]]
    assert ask(db, "2011年3月销售额")[0] == [[140.0]]


def test_avg_per_order_and_aliases(db):
    assert ask(db, "平均每单销售额")[0] == [[37.5]]    # 此前给总额 225
    assert ask(db, "每单平均件数")[0] == [[3.5]]       # 不被客单价别名抢
    assert ask(db, "营业额")[0] == [[225.0]]
    assert ask(db, "买得最多的商品")[0] == [["BOX", 10]]
    assert ask(db, "最贵的商品")[0] == [["PLAIN", 30.0]]
    assert ask(db, "最便宜的商品")[0] == [["CUP", 5.0]]
    assert ask(db, "HEART商品有几种")[0] == [[1]]


def test_bottom_rank_and_country_total(db):
    assert ask(db, "倒数第一的国家销售额")[0] == [["Germany", 35.0]]
    assert ask(db, "倒数第二的国家销售额")[0] == [["Unspecified", 40.0]]
    assert ask(db, "法国和德国销售额合计")[0] == [[85.0]]  # 此前仍分组
    rows, _ = ask(db, "法国、德国各自销售额")
    assert rows == [["France", 50.0], ["Germany", 35.0]]


def test_two_country_ratio(db):
    # 此前给两国占比 58.82%, 问的是法国/德国
    assert ask(db, "法国销售额占德国的比例")[0] == [[50.0, 35.0, 142.86]]
    # 顺序决定分子分母, 不能按字典序
    assert ask(db, "德国销售额占法国的比例")[0] == [[35.0, 50.0, 70.0]]
    assert ask(db, "英国销售额是法国的几倍")[0] == [[100.0, 50.0, 2.0]]
    # 单国占比仍是占总量
    rows, _ = ask(db, "法国销售额占比")
    assert rows[0][1] == pytest.approx(22.22)


def test_stock_code_and_quantity_threshold(db):
    assert ask(db, "商品10001A销售额")[0] == [[50.0]]  # 此前过滤丢失
    assert ask(db, "数量超过5的订单销售额")[0] == [[1, 100.0]]
    assert ask(db, "数量至少10的销售额")[0] == [[100.0]]
