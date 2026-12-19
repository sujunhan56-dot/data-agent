"""规则路径静默答错回归六 (2026-12-19 探针审计)。

新句式探针约 90 题发现: 不是X/除了A和B以外否定国家漏检或被当分组、
平均每个国家销售额给逐国总额、白天和晚上只算晚上、去年12月退化成
跨年12月、Q1和Q2对比只滤Q1、数量区间/客户数不足阈值被忽略、
法国占海外比例分子变全部海外、退过货客户给全部客户、订单金额阈值
误报多指标、数量最多订单给总订单数、双关键词交集只剩后一个、
只买某词/跨年都买过/只在某年买过客群限定丢失、首单与复购对比只给
复购、首购客群销售额给当年总额、季度环比按月算、比去年增长给去年
总额、哪个国家高列全表、销售额最高三个月给总额。合成小库核数值。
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
    ("4", "10003C", "CUP", 1, "2011-02-06 10:00:00", 5, 3, "Germany", 5),
    ("C5", "10001A", "HEART MUG", -1, "2011-02-07 10:00:00", 10, 1, "France", -10),
    ("6", "10004D", "BOX", 6, "2011-03-01 10:00:00", 10, None,
     "United Kingdom", 60),
    ("6", "10010J", "PACK", 4, "2011-03-01 10:00:00", 10, None,
     "United Kingdom", 40),
    ("7", "10005E", "THING", 4, "2011-03-02 10:00:00", 10, None,
     "Unspecified", 40),
    ("9", "10007G", "POST", 1, "2011-03-03 23:00:00", 15, 2, "Germany", 15),
    ("10", "10008H", "HEART LATE", 1, "2011-11-05 10:00:00", 60, 5, "France", 60),
    ("11", "10009I", "OLD", 1, "2010-06-01 10:00:00", 40, 2, "Germany", 40),
    ("12", "10003C", "CUP", 1, "2011-04-01 10:00:00", 10, 4, "France", 10),
    ("13", "10001A", "HEART", 1, "2011-04-02 10:00:00", 10, 4, "France", 10),
]
# 有效销售 360 (France 130 / Germany 90 / UK 100 / Unspecified 40);
# 2011 年 320、2010 年 40; 11 单; 客户1/2/4 复购, 客户3/5 单次


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db6") / "t.db"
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


def test_negated_countries(db):
    assert ask(db, "不是法国的销售额")[0] == [[230.0]]
    assert ask(db, "除了英国和法国以外的销售额")[0] == [[130.0]]
    assert ask(db, "非英国非法国销售额")[0] == [[130.0]]


def test_average_per_group(db):
    assert ask(db, "平均每个国家的销售额")[0] == [[90.0]]
    assert ask(db, "每个商品平均销售额")[0] == [[32.73]]  # 11 种商品
    assert ask(db, "每个国家平均客户数")[0] == [[1.25]]
    assert ask(db, "每单平均商品种类数")[0] == [[1.09]]
    assert ask(db, "法国客户的平均消费")[0] == [[43.33]]
    assert ask(db, "平均每个订单金额")[0] == [[32.73]]


def test_day_night_and_relative_time(db):
    assert sorted(ask(db, "白天和晚上销售额")[0]) == \
        [["晚上", 15.0], ["白天", 345.0]]
    assert ask(db, "去年6月销售额")[0] == [[40.0]]   # 此前跨年 6 月合计
    assert ask(db, "今年11月销售额")[0] == [[60.0]]
    assert ask(db, "去年上半年销售额")[0] == [[40.0]]
    rows, _ = ask(db, "Q1和Q2销售额对比")
    assert rows == [["2010-Q2", 40.0], ["2011-Q1", 240.0],
                    ["2011-Q2", 20.0]]


def test_thresholds_and_share(db):
    assert ask(db, "数量在2到5件之间的订单数")[0] == [[4]]
    rows, _ = ask(db, "客户数不足2的国家")
    assert sorted(rows) == [["United Kingdom", 0], ["Unspecified", 0]]
    rows, _ = ask(db, "法国销售额占海外销售额比例")
    assert rows == [[130.0, 50.0]]                    # 分母海外 260
    assert ask(db, "订单金额超过50的订单数")[0] == [[2]]
    assert ask(db, "数量最多的订单")[0] == [["6", 10]]
    assert ask(db, "价格最高的商品")[0] == [["HEART LATE", 60.0]]


def test_customer_cohorts(db):
    assert ask(db, "退过货的客户数")[0] == [[1]]
    assert ask(db, "退过货的客户销售额")[0] == [[50.0]]
    assert ask(db, "买了HEART又买了CUP的客户数")[0] == [[1]]
    assert ask(db, "只买HEART的客户数")[0] == [[1]]    # 客户5
    assert ask(db, "2010和2011都买过的客户数")[0] == [[1]]
    assert ask(db, "只在2011年买过的客户数")[0] == [[4]]
    assert ask(db, "首次购买在2011年的客户销售额")[0] == [[135.0]]
    rows, _ = ask(db, "首次和复购订单销售额")
    assert sorted(rows) == [["复购订单", 85.0], ["首次订单", 135.0]]


def test_comparative_and_growth(db):
    assert ask(db, "哪个国家销售额高")[0] == [["France", 130.0]]
    assert ask(db, "哪年销售额最高")[0] == [["2011", 320.0]]
    assert ask(db, "销售额最高的三个月")[0] == \
        [["2011-03", 155.0], ["2011-11", 60.0], ["2011-01", 50.0]]
    rows, intent = ask(db, "季度销售额环比增长率")
    assert intent["dimension"] == "季度"
    assert rows[1] == ["2011-Q1", 240.0, 40.0, 500.0]
    assert ask(db, "销售额比去年增长多少")[0] == \
        [[320.0, 40.0, 280.0, 700.0]]


def test_explicit_rejections(db):
    # 平均比较 2026-12-19 起已实现 (此前明确拒绝), 各国平均 90
    assert ask(db, "销售额超过各国平均的国家")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0]]
