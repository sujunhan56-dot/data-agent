"""规则路径静默答错回归四 (2026-12-19 探针审计)。

新句式探针约 60 题发现: 裸月区间只取首月、裸 Q1/本季度/上季度
过滤丢失、两国差值只列两行、两年增长给合计、后 N 名给降序全排名、
国内/早上/中午/夜里/周一到周五过滤丢失、数量为 N 与买过关键词的
客户数被忽略、多关键词「或」只剩最后一个、多客户合计只算第一个、
订单最少的一天给总订单数。免费/超过平均/同期口径不明明确拒绝。
合成小库逐项核对数值, 不依赖真实 retail.db。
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
    ("7", "10005E", "THING", 4, "2011-03-02 09:00:00", 10, None,
     "Unspecified", 40),
    ("9", "10007G", "POST", 1, "2011-03-03 23:00:00", 15, 2, "Germany", 15),
    ("10", "10008H", "LATE", 1, "2011-11-05 10:00:00", 60, 5, "France", 60),
    ("11", "10009I", "OLD", 1, "2010-06-01 10:00:00", 40, 6, "Germany", 40),
]
# 有效销售合计 340: France 110 / Germany 90 / UK 100 / Unspecified 40
# 2011 年 300 (1月50 2月35 3月155 11月60), 2010 年 40


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db4") / "t.db"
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


def test_bare_month_range_and_quarters(db):
    assert ask(db, "1月到3月销售额")[0] == [[240.0]]   # 此前只取 1 月 50
    assert ask(db, "二月到三月销售额")[0] == [[190.0]]
    assert ask(db, "12月到1月销售额")[0] == [[50.0]]   # 跨年两端
    assert ask(db, "Q1销售额")[0] == [[240.0]]          # 此前给全量 340
    assert ask(db, "Q4销售额")[0] == [[60.0]]
    assert ask(db, "本季度销售额")[0] == [[60.0]]       # 数据止于 2011-12
    assert ask(db, "上季度销售额")[0] == [[None]]       # 2011-Q3 无数据
    # 带年份区间与逐季维度不被误伤
    assert ask(db, "2011年1月到3月销售额")[0] == [[240.0]]
    rows, _ = ask(db, "每季度销售额")
    assert ["2011-Q1", 240.0] in rows


def test_country_and_year_diff(db):
    assert ask(db, "法国比德国多多少销售额")[0] == [[110.0, 90.0, 20.0]]
    assert ask(db, "德国比法国少多少销售额")[0] == [[90.0, 110.0, 20.0]]
    # 此前给两年合计 340
    assert ask(db, "2011年比2010年销售额增长多少")[0] == \
        [[300.0, 40.0, 260.0, 650.0]]


def test_bottom_n_and_domestic(db):
    assert ask(db, "后两名国家销售额")[0] == \
        [["Unspecified", 40.0], ["Germany", 90.0]]      # 此前降序全排名
    assert ask(db, "国内销售额")[0] == [[100.0]]        # 此前给全量
    assert ask(db, "本土销售额")[0] == [[100.0]]
    assert ask(db, "海外销售额")[0] == [[240.0]]


def test_daypart_and_weekday_range(db):
    assert ask(db, "早上销售额")[0] == [[190.0]]        # 6-11 点
    assert ask(db, "中午销售额")[0] == [[30.0]]         # 11-13 点
    assert ask(db, "夜里销售额")[0] == [[20.0]]         # 19 点 5 + 23 点 15
    assert ask(db, "周一到周五销售额")[0] == [[245.0]]  # 此前含周末给全量


def test_equality_and_keyword_filters(db):
    assert ask(db, "数量为1的订单数")[0] == [[5]]       # 此前给全部 9 单
    assert ask(db, "单价为10的销售额")[0] == [[190.0]]
    assert ask(db, "买过HEART的客户数")[0] == [[2]]     # 此前给全部客户
    rows, _ = ask(db, "含HEART或CUP的商品销售额")
    assert rows == [["HEART PLATE", 30.0], ["HEART MUG", 20.0],
                    ["CUP", 5.0]]                       # 此前只剩 CUP
    assert ask(db, "客户1和客户2销售额合计")[0] == [[95.0]]


def test_superlative_day_and_country_customers(db):
    rows, intent = ask(db, "订单最少的一天")
    assert len(rows) == 1 and rows[0][1] == 1           # 此前给总订单数
    assert intent["dimension"] == "日期"
    assert ask(db, "哪个国家客户最多")[0] == [["Germany", 3]]


def test_explicit_rejections(db):
    for q in ("免费商品数量", "去年同期销售额"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
    # 平均比较 2026-12-19 起已实现 (此前明确拒绝), 各国平均 85
    assert ask(db, "销售额超过平均值的国家")[0] == [
        ["France", 110.0], ["United Kingdom", 100.0],
        ["Germany", 90.0]]
