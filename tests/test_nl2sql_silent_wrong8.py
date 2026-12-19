"""规则路径静默答错回归八 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 比某国销售额高的国家答出参照国本身、
同比增长单值走逐月自连接返回空、两年「比」只给首年、周六周日只取
周六、裸上半年/下半年给全量、不含/含关键词后接指标词过滤丢失、
第四季度被当季节维度、星期几最高给全列表、哪天/哪个季节听不懂、
多国合计占比恒为 100%、前N名合计给列表、最小订单金额给客户总
销售额、一单最多多少件给金额、消费阈值客户数误报多指标、50元以上
阈值忽略、订单金额阈值客户误报、只在某国买过把别国客户算进来、
两国都买过给逐国列表、商品平均销售额给逐商品列表、客户平均下单
次数给总订单数、大客户/VIP 口径未定却给全量。合成小库核数值。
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
# 有效销售 360 (France 130 / Germany 90 / UK 100 / Unspecified 40)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db8") / "t.db"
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


def test_compare_against_country(db):
    rows, _ = ask(db, "销售额超过德国的国家有哪些")
    assert rows == [["France", 130.0], ["United Kingdom", 100.0]]
    assert ask(db, "比法国销售额高的国家")[0] == []
    assert ask(db, "销售额低于德国的国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "比德国销售额低的国家有哪些")[0] == \
        [["Unspecified", 40.0]]
    assert ask(db, "法国和英国谁卖得多")[0] == [["United Kingdom", 10]]
    assert ask(db, "法国和德国谁的销售额高")[0] == [["France", 130.0]]


def test_yoy_and_year_compare_scalar(db):
    assert ask(db, "2011年销售额同比增长多少")[0] == \
        [[320.0, 40.0, 280.0, 700.0]]
    assert ask(db, "2011年法国销售额同比增长多少")[0] == \
        [[130.0, None, None, None]]
    assert ask(db, "2011年比2010年销售额")[0] == \
        [[320.0, 40.0, 280.0, 700.0]]
    rows, _ = ask(db, "月环比增长率")
    assert len(rows) == 6 and rows[1][0] == "2011-01"


def test_time_forms(db):
    assert ask(db, "周六周日销售额")[0] == [[105.0]]
    assert ask(db, "上半年销售额")[0] == [[300.0]]
    assert ask(db, "下半年销售额")[0] == [[60.0]]
    assert ask(db, "2011年第四季度销售额")[0] == [[60.0]]
    assert ask(db, "四季度销售额")[0] == [[60.0]]
    assert ask(db, "哪个季节销售额最高")[0] == [["春季", 175.0]]
    assert ask(db, "星期几销售额最高")[0] == [["周二", 170.0]]
    assert ask(db, "哪天销售额最高")[0] == [["2011-03-01", 100.0]]


def test_keyword_before_metric(db):
    assert ask(db, "不含HEART销售额")[0] == [[240.0]]
    assert ask(db, "含HEART销售额")[0] == [[120.0]]
    assert ask(db, "HEART销售额")[0] == [[120.0]]


def test_combined_share_and_total(db):
    assert ask(db, "法国德国合计占比")[0] == [[220.0, 61.11]]
    assert ask(db, "前两名国家销售额合计")[0] == [[230.0]]
    assert ask(db, "各国销售额合计")[0] == [[360.0]]


def test_order_extremes(db):
    assert ask(db, "最小订单金额")[0] == [["4", 5.0]]
    assert ask(db, "一单最多买了多少件")[0] == [["6", 10]]


def test_threshold_customers(db):
    assert ask(db, "消费超过50的客户数")[0] == [[2]]
    rows, _ = ask(db, "消费50元以上的客户有哪些")
    assert rows == [[2, 85.0], [5, 60.0], [1, 50.0]]
    assert ask(db, "销售额超过100的国家数")[0] == [[1]]
    assert ask(db, "订单金额超过50的客户")[0] == [[5, 60.0]]
    assert ask(db, "一单超过50元的客户数")[0] == [[1]]


def test_country_cohorts(db):
    # 本库每位客户都只在一个国家买过, 数值与只滤该国相同,
    # 靠 intent 区分客群形态是否生效
    rows, intent = ask(db, "只在德国买过的客户数")
    assert rows == [[2]] and intent["metric"] == "只在德国买过客户数"
    assert ask(db, "只在法国买过的客户数")[0] == [[3]]
    # 本库无法国与德国都买过的客户, 应为 0 而不是逐国列表
    assert ask(db, "在法国和德国都买过的客户数")[0] == [[0]]


def test_average_aliases(db):
    assert ask(db, "商品平均销售额")[0] == [[32.73]]
    assert ask(db, "客户平均下单次数")[0] == [[1.8]]
    assert ask(db, "平均每个客户买了多少件")[0] == [[2.4]]
    assert ask(db, "法国平均每单多少钱")[0] == [[26.0]]
    assert ask(db, "商品一共有多少种")[0] == [[9]]
    assert ask(db, "国家一共有多少个")[0] == [[4]]
    assert ask(db, "平均每天卖多少钱")[0] == [[32.73]]


def test_undefined_cohorts_rejected(db):
    with pytest.raises(NlParseError):
        rule_nl2sql("大客户销售额")
    with pytest.raises(NlParseError):
        rule_nl2sql("VIP客户数")
