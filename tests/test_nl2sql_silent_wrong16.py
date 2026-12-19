"""规则路径静默答错回归十六 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 不算/撇开/X除外否定国家被忽略答该国
本身、不含退货销售额被子串抢成净额/不包括退货与算上退货报
多指标、2011年第一个月/第N个月/去年最后一个月给全年或上月、
客户消费排名/消费榜给总额、占总销售额多少只给绝对值不给
百分比、德国占了多少比例与两国几倍无指标词听不懂、关键词
卖了多少件与卖了多少件CUP过滤丢失给全量销量、上个季度订单数
给空行集/下个季度给逐季列表、有客户ID销售额给全量、平均
客户消费/平均每人订单数/最小一单给总额、只买一次客户消费
给人数、销售额增长了多少无对比期给总额、单价阈值商品清单
听不懂。合成小库核数值 (有效销售 360, France 130 /
Germany 90 / UK 100, 净额 350)。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nl2sql import NlParseError, rule_nl2sql
from app.sql_guard import run_query, validate_sql
from test_nl2sql_silent_wrong10 import ROWS


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db16") / "t.db"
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


def test_negation_and_returns_phrasing(db):
    assert ask(db, "不算英国销售额多少")[0] == [[260.0]]
    assert ask(db, "撇开英国销售额")[0] == [[260.0]]
    assert ask(db, "英国除外销售额")[0] == [[260.0]]
    assert ask(db, "不含退货销售额")[0] == [[360.0]]
    assert ask(db, "不包括退货的销售额")[0] == [[360.0]]
    assert ask(db, "不计退货销售额")[0] == [[360.0]]
    assert ask(db, "算上退货销售额")[0] == [[350.0]]
    assert ask(db, "加上退货销售额")[0] == [[350.0]]
    assert ask(db, "含退货的净销售额")[0] == [[350.0]]


def test_nth_month_and_quarters(db):
    assert ask(db, "2011年第一个月销售额")[0] == [[50.0]]
    assert ask(db, "2011年第二个月销售额")[0] == [[35.0]]
    assert ask(db, "今年第三个月销售额")[0] == [[155.0]]
    assert ask(db, "去年最后一个月销售额")[0] == [[None]]
    assert ask(db, "上个季度订单数")[0] == [[0]]
    assert ask(db, "下个季度销售额")[0] == [[None]]


def test_ranking_and_averages_not_totals(db):
    top = [[2, 85.0], [5, 60.0], [1, 50.0], [4, 20.0], [3, 5.0]]
    assert ask(db, "客户消费排名")[0] == top
    assert ask(db, "客户销售额排名")[0] == top
    assert ask(db, "消费排名")[0] == top
    assert ask(db, "客户消费榜")[0] == top
    assert ask(db, "平均客户消费")[0] == [[44.0]]
    assert ask(db, "平均每人订单数")[0] == [[1.8]]
    assert ask(db, "最小一单金额")[0] == [["4", 5.0]]
    assert ask(db, "只买一次客户消费")[0] == [[65.0, 2]]
    assert ask(db, "有客户ID销售额")[0] == [[220.0]]


def test_share_and_multiple(db):
    assert ask(db, "英国占总销售额多少")[0] == [[100.0, 27.78]]
    assert ask(db, "英国占销售额多少")[0] == [[100.0, 27.78]]
    assert ask(db, "德国占了多少比例")[0] == [[90.0, 25.0]]
    assert ask(db, "HEART占总销售额比例")[0] == [[120.0, 33.33]]
    assert ask(db, "2011年销售额占总销售额比例")[0] == [[320.0, 88.89]]
    assert ask(db, "一月占全年比例")[0] == [[50.0, 15.63]]
    assert ask(db, "英国是法国的几倍")[0] == [[100.0, 130.0, 0.77]]
    assert ask(db, "法国比德国多卖几倍")[0] == [[130.0, 90.0, 1.44]]


def test_keyword_quantity_and_aliases(db):
    assert ask(db, "CUP卖了多少件")[0] == [[2]]
    assert ask(db, "MUG卖了多少件")[0] == [[2]]
    assert ask(db, "卖了多少件CUP")[0] == [[2]]
    assert ask(db, "平均一单多少钱")[0] == [[32.73]]
    assert ask(db, "每单平均几件")[0] == [[2.36]]
    assert ask(db, "平均每单几件商品")[0] == [[2.36]]
    assert ask(db, "一件平均卖多少钱")[0] == [[13.85]]
    assert ask(db, "平均每个客户花多少钱")[0] == [[44.0]]
    assert ask(db, "一共收了多少钱")[0] == [[360.0]]


def test_price_threshold_products(db):
    rows = [["HEART LATE", 60.0], ["OLD", 40.0], ["PLAIN", 30.0]]
    assert ask(db, "单价超过20的商品")[0] == rows
    assert ask(db, "单价20以上的商品")[0] == rows
    assert ask(db, "20元以上的商品")[0] == rows
    assert ask(db, "单价高于20的商品有哪些")[0] == rows


def test_growth_without_period_rejected(db):
    with pytest.raises(NlParseError):
        rule_nl2sql("销售额增长了多少")
