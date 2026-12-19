"""规则路径静默答错回归二十 (2026-12-19 探针审计)。

新句式探针 150 题发现: 平均每季度客户数给逐季列表、平均每位
客户订单金额被「平均每位客户订单」抢配给 [1.8, 360]、HEART
销量比CUP多几件只给 HEART 总量、上半年订单数比下半年多几单
给全部订单数、季度末给逐季列表、上半年最后三个月给整半年
合计、第三畅销的商品给全部销量榜、消费第三/消费额倒数第一
的客户报排名需要维度、HEART在哪个国家卖得最好给英国总销量、
HEART在法国的销量给法国总销量、HEART卖到了几个国家给全部
国家数、CUP卖给了几个客户给全部客户数、金额最大订单的国家
给法国合计、消费最高客户的订单数给最大单笔、最后一次退货
日期给退货行数 1、客户2最后一次购买金额给总消费 85、未退货
订单数答反给退货订单数、从未下单的客户数给全部客户数、
2011年订单占比/有客户ID销售额占比报占比需要分组、买过CUP的
客户有几个/在两个国家买过的客户/每位客户平均买几件/平均
每天几单/单价超过20的商品有几个/买了5件以上的客户有几个/
订单金额区间有几单/商品编码卖了几件/关键词首末卖出日期/
数量最多的一行/最贵的一单是哪个客户/最高月份比最低月份
听不懂或报错。合成小库核数值 (有效销售 360, France 130 /
Germany 90 / UK 100, 可识别客户消费 220, 订单 11)。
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
    path = tmp_path_factory.mktemp("db20") / "t.db"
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


def test_averages(db):
    # 各季 distinct 客户 1/3/1/1, 平均 1.5; 此前给逐季列表
    assert ask(db, "平均每季度客户数")[0] == [[1.5]]
    assert ask(db, "平均每位客户订单金额")[0] == [[44.0]]
    assert ask(db, "每位客户平均买几件")[0] == [[2.4]]
    assert ask(db, "平均每天几单")[0] == [[1.0]]


def test_compare_and_share(db):
    assert ask(db, "HEART销量比CUP多几件")[0] == [[7, 2, 5.0]]
    assert ask(db, "上半年订单数比下半年多几单")[0] == [[10, 1, 9.0]]
    assert ask(db, "最高月份比最低月份多多少")[0] == [
        ["2011-03", 155.0, "2011-04", 20.0, 135.0]]
    assert ask(db, "2011年订单占比")[0] == [[10, 11, 90.91]]
    assert ask(db, "有客户ID的销售额占比")[0] == [[220.0, 360.0, 61.11]]
    # 上半年最后三个月 = 4-6 月跨年合计 20+40, 此前给整半年 300
    assert ask(db, "上半年最后三个月销售额")[0] == [[60.0]]


def test_rank_forms(db):
    assert ask(db, "消费第三的客户")[0] == [[1, 50.0]]
    assert ask(db, "消费额倒数第一的客户")[0] == [[3, 5.0]]
    # 销量 BOX 6, PACK/THING 并列 4, 按商品名序第三为 THING
    assert ask(db, "第三畅销的商品")[0] == [["THING", 4]]


def test_keyword_cross(db):
    assert ask(db, "HEART在哪个国家卖得最好")[0] == [["France", 4]]
    assert ask(db, "HEART在法国的销量")[0] == [[4]]
    assert ask(db, "HEART卖到了几个国家")[0] == [[2]]
    assert ask(db, "CUP卖给了几个客户")[0] == [[2]]
    assert ask(db, "买过CUP的客户有几个")[0] == [[2]]
    assert ask(db, "在两个国家买过的客户有几个")[0] == [[0]]
    assert ask(db, "商品10001A卖了几件")[0] == [[6]]


def test_extreme_attribution(db):
    assert ask(db, "金额最大订单的国家")[0] == [
        ["United Kingdom", "6", 100.0]]
    assert ask(db, "最贵的一单是哪个客户")[0] == [[None, "6", 100.0]]
    assert ask(db, "消费最高客户的订单数")[0] == [[2, 3, 85.0]]
    assert ask(db, "数量最多的一行是哪个商品")[0] == [["BOX", 6, "6"]]


def test_threshold_counts(db):
    assert ask(db, "单价超过20的商品有几个")[0] == [[3]]
    # 单价 10-20 含 CUP 的 10 元行, 共 8 种描述
    assert ask(db, "单价在10到20之间的商品有几个")[0] == [[8]]
    assert ask(db, "买了5件以上的客户有几个")[0] == [[1]]
    assert ask(db, "订单金额在20到50之间的有几单")[0] == [[5]]


def test_first_last_and_negation(db):
    assert ask(db, "最后一次退货日期")[0] == [["2011-02-07 10:00:00"]]
    assert ask(db, "HEART第一次卖出日期")[0] == [["2011-01-03 10:00:00"]]
    assert ask(db, "CUP最后一次卖出日期")[0] == [["2011-04-01 10:00:00"]]
    assert ask(db, "客户2最后一次购买金额")[0] == [
        ["9", 15.0, "2011-03-03 23:00:00"]]
    assert ask(db, "未退货订单数")[0] == [[11]]


def test_rejected_not_total(db):
    for q in ("季度末销售额", "季初销售额", "从未下单的客户数",
              "城市销售额", "支付方式分布"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
