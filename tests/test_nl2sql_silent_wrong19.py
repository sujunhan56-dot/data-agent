"""规则路径静默答错回归十九 (2026-12-19 探针审计)。

新句式探针约 140 题发现: 平均每位客户花了多少钱给人均订单数
1.8、平均每种商品卖了多少钱给逐商品列表、户均消费给总销售额、
退货占销售额几成报多指标、2011年占比/CUP占总销量比例报占比
需要分组、法国HEART占比给法国占总比、上半年比下半年多多少倍
给差值、春季比夏季多多少只给春季、周末比工作日多还是少与两国
谁客户多听不懂、周初给全量、2010下半年年份丢失给所有年份
下半年合计、只买过一单的客户销售额给全量、平均复购次数给
复购率、消费/订单第二多的客户与卖得第二好/单价第二高的商品
听不懂、客户名单/只卖给某国/每个国家都卖过的商品听不懂、
销量为1的商品有几个给全部商品榜、新增客户最少的国家与各
国家新增客户数给总人数、订单金额最高的前三单只给第一单、
哪一周/哪一月/哪一季度给全量或无标签、颜色销量给全量销量、
最小的一单听不懂。合成小库核数值 (有效销售 360, France 130 /
Germany 90 / UK 100, 可识别客户消费 220)。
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
    path = tmp_path_factory.mktemp("db19") / "t.db"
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


def test_aliases_and_averages(db):
    assert ask(db, "一共卖出去多少件货")[0] == [[26]]
    assert ask(db, "平均每位客户花了多少钱")[0] == [[44.0]]
    assert ask(db, "户均消费")[0] == [[44.0]]
    assert ask(db, "每位客户平均下了几单")[0] == [[1.8]]
    assert ask(db, "平均每种商品卖了多少钱")[0] == [[32.73]]
    assert ask(db, "每单平均几行")[0] == [[1.09]]
    assert ask(db, "平均每行多少钱")[0] == [[30.0]]
    assert ask(db, "最小的一单多少钱")[0] == [["4", 5.0]]


def test_share_denominators(db):
    assert ask(db, "退货占销售额几成")[0] == [[10.0, 360.0, 2.78]]
    assert ask(db, "2011年占比")[0] == [[320.0, 360.0, 88.89]]
    assert ask(db, "法国HEART占比")[0] == [[90.0, 69.23]]
    assert ask(db, "CUP占总销量比例")[0] == [[2, 7.69]]


def test_segment_compare(db):
    assert ask(db, "上半年比下半年多多少倍")[0] == [[300.0, 60.0, 5.0]]
    assert ask(db, "春季比夏季多多少")[0] == [[175.0, 40.0, 135.0]]
    assert ask(db, "周末比工作日多还是少")[0] == [
        ["工作日", 255.0], ["周末", 105.0]]
    assert ask(db, "法国和德国谁客户多")[0] == [
        ["France", 3], ["Germany", 2]]


def test_time_forms(db):
    assert ask(db, "2010下半年销售额")[0] == [[None]]
    assert ask(db, "2011下半年销售额")[0] == [[60.0]]
    assert ask(db, "哪一周订单最多")[0] == [["2011-W09", 3]]
    assert ask(db, "哪一月销售额最高")[0] == [["2011-03", 155.0]]
    assert ask(db, "哪一季度销售额最高")[0] == [["2011-Q1", 240.0]]


def test_customer_cohorts(db):
    assert ask(db, "只买过一单的客户销售额")[0] == [[65.0, 2]]
    assert ask(db, "平均复购次数")[0] == [[0.8]]
    assert ask(db, "客户复购次数")[0] == [[0.8]]
    assert ask(db, "法国客户名单")[0] == [[5, 60.0], [1, 50.0], [4, 20.0]]
    assert ask(db, "新增客户最少的国家")[0] == [["Germany", 2]]
    assert ask(db, "各国家新增客户数")[0] == [
        ["France", 3], ["Germany", 2]]


def test_rank_and_lists(db):
    assert ask(db, "消费第二多的客户")[0] == [[5, 60.0]]
    assert ask(db, "订单第二多的客户")[0] == [[1, 2]]
    assert ask(db, "买得第二多的客户")[0] == [[1, 3]]
    assert ask(db, "卖得第二好的商品")[0] == [["PACK", 4]]
    assert ask(db, "单价第二高的商品")[0] == [["OLD", 40.0]]
    assert ask(db, "订单金额最高的前三单")[0] == [
        ["6", 100.0], ["10", 60.0], ["11", 40.0]]
    assert ask(db, "销量为1的商品有几个")[0] == [[5]]
    assert ask(db, "只卖给法国的商品")[0] == [
        ["HEART LATE", 1, 60.0], ["PLAIN", 1, 30.0],
        ["HEART MUG", 2, 20.0], ["HEART", 1, 10.0]]
    assert ask(db, "每个国家都卖过的商品")[0] == []


def test_rejected_not_total(db):
    for q in ("周初销售额", "颜色销量", "税额是多少", "最忠诚的客户"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
