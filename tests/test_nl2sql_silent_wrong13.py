"""规则路径静默答错回归十三 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 明确钟点 (9点之前/12点以后/10点到
12点/10点) 被忽略给全量、占当月比例分母是该国全期合计、两国
合计占比分母是总量或另一国、前三月份合计占比取最早三月、
最大差距只给榜首、环比增长月份有几个不计数、增长最多国家给
总量榜首、销售额最高月份的客户数给双维度一行、订单最多那天
的销售额给总额、HEART退货率关键词丢失、退货订单平均金额/
订单取消占比误报多指标、平均每笔订单金额给订单数+总额、
数据时间范围听不懂、负销售额订单给总额、消费分布给总额、
客户平均每月消费给月均总额。合成小库核数值 (有效销售 360,
France 130 / Germany 90 / UK 100 / Unspecified 40)。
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
    path = tmp_path_factory.mktemp("db13") / "t.db"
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


def test_explicit_clock_filters(db):
    assert ask(db, "9点之前订单数")[0] == [[0]]
    assert ask(db, "12点以后销售额")[0] == [[45.0]]
    assert ask(db, "10点到12点销售额")[0] == [[315.0]]
    assert ask(db, "10点销售额")[0] == [[315.0]]
    assert ask(db, "下午3点以后销售额")[0] == [[15.0]]
    assert ask(db, "晚上10点以后销售额")[0] == [[15.0]]
    assert ask(db, "8点到10点订单数")[0] == [[0]]


def test_share_denominators(db):
    # 占当月: 分母是当月总量, 不是法国全期合计
    assert ask(db, "法国每月销售额占当月总销售额比例")[0] == [
        ["2011-01", 50.0, 100.0], ["2011-04", 20.0, 100.0],
        ["2011-11", 60.0, 100.0]]
    rows, _ = ask(db, "各国每月销售额占当月比例")
    assert ["United Kingdom", "2011-03", 100.0, 64.52] in rows
    # 两国合计占比: 分母是两国合计
    assert ask(db, "法国销售额占法国和德国合计比例")[0] == [
        [130.0, 220.0, 59.09]]
    assert ask(db, "德国销售额占法国和德国的比例")[0] == [
        [90.0, 220.0, 40.91]]
    assert ask(db, "法国占法国德国合计多少")[0] == [[130.0, 220.0, 59.09]]
    # 前三月份合计占比取最高三月 (155+60+50)/360, 不是最早三月
    assert ask(db, "销售额前三的月份合计占比")[0] == [[73.61]]
    assert ask(db, "法国比德国多百分之多少")[0] == [
        [130.0, 90.0, 40.0, 44.44]]
    assert ask(db, "匿名订单销售额占比")[0] == [[140.0, 38.89]]


def test_gap_count_and_growth_refused(db):
    assert ask(db, "国家销售额最大差距")[0] == [[90.0, 130.0, 40.0]]
    assert ask(db, "月份销售额最大差距")[0] == [[135.0, 155.0, 20.0]]
    assert ask(db, "客户消费最大差距")[0] == [[80.0, 85.0, 5.0]]
    assert ask(db, "销售额环比增长的月份有几个")[0] == [[3]]
    assert ask(db, "销售额环比下降的月份有几个")[0] == [[2]]
    for q in ("订单数增长最多的国家", "哪个国家销售额增长最多",
              "销售额增长最多的月份", "客户增长最多的国家"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)


def test_nested_month_day_and_lists(db):
    assert ask(db, "销售额最高月份的客户数")[0] == [["2011-03", 155.0, 1]]
    assert ask(db, "销售额最高月份的订单数")[0] == [["2011-03", 155.0, 3]]
    assert ask(db, "销售额最高那天的订单数")[0] == [
        ["2011-03-01", 100.0, 1]]
    assert ask(db, "卖得最好那天是几号")[0] == [["2011-03-01", 10, 100.0]]
    assert ask(db, "消费最高客户买了什么")[0][0] == [2, "OLD", 1, 40.0]
    assert ask(db, "最早的订单是哪个国家的")[0] == [
        ["11", "2010-06-01 10:00:00", 40.0, "Germany"]]
    assert ask(db, "最晚订单的国家")[0] == [
        ["10", "2011-11-05 10:00:00", 60.0, "France"]]
    assert ask(db, "最小订单的客户")[0] == [["4", 5.0, 3]]
    assert ask(db, "销售额超过法国的月份")[0] == [["2011-03", 155.0]]


def test_return_rate_and_avg_aliases(db):
    assert ask(db, "HEART退货率")[0] == [[20.0]]
    assert ask(db, "HEART类商品退货率")[0] == [[20.0]]
    assert ask(db, "含HEART的订单退货率")[0] == [[20.0]]
    assert ask(db, "退货订单平均金额")[0] == [[-10.0]]
    assert ask(db, "订单取消占比")[0] == [[8.33]]
    assert ask(db, "订单取消率")[0] == [[8.33]]
    assert ask(db, "平均每笔订单金额")[0] == [[32.73]]
    assert ask(db, "平均每笔订单金额最高的国家")[0] == [
        ["United Kingdom", 100.0]]
    assert ask(db, "单笔平均金额最高的国家")[0] == [
        ["United Kingdom", 100.0]]
    assert ask(db, "销量前三商品的平均单价")[0] == [[10.0]]


def test_dataset_scope_and_counts(db):
    assert ask(db, "数据时间范围")[0] == [
        ["2010-06-01 10:00:00", "2011-11-05 10:00:00"]]
    assert ask(db, "数据从什么时候到什么时候")[0] == [
        ["2010-06-01 10:00:00", "2011-11-05 10:00:00"]]
    assert ask(db, "数据里有几个国家几个客户")[0] == [[4, 5]]
    assert ask(db, "有几个客户几个国家")[0] == [[5, 4]]
    assert ask(db, "销售额为负的订单数")[0] == [[1, 1]]
    for q in ("消费分布", "客户消费分布", "客户平均每月消费",
              "客户平均每年消费", "平均每个客户每月订单数"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
