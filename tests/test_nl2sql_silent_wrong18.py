"""规则路径静默答错回归十八 (2026-12-19 探针审计)。

新句式探针约 140 题发现: 法国客户平均每人买了几次给订单总数、
只在周末买过给在周末买过人数、HEART和CUP合计只算后者、数量
不少于N过滤丢失、至少卖了N件听不懂、倒数第二的月份听不懂、
排名第几只给金额、从2010到2011几倍给总额、复购客户平均订单
数给复购率、首次购买在某年/同一天两单/跨月/连续两月给全部
客户、买过A也买过B只算B、退过关键词给买过人数、单价最高
商品卖了几件给单价、销量最高商品占比不给占比、消费最高客户
占总比例分母只算可识别客户、两国客户数几倍给列表、关键词
订单数几倍只给分子、上半年占全年比例听不懂、人均消费最低
国家被 NULL 冒充、新增客户最多国家给全部客户、累计达到N给
全部月份、季节/星期/钟点对比只给一段、
2011/1/3 与 2011-01-03 退化整月、每月3号给逐月列表、具体月
同比退化两年对比/环比前值恒空、最贵最便宜N个商品听不懂、
行数最多订单给订单总数、销量超过关键词列含词商品本身、比某
客户消费多有几个只给金额、订单最多客户买了多少件给订单数、
购买间隔超过N天给平均间隔、超过半年没下单给全部客户、每组
最低/前N只给一行、不含A和B/不看A答反、忽略/减去退货报错或
给毛额、一百五十阈值只解析一百、占比超过三成阈值丢失、男女
客户数给全部客户。合成小库核数值 (有效销售 360, France 130 /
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
    path = tmp_path_factory.mktemp("db18") / "t.db"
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


def test_aliases_and_exclusions(db):
    assert ask(db, "买家数")[0] == [[5]]
    assert ask(db, "每种商品平均卖了几件")[0] == [[2.36]]
    assert ask(db, "平均每笔订单几件")[0] == [[2.36]]
    assert ask(db, "法国客户平均每人买了几次")[0] == [[1.67]]
    assert ask(db, "不含法国和德国销售额")[0] == [[140.0]]
    assert ask(db, "不看法国的销售额")[0] == [[230.0]]
    assert ask(db, "忽略退货的销售额")[0] == [[360.0]]
    assert ask(db, "减去退货销售额")[0] == [[350.0]]
    assert ask(db, "实际销售额")[0] == [[350.0]]
    assert ask(db, "冠亚军国家销售额")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0]]
    assert ask(db, "销售额超过一百五十的国家")[0] == []
    assert ask(db, "占比超过三成的国家")[0] == [["France", 130.0, 36.11]]
    assert ask(db, "上半年占全年比例")[0] == [[300.0, 83.33]]


def test_customer_cohorts(db):
    assert ask(db, "只在周末买过的客户数")[0] == [[2]]
    assert ask(db, "只在工作日买过的客户数")[0] == [[1]]
    assert ask(db, "复购客户平均订单数")[0] == [[2.33]]
    assert ask(db, "一次性客户平均订单数")[0] == [[1.0]]
    assert ask(db, "首次购买在2011年的客户数")[0] == [[4]]
    assert ask(db, "同一天买了两次的客户数")[0] == [[0]]
    assert ask(db, "跨月购买的客户数")[0] == [[1]]
    assert ask(db, "连续两个月购买的客户数")[0] == [[1]]
    assert ask(db, "买过HEART也买过CUP的客户数")[0] == [[1]]
    assert ask(db, "退过HEART的客户数")[0] == [[1]]
    assert ask(db, "购买间隔超过30天的客户数")[0] == [[1]]
    assert ask(db, "超过半年没下单的客户数")[0] == [[4]]
    assert ask(db, "比客户1消费多的客户有几个")[0] == [[2]]
    assert ask(db, "订单数最多的客户买了多少件")[0] == [[2, 3, 85.0, 5]]


def test_keyword_and_threshold_forms(db):
    assert ask(db, "HEART和CUP销售额合计")[0] == [[135.0]]
    assert ask(db, "数量不少于3的订单数")[0] == [[3]]
    assert ask(db, "至少卖了5件的商品")[0] == [["BOX", 6]]
    assert ask(db, "卖出超过5件的商品有几个")[0] == [[1]]
    assert ask(db, "销量超过HEART的商品")[0] == []
    assert ask(db, "HEART订单数是CUP的几倍")[0] == [[4, 2, 2.0]]
    assert ask(db, "单价最高的商品卖了几件")[0] == [["HEART LATE", 60.0, 1]]
    assert ask(db, "销量最高商品的销售额占比")[0] == [
        ["BOX", 6, 60.0, 16.67]]


def test_rank_and_multiple(db):
    assert ask(db, "倒数第二的月份")[0] == [["2011-02", 35.0]]
    assert ask(db, "法国销售额排名第几")[0] == [["France", 130.0, 1]]
    assert ask(db, "客户1消费排名第几")[0] == [[1, 50.0, 3]]
    assert ask(db, "销售额从2010到2011增长了几倍")[0] == [[320.0, 40.0, 8.0]]
    assert ask(db, "法国客户数是德国的几倍")[0] == [[3, 2, 1.5]]
    assert ask(db, "消费最高的客户占总销售额比例")[0] == [[2, 85.0, 23.61]]
    assert ask(db, "人均消费最低的国家")[0] == [["France", 43.33]]
    assert ask(db, "新增客户最多的国家")[0] == [["France", 3]]
    assert ask(db, "累计销售额达到100的月份")[0] == [
        ["2011-02", 35.0, 125.0]]


def test_segment_compare(db):
    assert ask(db, "春季和夏季销售额对比")[0] == [["春季", 175.0], ["夏季", 40.0]]
    assert ask(db, "周一和周五订单数对比")[0] == [["周一", 1], ["周五", 1]]
    assert ask(db, "9点和10点订单数对比")[0] == [["9点", 0, "10点", 9]]


def test_time_forms(db):
    assert ask(db, "2011/1/3销售额")[0] == [[20.0]]
    assert ask(db, "2011-01-03销售额")[0] == [[20.0]]
    assert ask(db, "每月3号销售额")[0] == [[35.0]]
    assert ask(db, "每月第一天销售额")[0] == [[150.0]]
    assert ask(db, "2011年3月同比增长多少")[0] == [
        ["2011-03", 155.0, 0, None]]
    assert ask(db, "2011年3月环比增长多少")[0] == [
        ["2011-03", 155.0, 35.0, 342.86]]


def test_product_and_order_extremes(db):
    assert ask(db, "最贵的三个商品")[0] == [
        ["HEART LATE", 60.0], ["OLD", 40.0], ["PLAIN", 30.0]]
    assert ask(db, "最便宜的三个商品")[0] == [
        ["CUP", 5.0], ["BOX", 10.0], ["HEART", 10.0]]
    assert ask(db, "行数最多的订单")[0] == [["6", 2, 10]]


def test_per_group_lowest_and_topn(db):
    assert ask(db, "每个国家销量最低的商品")[0] == [
        ["France", "CUP", 1], ["Germany", "CUP", 1],
        ["United Kingdom", "PACK", 4], ["Unspecified", "THING", 4]]
    rows = ask(db, "每月销售额最低的国家")[0]
    assert len(rows) == 6 and ["2011-03", "Germany", 15.0] in rows
    assert len(ask(db, "每个国家前三商品销售额")[0]) == 9
    assert len(ask(db, "每月前三国家销售额")[0]) == 8


def test_rejected_not_total(db):
    for q in ("男女客户数", "销售额连续增长的月份",
              "最近一次购买距今多少天"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
