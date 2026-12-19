"""规则路径静默答错回归十五 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 英镑/£ 阈值被忽略、销售额超过100元被当
行级单价过滤、英文国家大小写与多词 (germany/United Kingdom) 和
英文月份被当商品关键词给空结果、top3销售额国家给空结果、无维度
销售额top3 给总额、订单/发票号金额给订单数+总额、2011.01 退化
全年、周1/星期2 给全量或逐星期列表、每半年/每两个月粒度被忽略
给总额、关键词占某国与某国占本国和某月占某年和占当季度分母错、
比某国卖得多的国家答参照国本身、买过关键词的国家/客户数忽略
关键词、买过N次客户销售额给人数、分数占比阈值被忽略、正序给
降序、除A和B外只否定一国或分组、平均每国给逐国列表、月均客户
数给总人数、连续N月最高给总额、没退过货客户数反答退过货人数、
退货多少钱给件数、1号客户过滤丢失给全量。合成小库核数值
(有效销售 360, France 130 / Germany 90 / UK 100)。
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
    path = tmp_path_factory.mktemp("db15") / "t.db"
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


def test_currency_and_threshold_units(db):
    assert ask(db, "销售额100英镑以上的国家")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0]]
    assert ask(db, "销售额超过£100的国家")[0] == [["France", 130.0]]
    assert ask(db, "销售额超过100元的国家")[0] == [["France", 130.0]]
    assert ask(db, "客单价30英镑以上的国家")[0] == [
        ["United Kingdom", 100.0], ["Unspecified", 40.0]]


def test_english_country_month_and_top(db):
    assert ask(db, "germany销售额")[0] == [[90.0]]
    assert ask(db, "United Kingdom销售额")[0] == [[100.0]]
    assert ask(db, "January销售额")[0] == [[50.0]]
    assert ask(db, "top3销售额国家")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0], ["Germany", 90.0]]
    with pytest.raises(NlParseError):
        rule_nl2sql("销售额top3")
    assert ask(db, "前5个国家")[0][0] == ["France", 130.0]


def test_invoice_and_customer_lookup(db):
    assert ask(db, "订单6金额")[0] == [["6", 100.0, 2]]
    assert ask(db, "发票号11金额")[0] == [["11", 40.0, 1]]
    assert ask(db, "订单号6买了什么")[0] == [
        ["BOX", 6, 10.0, 60.0], ["PACK", 4, 10.0, 40.0]]
    assert ask(db, "1号客户销售额")[0] == [[50.0]]
    assert ask(db, "客户1花了多少钱")[0] == [[50.0]]
    assert ask(db, "退货多少钱")[0] == [[-10.0]]


def test_time_forms(db):
    assert ask(db, "2011.01销售额")[0] == [[50.0]]
    assert ask(db, "周1销售额")[0] == [[20.0]]
    assert ask(db, "星期2销售额")[0] == [[170.0]]
    assert ask(db, "每半年销售额")[0] == [
        ["2010-H1", 40.0], ["2011-H1", 260.0], ["2011-H2", 60.0]]
    assert ask(db, "每两个月销售额")[0] == [
        ["2010-05", 40.0], ["2011-01", 85.0], ["2011-03", 175.0],
        ["2011-11", 60.0]]
    assert ask(db, "销售额最高的连续三个月")[0] == [["2011-03", 240.0]]


def test_share_denominators(db):
    assert ask(db, "HEART占法国销售额比例")[0] == [[90.0, 69.23]]
    assert ask(db, "法国占法国销售额比例")[0] == [[130.0, 100.0]]
    assert ask(db, "1月销售额占2011年比例")[0] == [[50.0, 15.63]]
    assert ask(db, "法国占海外比例")[0] == [[130.0, 50.0]]
    rows = ask(db, "法国占当季度销售额比例")[0]
    assert ["2011-Q1", 50.0, 20.83] in rows
    assert ask(db, "占比超过三分之一的国家")[0] == [
        ["France", 130.0, 36.11]]
    assert ask(db, "销售额占三分之一以上的国家")[0] == [
        ["France", 130.0, 36.11]]
    assert ask(db, "消费超过一半的客户")[0] == []


def test_cohort_and_keyword_counts(db):
    assert ask(db, "买过HEART的国家数")[0] == [[2]]
    assert ask(db, "多少客户买过HEART")[0] == [[4]]
    assert ask(db, "哪些国家买过HEART")[0] == [
        ["France", 90.0], ["Germany", 30.0]]
    assert ask(db, "只买过一次的客户销售额")[0] == [[65.0, 2]]
    assert ask(db, "买过两次的客户销售额")[0] == [[70.0, 2]]
    assert ask(db, "没退过货的客户数")[0] == [[4]]
    assert ask(db, "有退货的国家有几个")[0] == [[1]]


def test_compare_and_negation(db):
    assert ask(db, "哪个国家比法国卖得多")[0] == [["United Kingdom", 10]]
    # 并列时两行同值, 不任意只报一个
    assert sorted(ask(db, "法国和德国谁卖得多")[0]) == [
        ["France", 6], ["Germany", 6]]
    assert ask(db, "2011和2010哪个卖得多")[0] == [["2011", 25]]
    assert ask(db, "除法国和德国外销售额")[0] == [[140.0]]
    assert ask(db, "除了法国和德国之外的销售额")[0] == [[140.0]]
    assert ask(db, "各国销售额正序")[0][0] == ["Unspecified", 40.0]
    assert ask(db, "平均每国销售额")[0] == [[90.0]]
    assert ask(db, "月均客户数")[0] == [[1.17]]
