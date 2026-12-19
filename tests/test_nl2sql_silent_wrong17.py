"""规则路径静默答错回归十七 (2026-12-19 探针审计)。

新句式探针约 130 题发现: 两国复购率差值给全量复购率、按复购率
排序国家给全量、两段对比段顺序固定 (下半年比上半年/晚上比早上
差值符号反)、HEART是CUP几倍听不懂、最高比最低一律拒绝、法国是
德国百分之多少给占比列表、新增客户占比只给人数、占比/平均阈值
问有几个给列表、消费超过平均客户数给双指标总额、客户首末购买
日期与发票行数件数听不懂、以HEART开头过滤丢失、含HEART但不含
MUG只剩否定、不含HEART也不含CUP只剩最后一个、除了法国德国
否定丢失、三国以外给全量、1月2月3月合计只取首月、含退货与
不含退货对比报多指标、本周/上周/明天被忽略给全量、之后/之前
后缀被忽略答该期间本身、逐年/逐季/逐周维度丢失、中文金额阈值
(一万五/十万/五十) 被忽略、top 10商品听不懂、倒数十名给降序、
供应商/员工/广告/非工作时间等无字段给全量。合成小库核数值
(有效销售 360, France 130 / Germany 90 / UK 100, 净额 350)。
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
    path = tmp_path_factory.mktemp("db17") / "t.db"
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


def test_repeat_rate_diff_and_sort(db):
    assert ask(db, "法国复购率比德国高多少")[0] == [[66.67, 50.0, 16.67]]
    assert ask(db, "按复购率排序国家")[0] == [
        ["France", 3, 2, 66.67], ["Germany", 2, 1, 50.0]]
    assert ask(db, "退货率超过10%的国家有几个")[0] == [[1]]


def test_segment_order_follows_question(db):
    assert ask(db, "下半年比上半年销售额增长多少")[0] == [
        [60.0, 300.0, -240.0, -80.0]]
    assert ask(db, "晚上比早上订单数多多少")[0] == [[1, 9, -8.0]]
    assert ask(db, "工作日比周末销售额多多少")[0] == [[255.0, 105.0, 150.0]]


def test_multiple_and_percent_of(db):
    assert ask(db, "HEART是CUP的几倍")[0] == [[7, 2, 3.5]]
    assert ask(db, "法国销售额是德国的百分之多少")[0] == [
        [130.0, 90.0, 144.44]]
    assert ask(db, "2011年销售额是2010年的百分之多少")[0] == [
        [320.0, 40.0, 800.0]]
    assert ask(db, "销售额最高月份比最低月份多多少")[0] == [
        ["2011-03", 155.0, "2011-04", 20.0, 135.0]]
    assert ask(db, "销售额最高国家比最低国家多多少")[0] == [
        ["France", 130.0, "Unspecified", 40.0, 90.0]]


def test_share_and_count_questions(db):
    assert ask(db, "新增客户占全部客户比例")[0] == [[5, 5, 100.0]]
    assert ask(db, "2011年新增客户占比")[0] == [[4, 5, 80.0]]
    assert ask(db, "占比超过10%的国家有几个")[0] == [[4]]
    assert ask(db, "销售额超过平均值的月份有几个")[0] == [[1]]
    assert ask(db, "低于平均值的国家有几个")[0] == [[1]]
    assert ask(db, "消费超过平均值的客户数")[0] == [[3]]
    assert ask(db, "单价超过平均单价的商品数")[0] == [[3]]


def test_customer_and_invoice_details(db):
    assert ask(db, "客户1第一次购买日期")[0] == [
        [1, "2011-01-03 10:00:00"]]
    assert ask(db, "客户1最后一次购买日期")[0] == [
        [1, "2011-01-04 13:00:00"]]
    assert ask(db, "发票6有几行")[0] == [["6", 2, 10]]
    assert ask(db, "发票6有几件")[0] == [["6", 2, 10]]


def test_keyword_filters(db):
    assert ask(db, "以HEART开头的商品销售额")[0] == [
        ["HEART LATE", 60.0], ["HEART PLATE", 30.0],
        ["HEART MUG", 20.0], ["HEART", 10.0]]
    assert ask(db, "含HEART但不含MUG销售额")[0] == [[100.0]]
    assert ask(db, "HEART但不含MUG销售额")[0] == [[100.0]]
    assert ask(db, "不含HEART也不含CUP销售额")[0] == [[225.0]]
    assert ask(db, "除了法国德国销售额")[0] == [[140.0]]


def test_time_filters(db):
    assert ask(db, "1月2月3月合计销售额")[0] == [[240.0]]
    assert ask(db, "1月和2月销售额")[0] == [[85.0]]
    # 本周/上周按数据集最大日期 2011-12-09 推算, 合成库无该周数据
    assert ask(db, "本周销售额")[0] == [[None]]
    assert ask(db, "上周订单数")[0] == [[0]]
    assert ask(db, "2011年3月1日之后销售额")[0] == [[135.0]]
    assert ask(db, "2011年3月1日之前销售额")[0] == [[125.0]]
    assert ask(db, "2011年3月之后销售额")[0] == [[80.0]]
    assert ask(db, "3月以后销售额")[0] == [[120.0]]
    assert ask(db, "2011年以后销售额")[0] == [[None]]
    assert ask(db, "2011年之前销售额")[0] == [[40.0]]
    assert ask(db, "2011年以来销售额")[0] == [[320.0]]
    assert ask(db, "逐年销售额")[0] == [["2010", 40.0], ["2011", 320.0]]
    assert ask(db, "逐季销售额")[0][0] == ["2010-Q2", 40.0]
    assert len(ask(db, "逐周销售额")[0]) == 6


def test_compare_and_threshold_forms(db):
    assert ask(db, "含退货和不含退货销售额对比")[0] == [[350.0, 360.0]]
    assert ask(db, "不含退货和含退货销售额对比")[0] == [[360.0, 350.0]]
    assert ask(db, "有效订单和取消订单对比")[0] == [[11, 1]]
    assert ask(db, "销售额超过一万五的国家")[0] == []
    assert ask(db, "销售额超过十万的国家")[0] == []
    assert ask(db, "销售额超过五十的国家")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0], ["Germany", 90.0]]
    assert len(ask(db, "top 10商品")[0]) == 10
    assert ask(db, "倒数二名国家销售额")[0] == [
        ["Unspecified", 40.0], ["Germany", 90.0]]


def test_rejected_not_total(db):
    for q in ("三国以外销售额", "供应商销售额", "员工销售额",
              "广告投放金额", "非工作时间订单数", "明天销售额",
              "下周销售额", "客流量", "现金流"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
