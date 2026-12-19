"""规则路径静默答错回归十 (2026-12-19 探针审计)。

新句式探针约 100 题发现: 上中下旬/午夜/圣诞前一周被忽略给全量、
淡旺季/大额订单/零销量/长尾/第一周无定义给全量或销量榜、复购率
按月给全量、平均每周销售额给逐周列表、无指标哪个多对比听不懂、
早上晚上/今年去年/两年/双关键词对比给总额或只剩一段、增长率
最高月份被拒、10元以下占比逐商品列且分母只算过滤后、退货订单
占比/首购金额占比报错、跨国客户给全部客户、只在一个国家买过
给逐国列表、最早/最后一笔订单给订单总数、首单平均金额给总额、
负数量/零价格给全部订单/种类、平均订单金额最高的月份被单笔
极值分支抢答、怎么提高销售额给总额冒充建议。合成小库核数值。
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
    path = tmp_path_factory.mktemp("db10") / "t.db"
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


def test_aliases_and_weekly_avg(db):
    assert ask(db, "交易笔数")[0] == [[11]]
    # 平均每周此前给逐周列表; 360 / 6 个有销售的周
    assert ask(db, "平均每周销售额")[0] == [[60.0]]
    rows, _ = ask(db, "卖得最少的商品")
    assert rows[0][1] == 1  # 并列最低销量取一, 不给销量榜首


def test_time_filters_not_ignored(db):
    assert ask(db, "上旬销售额")[0] == [[360.0]]  # 合成库日期均在上旬
    assert ask(db, "中旬销售额")[0] == [[None]]   # 无中旬数据, 不给全量
    assert ask(db, "下旬销售额")[0] == [[None]]
    assert ask(db, "午夜订单数")[0] == [[0]]
    assert ask(db, "圣诞前一周销售额")[0] == [[None]]


def test_repeat_rate_by_month(db):
    assert ask(db, "复购率按月")[0] == [
        ["2010-06", 1, 0, 0.0], ["2011-01", 1, 0, 0.0],
        ["2011-02", 2, 1, 50.0], ["2011-03", 1, 1, 100.0],
        ["2011-04", 1, 0, 0.0], ["2011-11", 1, 0, 0.0]]


def test_compare_without_metric(db):
    assert ask(db, "上半年和下半年哪个多")[0] == [["上半年", 300.0]]
    assert ask(db, "早上和晚上对比")[0] == [["早上", 315.0], ["晚上", 15.0]]
    assert ask(db, "今年和去年哪个多")[0] == [["今年(2011)", 320.0]]
    assert ask(db, "2010年和2011年哪个多")[0] == [["2011年", 320.0]]
    assert ask(db, "12月和11月哪个多")[0] == [["11月", 60.0]]
    assert ask(db, "HEART与CUP销售额对比")[0] == [
        ["HEART", 120.0], ["CUP", 15.0]]


def test_growth_extreme_month(db):
    assert ask(db, "增长率最高的月份")[0] == [
        ["2011-03", 155.0, 35.0, 342.86]]
    assert ask(db, "增幅最大的月份")[0] == [
        ["2011-03", 155.0, 35.0, 342.86]]
    assert ask(db, "下降最多的月份")[0] == [
        ["2011-04", 20.0, 155.0, -87.1]]


def test_share_variants(db):
    assert ask(db, "退货订单占比")[0] == [[1, 12, 8.33]]
    assert ask(db, "首购金额占比")[0] == [[135.0, 37.5]]
    # 分母是总销售额 360, 不是 10 元以下商品合计 215
    assert ask(db, "10元以下商品销售额占比")[0] == [[215.0, 59.72]]


def test_customer_cohorts(db):
    assert ask(db, "跨国购买的客户数")[0] == [[0]]
    assert ask(db, "只在一个国家买过的客户数")[0] == [[5]]
    assert ask(db, "被最多客户买过的商品")[0] == [["CUP", 2]]
    assert ask(db, "最久没下单的客户")[0] == [[1, "2011-01-04 13:00:00"]]
    assert ask(db, "最近一次下单的客户")[0] == [[5, "2011-11-05 10:00:00"]]


def test_order_extremes_and_first_order(db):
    assert ask(db, "最早的一笔订单")[0] == [
        ["11", "2010-06-01 10:00:00", 40.0]]
    assert ask(db, "最后一笔订单")[0] == [
        ["10", "2011-11-05 10:00:00", 60.0]]
    assert ask(db, "首单平均金额")[0] == [[27.0]]
    assert ask(db, "平均购买周期")[0] == [[69.42]]
    assert ask(db, "平均订单金额最高的月份")[0] == [["2011-11", 60.0]]


def test_out_of_valid_sales_scope(db):
    assert ask(db, "负数量订单数")[0] == [[1, 1]]
    assert ask(db, "零价格商品数")[0] == [[0, 0]]
    assert ask(db, "销售额为0的订单")[0] == [[0]]


def test_undefined_refused(db):
    for q in ("淡季销售额", "旺季销售额", "大额订单数", "小额订单占比",
              "零销量商品", "滞销商品", "长尾商品占比", "第一周销售额",
              "2011年最后一周销售额", "访客数是多少", "点击量",
              "怎么提高销售额", "下个月能卖多少"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
