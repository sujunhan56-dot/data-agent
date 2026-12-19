"""规则路径静默答错回归九 (2026-12-19 探针审计)。

新句式探针约 100 题发现: 占几成/百分之多少丢百分比、周末/关键词
占比报错或逐商品列、前三商品占总比例给逐行、三国占比分母只算三国
恒合计 100%、退货金额占比报错; 周末/工作日、上下半年、两季、两裸月、
上月/上上月、两关键词、含/不含、有/无客户ID 对比给总额或合并;
单日/单月最高给总额、销售额破100阈值忽略、复购率/人均按国家给
全量、哪个月新客户最多被拒绝、销量最高商品单价被忽略、两国每月/
各国两年合并、翻倍给总额、平均复购间隔给复购率; 假设/农历节日/
天气/企业个人客户/利润成本库存/高价值忠诚等无字段口径给全量。
合成小库核数值。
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
    path = tmp_path_factory.mktemp("db9") / "t.db"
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


def test_share_variants(db):
    assert ask(db, "法国占了几成")[0] == [[130.0, 36.11]]
    assert ask(db, "法国销售额占总销售额的百分之多少")[0] == [[130.0, 36.11]]
    assert ask(db, "周末销售额占比")[0] == [[105.0, 29.17]]
    assert ask(db, "HEART类商品销售额占比")[0] == [[120.0, 33.33]]
    assert ask(db, "退货金额占销售额比例")[0] == [[10.0, 360.0, 2.78]]
    # 前三商品 (60+60+40) 占总比例是合计值; 前三名国家占比仍逐行
    assert ask(db, "销售额前三的商品占总销售额比例")[0] == [[44.44]]
    assert ask(db, "前三名国家占比")[0] == [
        ["France", 130.0, 36.11], ["United Kingdom", 100.0, 27.78],
        ["Germany", 90.0, 25.0]]
    # 指定三国分组占比分母是总量 360, 不是三国合计 320
    assert ask(db, "法国德国英国三国的销售额占比")[0] == [
        ["France", 130.0, 36.11], ["United Kingdom", 100.0, 27.78],
        ["Germany", 90.0, 25.0]]


def test_segment_compare(db):
    assert ask(db, "周末比工作日多卖多少")[0] == [[105.0, 255.0, -150.0]]
    assert ask(db, "上半年比下半年多多少")[0] == [[300.0, 60.0, 240.0]]
    assert ask(db, "一季度比二季度多多少")[0] == [[240.0, 60.0, 180.0]]
    assert ask(db, "三月比二月多卖多少")[0] == [[155.0, 35.0, 120.0]]
    # 12 月无数据空段按 0 计, 差值不为 NULL
    assert ask(db, "12月比11月销售额增长多少")[0] == \
        [[0, 60.0, -60.0, -100.0]]
    assert ask(db, "上个月比上上个月增长多少")[0] == \
        [[60.0, 0, 60.0, None]]
    assert ask(db, "HEART比CUP多卖多少")[0] == [[7, 2, 5.0]]
    assert ask(db, "HEART和CUP哪个卖得多")[0] == [["HEART", 7]]
    assert ask(db, "上午和下午哪个卖得多")[0] == [["上午", 24]]
    assert sorted(ask(db, "含HEART和不含HEART的销售额对比")[0]) == \
        [["不含HEART", 240.0], ["含HEART", 120.0]]
    assert sorted(ask(db, "有客户ID和没客户ID的销售额对比")[0]) == \
        [["无客户ID", 140.0], ["有客户ID", 220.0]]


def test_peak_threshold_and_country_rates(db):
    assert ask(db, "单日销售额最高是多少")[0] == [["2011-03-01", 100.0]]
    assert ask(db, "单月最高销售额")[0] == [["2011-03", 155.0]]
    assert ask(db, "销售额破100的月份")[0] == [["2011-03", 155.0]]
    assert ask(db, "复购率最高的国家")[0] == [["France", 3, 2, 66.67]]
    assert ask(db, "哪国人均消费最高")[0] == [["Germany", 45.0]]
    assert ask(db, "每个客户平均花多少钱")[0] == [[44.0]]
    assert ask(db, "销量最高的商品单价是多少")[0] == [["BOX", 6, 10.0]]
    # 各月新增均为 1, 并列取最早月份
    assert ask(db, "哪个月新客户最多")[0] == [["2010-06", 1]]
    assert ask(db, "平均复购间隔")[0] == [[69.42]]


def test_dual_dim_and_multiple(db):
    rows, _ = ask(db, "2011年法国和德国每月销售额对比")
    assert sorted(rows) == sorted([
        ["France", "2011-01", 50.0], ["France", "2011-04", 20.0],
        ["France", "2011-11", 60.0], ["Germany", "2011-02", 35.0],
        ["Germany", "2011-03", 15.0]])
    rows, _ = ask(db, "各国2011年和2010年销售额")
    assert sorted(rows) == sorted([
        ["France", "2011", 130.0], ["United Kingdom", "2011", 100.0],
        ["Germany", "2011", 50.0], ["Germany", "2010", 40.0],
        ["Unspecified", "2011", 40.0]])
    assert ask(db, "2011年销售额翻倍了吗")[0] == [[320.0, 40.0, 8.0]]
    with pytest.raises(NlParseError):
        rule_nl2sql("销售额翻了几倍")


def test_no_field_and_hypothetical_rejected(db):
    for q in ("如果价格涨10%销售额是多少", "春节销售额", "中秋节销售额",
              "儿童节销售额", "雨天销售额", "折扣商品销售额",
              "企业客户销售额", "个人客户销售额", "高价值客户数",
              "忠诚客户数", "利润最高的商品", "库存最多的商品",
              "转化率是多少", "留存率是多少", "跨年销售额",
              "圣诞节前后销售额", "连续三个月增长的月份"):
        if q == "儿童节销售额":
            # 固定日期 6 月 1 日, 当天无数据如实为空, 不是全量
            assert ask(db, q)[0] == [[None]]
            continue
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
