"""规则路径静默答错回归十一 (2026-12-19 探针审计)。

新句式探针约 90 题发现: 运费/信用卡/品牌/红色/爆款/新品/分层
给全量或商品榜冒充、每国最畅销/每月销量最高只给全局第一名、
两国复购率对比给合并值、比平均高给全列表、增速最快/环比下降/
增长率超阈值给全部月份、累计过半给累计列表、复购客户平均消费
给复购率、末次购买平均给总额、一天最多订单/最高一周给全量、
平均每季度/每年/每小时给逐期列表、每件平均售价给商品榜、
订单平均行数给订单总数、哪些国家/客户买过与订单明细听不懂或
给总数、非周末答成周末、非退货答成退货、HEART每月关键词过滤
丢失、过去半年给全量、客单价阈值被忽略、订单金额占比/区间
误报。合成小库核数值 (有效销售 360, France 130 / Germany 90 /
UK 100 / Unspecified 40)。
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
    path = tmp_path_factory.mktemp("db11") / "t.db"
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


def test_per_group_top1(db):
    assert ask(db, "每个国家最畅销的商品")[0] == [
        ["France", "HEART MUG", 2], ["Germany", "HEART PLATE", 3],
        ["United Kingdom", "BOX", 6], ["Unspecified", "THING", 4]]
    assert ask(db, "各国销量第一的商品")[0][0] == ["France", "HEART MUG", 2]
    rows, _ = ask(db, "每月销量最高的商品")
    assert ["2011-03", "BOX", 6] in rows and len(rows) == 6
    rows, _ = ask(db, "每个月订单最多的国家")
    assert ["2011-01", "France", 2] in rows
    assert ask(db, "各季度销售额最高的国家")[0] == [
        ["2010-Q2", "Germany", 40.0], ["2011-Q1", "United Kingdom", 100.0],
        ["2011-Q2", "France", 20.0], ["2011-Q4", "France", 60.0]]


def test_compare_and_lifecycle_avg(db):
    # France 可识别客户 3 人中 2 人复购; 英国订单匿名不计
    assert ask(db, "英国和法国谁的复购率高")[0] == [["France", 3, 2, 66.67]]
    assert ask(db, "复购客户平均消费")[0] == [[51.67]]   # 155/3
    assert ask(db, "一次性客户平均消费")[0] == [[32.5]]  # 65/2
    assert ask(db, "复购客户销售额占比")[0] == [[155.0, 43.06]]
    assert ask(db, "高频客户销售额占比")[0] == [[0.0, 0.0]]  # 空客群不给 NULL
    assert ask(db, "客户最后一次购买的平均金额")[0] == [[24.0]]


def test_avg_compare_and_growth_filters(db):
    assert ask(db, "比平均销售额高的月份")[0] == [["2011-03", 155.0]]
    assert ask(db, "高于平均水平的国家")[0] == [
        ["France", 130.0], ["United Kingdom", 100.0]]
    rows, _ = ask(db, "销售额在平均以上的商品")
    assert rows[0][1] == 60.0 and all(r[1] > 360 / 11 for r in rows)
    assert ask(db, "增速最快的月份")[0] == [["2011-03", 155.0, 35.0, 342.86]]
    assert ask(db, "涨幅最高的月份")[0] == [["2011-03", 155.0, 35.0, 342.86]]
    assert ask(db, "跌幅最大的月份")[0] == [["2011-04", 20.0, 155.0, -87.1]]
    assert ask(db, "环比下降的月份")[0] == [
        ["2011-02", 35.0, 50.0, -30.0], ["2011-04", 20.0, 155.0, -87.1]]
    rows, _ = ask(db, "增长率超过10%的月份")
    assert [r[0] for r in rows] == ["2011-01", "2011-03", "2011-11"]
    assert ask(db, "累计销售额达到一半的月份")[0] == [
        ["2011-03", 155.0, 280.0]]


def test_period_averages_and_aliases(db):
    assert ask(db, "平均每季度销售额")[0] == [[90.0]]    # 360/4 季
    assert ask(db, "平均每年销售额")[0] == [[180.0]]      # 360/2 年
    assert ask(db, "平均每小时销售额")[0] == [[32.73]]    # 360/11 小时桶
    assert ask(db, "每件商品平均售价")[0] == [[13.85]]    # 360/26 件
    assert ask(db, "平均每件价格")[0] == [[13.85]]
    assert ask(db, "加权平均价格")[0] == [[13.85]]
    assert ask(db, "订单平均行数")[0] == [[1.09]]         # 12 行/11 单
    assert ask(db, "平均每单行数")[0] == [[1.09]]
    assert ask(db, "连带率是多少")[0] == [[2.36]]         # 26 件/11 单
    assert ask(db, "商品种类最多的一单")[0] == [["6", 2]]
    assert ask(db, "购买种类最多的客户")[0] == [[2, 3]]
    rows, _ = ask(db, "一天最多有多少订单")
    assert rows[0][1] == 1  # 合成库每天至多 1 单, 不给总订单数 11
    assert ask(db, "销售额最高的一周")[0] == [["2011-W09", 155.0]]


def test_detail_lists(db):
    assert ask(db, "订单6包含什么")[0] == [
        ["10004D", "BOX", 6, 10.0, 60.0],
        ["10010J", "PACK", 4, 10.0, 40.0]]
    assert ask(db, "客户1买了什么")[0] == [
        ["PLAIN", 1, 30.0], ["HEART MUG", 2, 20.0]]
    assert ask(db, "哪些国家买过HEART")[0] == [
        ["France", 90.0], ["Germany", 30.0]]
    rows, _ = ask(db, "哪些客户买过HEART")
    assert rows[0] == [5, 60.0] and len(rows) == 4
    rows, _ = ask(db, "法国买过哪些商品")
    assert rows[0] == ["HEART LATE", 1, 60.0] and len(rows) == 5
    rows, _ = ask(db, "商品10001A卖给了哪些国家")
    assert {r[0] for r in rows} == {"France", "Germany"}


def test_negation_keyword_and_relative(db):
    assert ask(db, "非周末销售额")[0] == [[255.0]]
    assert ask(db, "非工作日销售额")[0] == [[105.0]]
    assert ask(db, "非退货订单数")[0] == [[11]]
    assert ask(db, "HEART每月销售额")[0] == [
        ["2011-01", 20.0], ["2011-02", 30.0],
        ["2011-04", 10.0], ["2011-11", 60.0]]
    assert ask(db, "过去半年销售额")[0] == [[60.0]]  # 相对最大日期 2011-11-05


def test_order_amount_thresholds(db):
    assert ask(db, "订单金额100以上的订单占比")[0] == [[1, 11, 9.09]]
    assert ask(db, "销售额在100到200之间的订单数")[0] == [[1]]
    assert ask(db, "客单价50以上的国家")[0] == [["United Kingdom", 100.0]]


def test_undefined_refused(db):
    for q in ("运费收入", "税费是多少", "信用卡支付订单数", "品牌销售额排名",
              "红色商品销售额", "爆款商品销售额", "新品销售额",
              "客户消费分层", "订单金额分布", "价格分布", "RFM分析",
              "增长最快的国家", "下降最快的商品"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
