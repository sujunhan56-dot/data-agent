"""规则路径静默答错回归十二 (2026-12-19 探针审计)。

新句式探针 156 题发现: 未入词表国家 (中国/捷克/冰岛/China) 与
境外/本地/双休/上班日/清晨/深夜被忽略给全量、2011年第1季度
直接 TypeError、2010-2011年只算末年、11年/二零一一年/最后30天
给全量、至多/没超过/未达到/以内/过百阈值忽略或反义、有几个月/
有几种不计数、所有商品截断前10、第2到第3名只给一行、前五名
以外合计给全部、谁买得最多给总量、每国消费最高客户按件数、
HEART卖给哪个客户丢关键词、嵌套极值给最大单笔、复购率阈值
国家给全量复购率、退货客户/件数占比报错、平均每天客户数给
逐日列表、heart/10001a 小写过滤丢失、名称以X开头给全部商品、
从没被退货商品答成被退货的、两裸月都下单只滤首月。合成小库
核数值 (有效销售 360, France 130 / Germany 90 / UK 100 /
Unspecified 40; 空集按既有语义为 None)。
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
    path = tmp_path_factory.mktemp("db12") / "t.db"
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


def test_country_coverage_and_synonyms(db):
    # 缺席国按过滤算为空, 不给全量 360
    assert ask(db, "中国销售额")[0] == [[None]]
    assert ask(db, "China销售额")[0] == [[None]]
    assert ask(db, "捷克销售额")[0] == [[None]]
    assert ask(db, "冰岛销售额")[0] == [[None]]
    assert ask(db, "境外销售额")[0] == [[260.0]]
    assert ask(db, "本地销售额")[0] == [[100.0]]
    assert ask(db, "双休日销售额")[0] == [[105.0]]
    assert ask(db, "上班日销售额")[0] == [[255.0]]
    assert ask(db, "深夜销售额")[0] == [[15.0]]
    assert ask(db, "清晨销售额")[0] == [[None]]


def test_time_forms(db):
    assert ask(db, "2011年第1季度销售额")[0] == [[240.0]]  # 曾崩溃
    assert ask(db, "2010-2011年销售额")[0] == [[360.0]]
    assert ask(db, "11年销售额")[0] == [[320.0]]
    assert ask(db, "二零一一年销售额")[0] == [[320.0]]
    assert ask(db, "最后30天销售额")[0] == [[60.0]]
    # 去年冬天按 2010 日历年的冬三月, 无数据为空不是所有年份冬季
    assert ask(db, "去年冬天销售额")[0] == [[None]]


def test_threshold_synonyms_and_counts(db):
    assert ask(db, "销售额至多50的国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "销售额没超过50的国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "销售额未达到100的国家")[0] == [
        ["Unspecified", 40.0], ["Germany", 90.0]]
    assert ask(db, "销售额在50元以内国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "销售额过百的国家有哪些")[0] == [["France", 130.0]]
    assert ask(db, "消费过百的客户有几个")[0] == [[0]]
    assert ask(db, "有几个月销售额超过50")[0] == [[2]]
    assert ask(db, "销量超过5的商品有几种")[0] == [[1]]


def test_all_rank_range_and_complement(db):
    rows, intent = ask(db, "所有商品销售额")
    assert len(rows) == 11 and intent["limit"] == 500  # 不截断前 10
    assert ask(db, "第2到第3名国家销售额")[0] == [
        ["United Kingdom", 100.0], ["Germany", 90.0]]
    assert ask(db, "末尾三名国家")[0] == [
        ["Unspecified", 40.0], ["Germany", 90.0],
        ["United Kingdom", 100.0]]
    assert ask(db, "前五名以外的国家销售额合计")[0] == [[0.0]]
    assert ask(db, "前两名以外的国家销售额合计")[0] == [[130.0]]


def test_who_and_nested(db):
    assert ask(db, "法国谁买得最多")[0] == [[1, 3]]
    assert ask(db, "HEART卖给哪个客户最多")[0] == [[2, 3, 30.0]]
    assert ask(db, "每个国家消费最高的客户")[0] == [
        ["France", 5, 60.0], ["Germany", 2, 85.0]]
    rows, _ = ask(db, "每个客户最常买的商品")
    assert [1, "HEART MUG", 2] in rows and len(rows) == 5
    assert ask(db, "销售额最高国家的订单数")[0] == [["France", 130.0, 5]]
    assert ask(db, "销售额第二大客户的订单数")[0] == [[5, 60.0, 1]]


def test_rates_shares_and_daily_customers(db):
    assert ask(db, "复购率超过50%的国家")[0] == [["France", 3, 2, 66.67]]
    assert ask(db, "退货客户占比")[0] == [[5, 1, 20.0]]
    assert ask(db, "退货件数占总件数比例")[0] == [[1, 26, 3.7]]
    assert ask(db, "平均每天客户数")[0] == [[0.82]]
    assert ask(db, "数据有多少行")[0] == [[12]]  # 有效销售明细行
    assert ask(db, "法国比德国多卖了几件")[0] == [[6, 6, 0.0]]
    assert ask(db, "法国客单价比德国高多少")[0] == [[26.0, 22.5, 3.5]]
    assert ask(db, "销售额不及德国一半的国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "销售额是法国两倍以上的国家")[0] == []


def test_keyword_case_and_prefix(db):
    assert ask(db, "heart销售额")[0] == [[120.0]]
    assert ask(db, "10001a销售额")[0] == [[60.0]]
    rows, _ = ask(db, "名称以HEART开头的商品销售额")
    assert {r[0] for r in rows} == {
        "HEART LATE", "HEART PLATE", "HEART MUG", "HEART"}
    assert ask(db, "名称以MUG结尾的商品销售额")[0] == [["HEART MUG", 20.0]]
    rows, _ = ask(db, "编码以1000开头的商品销售额")
    assert all(r[0] != "PACK" for r in rows)  # 10010J 不以 1000 开头


def test_sets_lists_and_refused(db):
    rows, _ = ask(db, "哪些商品从没被退货")
    assert len(rows) == 10 and all(r[0] != "HEART MUG" for r in rows)
    assert ask(db, "没有退货的国家有哪些")[0] == [
        ["United Kingdom", 100.0], ["Germany", 90.0],
        ["Unspecified", 40.0]]
    assert ask(db, "法国和德国都有的商品")[0] == [["CUP", 15.0]]
    assert ask(db, "卖到最多国家的商品")[0] == [["CUP", 2]]
    assert ask(db, "只卖给一个国家的商品数")[0] == [[7]]
    assert ask(db, "1月和2月都下单的客户数")[0] == [[0]]
    assert ask(db, "最近的3笔订单")[0][0] == [
        "10", "2011-11-05 10:00:00", 60.0]
    assert ask(db, "第一次购买的客户是谁")[0] == [
        [2, "2010-06-01 10:00:00"]]
    assert ask(db, "去掉最高月份后的平均月销售额")[0] == [[41.0]]
    for q in ("欧洲销售额", "亚洲销售额", "欧盟销售额", "英格兰销售额",
              "品类销售额排名", "类目销售额", "店铺销售额",
              "含税销售额", "销售额多少人民币", "销售额多少万元",
              "感恩节销售额", "复活节销售额", "中位国家销售额",
              "极差是多少", "销售额和订单数相关吗",
              "英国是不是卖得最多", "3月是销售额最高月份吗"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
