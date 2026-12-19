"""规则路径静默答错回归五 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 单个星期几过滤丢失 (周六给全量、星期天给
逐星期列表)、净销售额给毛额/扣除退货被误报多指标、单笔最大订单给
订单数+总销售额、回头客/买过N次客户销售额给复购率占比、区间 HAVING
与占比阈值被忽略、口语数量/价格阈值 (10件以上/不足5件/不到10元)
被忽略、半夜/双十一等固定日期无过滤、件单价/笔单价/花钱最多/
买得最频繁不解析。无字段口径 (节假日/批发/会员/城市/月初/老客户/
沉睡客户/贡献X%) 明确拒绝。合成小库逐项核对数值。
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
    ("4", "10003C", "CUP", 1, "2011-02-06 19:00:00", 5, 3, "Germany", 5),
    ("C5", "10001A", "HEART MUG", -1, "2011-02-07 10:00:00", 10, 1, "France", -10),
    ("6", "10004D", "BOX", 10, "2011-03-01 15:00:00", 10, None,
     "United Kingdom", 100),
    ("7", "10005E", "THING", 4, "2011-03-02 09:00:00", 10, None,
     "Unspecified", 40),
    ("9", "10007G", "POST", 1, "2011-03-03 23:00:00", 15, 2, "Germany", 15),
    ("10", "10008H", "LATE", 1, "2011-11-05 10:00:00", 60, 5, "France", 60),
    ("11", "10009I", "OLD", 1, "2010-06-01 10:00:00", 40, 6, "Germany", 40),
]
# 有效销售合计 340 (France 110 / Germany 90 / UK 100 / Unspecified 40),
# 退货 -10, 净额 330; 客户1/2 各 2 单, 客户3/5/6 各 1 单


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db5") / "t.db"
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


def test_net_sales_and_aliases(db):
    assert ask(db, "净销售额")[0] == [[330.0]]        # 此前给毛额 340
    assert ask(db, "扣除退货后销售额")[0] == [[330.0]]
    assert ask(db, "含退货的销售额")[0] == [[330.0]]
    assert ask(db, "取消订单金额")[0] == [[-10.0]]
    assert ask(db, "件单价")[0] == [[14.17]]           # 340/24 件
    assert ask(db, "笔单价")[0] == [[37.78]]           # 340/9 单
    assert ask(db, "出货量")[0] == [[24]]


def test_customer_superlatives(db):
    assert ask(db, "哪个客户花钱最多")[0] == [[5, 60.0]]
    rows, intent = ask(db, "买得最频繁的客户")
    assert intent["dimension"] == "客户" and rows[0][1] == 2
    assert ask(db, "客户1买了几次")[0] == [[2]]


def test_biggest_single_order(db):
    assert ask(db, "单笔最大订单金额")[0] == [["6", 100.0]]
    assert ask(db, "最大一笔订单")[0] == [["6", 100.0]]
    assert ask(db, "金额最大的一单")[0] == [["6", 100.0]]


def test_range_and_share_threshold(db):
    assert ask(db, "销售额在50到100之间的国家")[0] == \
        [["United Kingdom", 100.0], ["Germany", 90.0]]
    rows, _ = ask(db, "订单数在2到5之间的客户")
    assert sorted(rows) == [[1, 2], [2, 2]]
    rows, _ = ask(db, "销售额占比超过30%的国家")
    assert len(rows) == 1 and rows[0][0] == "France"
    assert ask(db, "销售额占比超过一半的国家")[0] == []


def test_colloquial_thresholds(db):
    assert ask(db, "数量10件以上的销售额")[0] == [[100.0]]
    assert ask(db, "至少买10件的订单数")[0] == [[1]]
    assert ask(db, "不足5件的销售额")[0] == [[240.0]]
    assert ask(db, "不到10元的商品销售额")[0] == [["CUP", 5.0]]
    assert ask(db, "买3件以上的客户数")[0] == [[2]]    # 客户1共3件/客户2共4件


def test_weekday_and_fixed_dates(db):
    assert ask(db, "周六销售额")[0] == [[90.0]]        # 此前给全量 340
    assert ask(db, "星期天销售额")[0] == [[5.0]]       # 此前给逐星期列表
    assert ask(db, "礼拜一销售额")[0] == [[20.0]]
    assert ask(db, "半夜销售额")[0] == [[15.0]]        # 23 点一单
    sql, _ = rule_nl2sql("双十一销售额")
    assert "2011-11-11" in sql                          # 此前无过滤给全量
    sql, _ = rule_nl2sql("情人节销售额")
    assert "2011-02-14" in sql


def test_lifecycle_revenue_and_counts(db):
    assert ask(db, "回头客销售额")[0] == [[95.0]]      # 此前给复购率三列
    assert ask(db, "买过两次以上的客户销售额")[0] == [[95.0]]
    assert ask(db, "只买过一次的客户数")[0] == [[3]]
    assert ask(db, "首购客户数")[0] == [[5]]


def test_explicit_rejections(db):
    for q in ("节假日销售额", "批发销售额", "会员销售额", "城市销售额",
              "月初销售额", "老客户销售额", "新客户销售额", "沉睡客户数",
              "贡献80%销售额的国家有哪些", "线上销售额", "男性客户销售额"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
