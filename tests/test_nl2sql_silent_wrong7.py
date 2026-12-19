"""规则路径静默答错回归七 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 不包括/排除/之外否定国家被忽略或反答、
法国或德国分组后只剩一国、一季度被当维度、季节/日期区间被忽略、
2011-12 退化成年、大前年答成前年、年内头/最后N月给全年、销售总额
听不懂、一共卖了多少钱答件数、订单总金额拆多指标、单均销售额给
总额、第二的/垫底/冠军/最赚钱/最受欢迎不解析、消费最强/花钱最少
客户维度被丢、数量大于5被当极值、一单超过N元/达到N以上阈值忽略、
买了N次以上/订单数至少N单给全部客户、无指标占比差值听不懂、
英国是其他国家几倍只列一行、逐月/按天/客户排行榜维度丢失、
只买一次给全部客户、没买过答成买过、买过某词客户销售额只算含词行、
活跃客户口径未定却给全部客户。合成小库核数值。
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
    path = tmp_path_factory.mktemp("db7") / "t.db"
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


def test_negated_and_or_countries(db):
    assert ask(db, "不包括英国的销售额")[0] == [[260.0]]
    assert ask(db, "排除英国和法国后销售额")[0] == [[130.0]]
    assert ask(db, "英国之外的销售额")[0] == [[260.0]]
    assert ask(db, "法国或德国的销售额")[0] == [[220.0]]


def test_time_forms(db):
    assert ask(db, "2011年一季度销售额")[0] == [[240.0]]
    assert ask(db, "春季销售额")[0] == [[175.0]]
    rows, _ = ask(db, "春夏秋冬销售额")
    assert sorted(rows, key=lambda r: r[1]) == [["夏季", 40.0],
                            ["秋季", 60.0], ["冬季", 85.0], ["春季", 175.0]]
    assert ask(db, "2011年3月1日到3月2日销售额")[0] == [[140.0]]
    assert ask(db, "3月1号到2号销售额")[0] == [[140.0]]
    assert ask(db, "2011-03销售额")[0] == [[155.0]]
    assert ask(db, "2011/03销售额")[0] == [[155.0]]
    assert ask(db, "大前年销售额")[0] == [[None]]      # 2008 年无数据
    assert ask(db, "2011年最后三个月销售额")[0] == [[60.0]]
    assert ask(db, "2011年头三个月销售额")[0] == [[240.0]]


def test_metric_aliases(db):
    assert ask(db, "销售总额是多少")[0] == [[360.0]]
    assert ask(db, "一共卖了多少钱")[0] == [[360.0]]
    assert ask(db, "订单总金额")[0] == [[360.0]]
    assert ask(db, "单均销售额")[0] == [[32.73]]
    assert ask(db, "平均售价")[0] == [[18.33]]
    assert ask(db, "退货件数")[0] == [[1]]
    assert ask(db, "客户总数")[0] == [[5]]
    assert ask(db, "商品总数")[0] == [[9]]  # 9 种 stock_code


def test_rank_and_superlative(db):
    assert ask(db, "销售额第二的国家")[0] == [["United Kingdom", 100.0]]
    assert ask(db, "销售额垫底的国家")[0] == [["Unspecified", 40.0]]
    assert ask(db, "销量冠军商品")[0] == [["BOX", 6]]
    assert ask(db, "最赚钱的国家")[0] == [["France", 130.0]]
    assert ask(db, "最受欢迎的商品")[0] == [["BOX", 6]]
    assert ask(db, "消费能力最强的客户")[0] == [[2, 85.0]]
    assert ask(db, "花钱最少的客户")[0] == [[3, 5.0]]
    assert ask(db, "买东西最多的客户")[0] == [[2, 5]]


def test_thresholds(db):
    assert ask(db, "数量大于5的订单数")[0] == [[1]]
    assert ask(db, "一单超过50元的订单数")[0] == [[2]]
    rows, _ = ask(db, "销售额达到100以上的国家")
    assert rows == [["France", 130.0], ["United Kingdom", 100.0]]
    assert ask(db, "买了3次以上的客户数")[0] == [[1]]
    assert ask(db, "订单数至少3单的客户数")[0] == [[1]]


def test_share_diff_multiple_defaults(db):
    assert ask(db, "法国占比多少")[0] == [[130.0, 36.11]]
    assert ask(db, "法国占了多少百分比")[0] == [[130.0, 36.11]]
    rows, _ = ask(db, "前三名国家占比")
    assert rows == [["France", 130.0, 36.11],
                    ["United Kingdom", 100.0, 27.78],
                    ["Germany", 90.0, 25.0]]
    assert ask(db, "法国比德国多卖多少")[0] == [[130.0, 90.0, 40.0]]
    rows, _ = ask(db, "2011年比2010年多多少")
    assert rows[0][2] == 280.0
    assert ask(db, "英国销售额是其他国家的几倍")[0] == [[100.0, 260.0, 0.38]]


def test_dimensions(db):
    rows, _ = ask(db, "逐月销售额")
    assert rows[0] == ["2010-06", 40.0] and ["2011-03", 155.0] in rows
    rows, _ = ask(db, "按天销售额")
    assert ["2011-03-01", 100.0] in rows
    rows, _ = ask(db, "客户销售额排行榜")
    assert rows[0] == [2, 85.0]


def test_customer_cohorts(db):
    assert ask(db, "只买一次的客户数")[0] == [[2]]
    assert ask(db, "没买过HEART的客户数")[0] == [[1]]
    assert ask(db, "买过HEART的客户销售额")[0] == [[215.0]]
    assert ask(db, "从没退货的客户数")[0] == [[4]]
    with pytest.raises(NlParseError):
        rule_nl2sql("活跃客户数")
