"""规则路径静默答错回归二 (2026-12-18 22:04 探针审计)。

新句式探针发现: 「除法国外」答成非英国、「第二高」给前 10 名、
「从低到高」仍降序、具体日期退化整月、最近一周/昨天给全量、
单价区间被忽略、大于等于阈值被忽略、匿名/未知国家无过滤、
每月增长率只给绝对值、中位数/标准差/前10% 用均值总量冒充等。
合成小库逐项核对数值, 不依赖真实 retail.db。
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
]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db2") / "t.db"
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


def test_negated_country_any(db):
    # 此前只认英国: 「除法国外」会被答成非英国 (125), 正确是非法国 175
    assert ask(db, "除法国外销售额")[0] == [[175.0]]
    assert ask(db, "非法国客户销售额")[0] == [[175.0]]
    assert ask(db, "除英国外销售额")[0] == [[125.0]]
    assert ask(db, "海外销售额")[0] == [[125.0]]


def test_rank_nth_and_sort_direction(db):
    assert ask(db, "销售额第二高的国家")[0] == [["France", 50.0]]
    assert ask(db, "排名第三的国家销售额")[0] == [["Unspecified", 40.0]]
    rows, _ = ask(db, "各国销售额从低到高排名")
    assert [r[0] for r in rows] == ["Germany", "Unspecified",
                                     "France", "United Kingdom"]
    # 第三季度不是排名, 不能被 _rank 误吃
    assert ask(db, "2011年第一季度销售额")[0] == [[225.0]]


def test_specific_date_and_recent_days(db):
    assert ask(db, "2011年3月1日的销售额")[0] == [[100.0]]  # 不是整月 140
    assert ask(db, "2011年圣诞节销售额")[0] == [[None]]
    # 相对数据集最大日期 2011-03-02
    assert ask(db, "最近一周销售额")[0] == [[140.0]]
    assert ask(db, "最近7天销售额")[0] == [[140.0]]
    assert ask(db, "昨天销售额")[0] == [[100.0]]


def test_price_filter_and_threshold_ops(db):
    rows, _ = ask(db, "单价在10到20英镑之间的商品销售额")
    assert {r[0]: r[1] for r in rows} == {"BOX": 100.0, "THING": 40.0,
                                          "HEART PLATE": 30.0,
                                          "HEART MUG": 20.0}
    rows, _ = ask(db, "单价超过10的商品销售额")
    assert rows == [["PLAIN", 30.0]]
    # 客单价/平均单价的阈值是分组 HAVING, 不是行级 price 过滤
    sql, _ = rule_nl2sql("客单价超过100的国家")
    assert "HAVING" in sql and "> 100" in sql and "HAVING value" not in sql  # PG 不认 HAVING 输出别名 and "price > 100" not in sql
    rows, _ = ask(db, "销售额大于等于50的国家")
    assert {r[0] for r in rows} == {"United Kingdom", "France"}
    rows, _ = ask(db, "销售额大于50的国家")
    assert {r[0] for r in rows} == {"United Kingdom"}


def test_anonymous_and_unknown_country(db):
    assert ask(db, "匿名订单销售额")[0] == [[2, 140.0]]
    assert ask(db, "未知国家销售额")[0] == [[40.0]]
    rows, _ = ask(db, "没有客户ID的订单占比")
    assert rows[0][0] == 2 and rows[0][1] == pytest.approx(33.33)


def test_growth_and_share_total(db):
    rows, _ = ask(db, "2011年每月销售额增长率")
    assert rows == [["2011-01", 50.0, None, None],
                    ["2011-02", 35.0, 50.0, -30.0],
                    ["2011-03", 140.0, 35.0, 300.0]]
    with pytest.raises(NlParseError):  # 无周期增长率不猜
        rule_nl2sql("销售额增长率")
    rows, _ = ask(db, "前两大国家销售额占比合计")
    assert rows[0][0] == pytest.approx(66.67, abs=0.02)


def test_misc_phrasings(db):
    assert ask(db, "取消的订单数")[0] == [[1]]
    assert ask(db, "每个客户平均购买几次")[0] == [[1.33]]
    rows, _ = ask(db, "各月销售额")
    assert [r[0] for r in rows] == ["2011-01", "2011-02", "2011-03"]
    rows, _ = ask(db, "卖得最差的商品")
    assert rows[0][1] == 1


def test_unsupported_explicitly_rejected(db):
    for q in ("中位数客单价", "销售额的标准差", "销售额前10%国家",
              "销售额最高的前5个商品和最低的5个",
              "老客户占比", "新客户占比"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
