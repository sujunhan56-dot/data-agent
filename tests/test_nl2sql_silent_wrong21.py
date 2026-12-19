"""规则路径静默答错回归二十一 (2026-12-19 探针审计)。

新句式探针 219 题发现: 买过HEART客户平均消费只算含词行给 30
(实为客群全部消费人均 53.75)、复购/一次性客户名单给复购率汇总、
单笔金额最高前两单只给第一单、HEART销售额占德国比例分母是全期
总量给 8.33% (实 33.33%)、HEART占法国销量分子分母都错、未指定
国家给全部国家列表、客户平均购买商品种类数给全部种类数 9、
一单两种商品订单数给逐商品列表、含HEART或CUP销售额只剩 CUP、2011年/3月以外答成该期间
本身、首单金额最高客户给平均首单、平均末单金额给总销售额、
4月比3月下降只给 4 月值、最大一单占比不给百分比、单价最高
订单给金额最大订单、金额最小一行给总额、HEART逐月销量关键词
丢失给全量逐月、618销售额给全量、平均每单退货件数/每100单
退货给退货件数冒充、人均订单金额给双值、单均消费/笔均金额/
户均订单数给总额、CUP平均单价关键词丢失给全量均价、所有商品
平均单价给逐商品列表、退货订单的平均金额/有退货记录客户数
报多指标、不含退货订单数给双指标行; 最近/最早卖出商品、第一/
最后一个下单客户、订单数第二客户、数量阈值行数、数据月份天数、
客户买了几件/在哪个国家、某国卖过哪些商品、关键词与年月客户
名单、双关键词一共卖几件、有客户ID订单占比、最大最小倍数
听不懂或报错。合成小库核数值 (有效销售 360, France 130 /
Germany 90 / UK 100, 可识别客户消费 220, 订单 11)。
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
    path = tmp_path_factory.mktemp("db21") / "t.db"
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


def test_cohort_and_lists(db):
    # HEART 买家 1/2/4/5 全部消费 215/4, 此前只算含词行 120/4=30
    assert ask(db, "买过HEART的客户平均消费")[0] == [[53.75]]
    assert ask(db, "没买过HEART的客户平均消费")[0] == [[5.0]]
    assert ask(db, "复购客户名单")[0] == [
        [2, 3, 85.0], [1, 2, 50.0], [4, 2, 20.0]]
    assert ask(db, "一次性客户名单")[0] == [[5, 1, 60.0], [3, 1, 5.0]]
    assert ask(db, "HEART的客户名单")[0] == [
        [5, 60.0], [2, 30.0], [1, 20.0], [4, 10.0]]
    assert ask(db, "3月客户名单")[0] == [[2, 1, 15.0]]
    assert ask(db, "德国卖过哪些商品")[0] == [
        ["OLD", 1, 40.0], ["HEART PLATE", 3, 30.0],
        ["POST", 1, 15.0], ["CUP", 1, 5.0]]


def test_negation_and_unspecified(db):
    # 以外此前答成该期间本身
    assert ask(db, "2011年以外的销售额")[0] == [[40.0]]
    assert ask(db, "3月以外的销售额")[0] == [[205.0]]
    assert ask(db, "法国以外的销售额")[0] == [[230.0]]
    assert ask(db, "未指定国家的销售额")[0] == [[40.0]]
    assert ask(db, "618销售额")[0] == [[None]]  # 6月18日无销售, 不给全量
    assert ask(db, "不含退货的订单数")[0] == [[11]]


def test_share_denominators(db):
    # 分母是德国销售额 90, 不是全期 360
    assert ask(db, "HEART销售额占德国销售额的比例")[0] == [[30.0, 33.33]]
    # HEART 在法国销量 4 / 法国总销量 6
    assert ask(db, "HEART占法国销量的比例")[0] == [[4.0, 66.67]]
    assert ask(db, "最大一单占总销售额的比例")[0] == [["6", 100.0, 27.78]]
    assert ask(db, "有客户ID的订单占比")[0] == [[9, 81.82]]


def test_keyword_cross(db):
    assert ask(db, "HEART逐月销量")[0] == [
        ["2011-01", 2], ["2011-02", 3], ["2011-04", 1], ["2011-11", 1]]
    assert ask(db, "含HEART或CUP的销售额")[0] == [[135.0]]
    assert ask(db, "HEART和CUP一共卖了几件")[0] == [[9]]
    assert ask(db, "CUP平均单价")[0] == [[7.5]]
    assert ask(db, "HEART单价平均多少")[0] == [[22.5]]
    assert ask(db, "所有商品平均单价")[0] == [[18.33]]


def test_first_last_and_extremes(db):
    assert ask(db, "首单金额最高的客户")[0] == [[5, "10", 60.0]]
    assert ask(db, "末单金额最低的客户")[0] == [[3, "4", 5.0]]
    assert ask(db, "平均末单金额")[0] == [[24.0]]
    assert ask(db, "平均首单金额")[0] == [[27.0]]
    assert ask(db, "最近卖出的商品")[0] == [
        ["HEART LATE", "2011-11-05 10:00:00"]]
    assert ask(db, "最早卖出的商品")[0] == [["OLD", "2010-06-01 10:00:00"]]
    assert ask(db, "第一个下单的客户")[0] == [[2, "2010-06-01 10:00:00"]]
    assert ask(db, "最后一个下单的客户")[0] == [[5, "2011-11-05 10:00:00"]]
    assert ask(db, "单价最高的订单")[0] == [["10", "HEART LATE", 60.0]]
    assert ask(db, "金额最小的一行")[0] == [["CUP", "4", 5.0]]
    assert ask(db, "单笔金额最高的前两单")[0] == [["6", 100.0], ["10", 60.0]]
    assert ask(db, "订单数第二的客户")[0] == [[1, 2]]


def test_compare_and_ratio(db):
    assert ask(db, "4月比3月销售额下降多少")[0] == [
        [20.0, 155.0, -135.0, -87.1]]
    assert ask(db, "3月销售额是2月的几倍")[0] == [[155.0, 35.0, 4.43]]
    assert ask(db, "最大订单金额是最小订单金额的几倍")[0] == [
        [100.0, 5.0, 20.0]]
    assert ask(db, "最高消费客户是最低消费客户的几倍")[0] == [
        [85.0, 5.0, 17.0]]


def test_counts_and_averages(db):
    assert ask(db, "数量超过3的行数")[0] == [[3]]
    assert ask(db, "数据里有几个月份")[0] == [[6]]
    assert ask(db, "数据里有几天有销售")[0] == [[11]]
    assert ask(db, "数据从开始到结束多少天")[0] == [[522]]
    assert ask(db, "一单买了两种商品的订单有几单")[0] == [[1]]
    assert ask(db, "客户平均购买商品种类数")[0] == [[1.8]]
    assert ask(db, "客户2买了几件")[0] == [[5]]
    assert ask(db, "客户2在哪个国家")[0] == [["Germany", 3]]
    assert ask(db, "单均消费")[0] == [[32.73]]
    assert ask(db, "笔均金额")[0] == [[32.73]]
    assert ask(db, "户均订单数")[0] == [[1.8]]
    assert ask(db, "人均订单金额")[0] == [[44.0]]


def test_returns(db):
    assert ask(db, "退货订单的平均金额")[0] == [[-10.0]]
    assert ask(db, "有退货记录的客户数")[0] == [[1]]
    # 退货 1 件 / 全部 12 单; 每100单退货 1/12
    assert ask(db, "平均每单退货件数")[0] == [[0.08]]
    assert ask(db, "每100单退货几单")[0] == [[8.33]]


def test_rejected_not_total(db):
    for q in ("三国以外销售额", "利润率最高的商品", "客户平均年龄",
              "哪个渠道销售额最高", "为什么法国卖得最多"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
