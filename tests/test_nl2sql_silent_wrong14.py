"""规则路径静默答错回归十四 (2026-12-19 探针审计)。

新句式探针约 110 题发现: 各国累计占比给逐月累计金额、累计客户数
把逐月 distinct 直接累加、前三客户占比逐行且分母只算可识别客户、
最大客户占比被「大客户」拒绝误伤、买N次客户数听不懂、购买次数/
订单行数分布给订单总数、一单一件订单占比给逐商品列表、消费区间
客户占比报错、具体年月/半年对比退化成全年、百分点给总额加 NULL、
两年几倍给总额、每周几叠加逐周维度、退货客户数误报多指标、
退过货客户占比只给人数、有效订单/取消金额占比报错、某国/买过
关键词客户占全部客户听不懂、首末单平均对比只给末单、首购/复购
订单占比给别的值、商品首末销售日听不懂、购买间隔最长给平均、
商品复购率给普通复购率、C开头订单给全部、描述为空给全部种类、
发票号最大给金额最大、每组第二给每组第一、年首年末/闰年过滤
丢失、集中度/帕累托/斜率/异常/优惠/免邮/汇率/回款等给总量冒充。
合成小库核数值 (有效销售 360, France 130 / Germany 90 / UK 100)。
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
    path = tmp_path_factory.mktemp("db14") / "t.db"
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


def test_cumulative_and_top_share(db):
    assert ask(db, "各国销售额累计占比")[0] == [
        ["France", 130.0, 36.11], ["United Kingdom", 100.0, 63.89],
        ["Germany", 90.0, 88.89], ["Unspecified", 40.0, 100.0]]
    # 累计客户按首购月去重: 3 月无新客户, 不再虚增
    assert ask(db, "累计客户数每月")[0] == [
        ["2010-06", 1], ["2011-01", 2], ["2011-02", 3],
        ["2011-03", 3], ["2011-04", 4], ["2011-11", 5]]
    # 前三客户合计占比分母含匿名订单的全部销售额
    assert ask(db, "前三客户销售额占比")[0] == [[195.0, 54.17]]
    assert ask(db, "最大客户销售额占比")[0] == [[85.0, 23.61]]
    # 无指标词的前三名国家占比仍逐行 (旧口径不回归)
    assert ask(db, "前三名国家占比")[0][0] == ["France", 130.0, 36.11]


def test_frequency_and_order_shape(db):
    assert ask(db, "买1次的客户有几个")[0] == [[2]]
    assert ask(db, "买2次的客户有几个")[0] == [[2]]
    assert ask(db, "购买次数分布")[0] == [[1, 2], [2, 2], [3, 1]]
    assert ask(db, "订单行数分布")[0] == [[1, 10], [2, 1]]
    assert ask(db, "一单只有一件商品的订单占比")[0] == [[7, 11, 63.64]]
    assert ask(db, "消费在50到100之间的客户占比")[0] == [[3, 5, 60.0]]
    assert ask(db, "同一客户同一天多单的次数")[0] == [[0, 0]]
    # 只买过一次占比走生命周期口径, 不被买N次计数抢走
    assert ask(db, "只买过一次的客户占比")[0] == [[5, 2, 40.0]]


def test_period_compare_and_points(db):
    assert ask(db, "2011年11月比2010年11月销售额增长多少")[0] == [
        [60.0, 0, 60.0, None]]
    assert ask(db, "2011年上半年比2010年上半年销售额")[0] == [
        ["2011年上半年", 260.0], ["2010年上半年", 40.0]]
    assert ask(db, "法国销售额占比2011年比2010年高几个百分点")[0] == [
        [40.63, 0.0, 40.63]]
    assert ask(db, "2011年销售额是2010年的几倍")[0] == [
        [320.0, 40.0, 8.0]]
    assert ask(db, "2011年第一天销售额")[0] == [[None]]
    assert ask(db, "2011年最后一天销售额")[0] == [[None]]
    assert ask(db, "闰年销售额")[0] == [[None]]


def test_return_and_customer_shares(db):
    assert ask(db, "退货客户数")[0] == [[1]]
    assert ask(db, "退过货的客户占比")[0] == [[5, 1, 20.0]]
    assert ask(db, "退货订单占比最高的国家")[0] == [["France", 16.67]]
    assert ask(db, "有效订单占比")[0] == [[11, 12, 91.67]]
    assert ask(db, "取消金额占比")[0] == [[10.0, 360.0, 2.78]]
    assert ask(db, "法国客户占全部客户比例")[0] == [[5, 3, 60.0]]
    assert ask(db, "买过HEART客户占全部客户比例")[0] == [[5, 4, 80.0]]
    assert ask(db, "C开头的订单数")[0] == [[1]]
    assert ask(db, "描述为空的商品数")[0] == [[0, 0]]
    assert ask(db, "发票号最大的订单")[0] == [["13", 10.0]]
    assert ask(db, "有订单的天数")[0] == [[11]]
    assert ask(db, "无订单的天数")[0] == [[512]]


def test_lifecycle_and_product_repeat(db):
    assert ask(db, "客户首单平均金额和末单平均金额对比")[0] == [
        [27.0, 24.0]]
    assert ask(db, "首购订单销售额占比")[0] == [[135.0, 37.5]]
    assert ask(db, "复购订单销售额占比")[0] == [[85.0, 23.61]]
    assert ask(db, "10001A首次销售日期")[0] == [
        ["2011-01-03 10:00:00"]]
    assert ask(db, "10001A最后销售日期")[0] == [
        ["2011-04-02 10:00:00"]]
    assert ask(db, "购买间隔最长的客户")[0] == [[2, 249.0]]
    # 同一客户重复买同一编码: 合成库无人重复, 不是普通复购率 60%
    assert ask(db, "商品复购率")[0] == [[5, 0, 0.0]]
    assert ask(db, "HEART商品复购率")[0] == [[4, 0, 0.0]]
    assert ask(db, "重复购买同一商品的客户数")[0] == [[5, 0, 0.0]]


def test_group_second_and_weekday(db):
    assert ask(db, "每个国家销量第二的商品")[0] == [
        ["France", "CUP", 1], ["Germany", "CUP", 1],
        ["United Kingdom", "PACK", 4]]
    assert ask(db, "每月销售额第二的国家")[0] == [
        ["2011-03", "Unspecified", 40.0]]
    assert ask(db, "每周几客单价最高")[0] == [["周二", 56.67]]
    assert ask(db, "交易额")[0] == [[360.0]]
    assert ask(db, "ARPU")[0] == [[44.0]]


def test_unsupported_not_faked(db):
    for q in ("销售额集中度", "客户消费帕累托", "销售额趋势斜率",
              "月销售额线性回归", "季节性指数", "异常订单",
              "销售额异常月份", "离群客户", "优惠金额", "免邮订单数",
              "汇率换算后销售额", "回款金额", "应收账款", "动销率",
              "售罄率", "净利率", "滚动30天销售额"):
        with pytest.raises(NlParseError):
            rule_nl2sql(q)
