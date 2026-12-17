"""边界用例: SQL guard 的 LIMIT/字面量边界、图表推断回退、结论模板分支。

与 test_core.py 的主路径用例互补, 全部为纯函数测试, 不依赖 retail.db。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chart import chart_spec
from app.conclusion import conclude
from app.nl2sql import rule_nl2sql
from app.sql_guard import SqlRejected, validate_sql


# ---------- SQL guard 边界 ----------
def test_guard_limit_boundary():
    # 恰好 500 不改写; 501 封顶到 500; 末尾分号允许且被去掉
    assert validate_sql(
        "SELECT country FROM transactions LIMIT 500").endswith("LIMIT 500")
    assert validate_sql(
        "SELECT country FROM transactions LIMIT 501").endswith("LIMIT 500")
    assert validate_sql(
        "SELECT country FROM transactions LIMIT 10 OFFSET 5;") == \
        "SELECT country FROM transactions LIMIT 10 OFFSET 5"


def test_guard_forbidden_word_inside_string_literal():
    # 禁止词只按标识符判定: 出现在字符串字面量里是普通过滤值, 应放行
    assert validate_sql(
        "SELECT country FROM transactions WHERE country = 'Delete'")
    assert validate_sql(
        "SELECT country FROM transactions "
        "WHERE description LIKE '%DROP%'")
    # 双引号标识符同样过白名单: 合法列放行, 未知列拒绝
    assert validate_sql('SELECT "country" FROM transactions')
    with pytest.raises(SqlRejected):
        validate_sql('SELECT "password" FROM transactions')


def test_rule_product_keyword_like_escaping():
    # 商品关键词里的 % 必须转义, 否则会变成 LIKE 通配符扩大匹配范围
    sql, _ = rule_nl2sql('包含"A%B"的商品销售额')
    assert r"LIKE '%A\%B%' ESCAPE '\'" in sql
    assert validate_sql(sql)  # 生成 SQL 仍须过同一套安全校验


# ---------- 图表推断回退 ----------
def test_chart_spec_fallbacks():
    # 空结果 / 第二列非数值 / 含 None 都退回 table, 不硬凑图表
    assert chart_spec([], [])["type"] == "table"
    assert chart_spec(["revenue"], [])["type"] == "table"
    assert chart_spec(["country", "note"], [["France", "x"]])["type"] == "table"
    assert chart_spec(["country", "revenue"],
                      [["France", None]])["type"] == "table"
    # 标签不全是 YYYY-MM 时即使首列叫 month 也只能画 bar, 不能误判 line
    assert chart_spec(["month", "revenue"],
                      [["2011-01", 1], ["total", 2]])["type"] == "bar"
    # 单行两列是类别排名, 不是 KPI (KPI 只认 1 行 1 列)
    assert chart_spec(["country", "revenue"], [["France", 1]])["type"] == "bar"


# ---------- 结论模板分支 ----------
def test_conclusion_share_pct_and_decline():
    # 有 share_pct 第三列时同时给出返回行占比与全量占比
    text = conclude(["country", "revenue", "share_pct"],
                    [["United Kingdom", 90.0, 85.5], ["France", 10.0, 9.5]],
                    {"metric": "销售额占比"})
    assert "占返回行合计的 90.0%" in text and "全量占比 85.50%" in text
    # 时间序列首尾下降时方向词与百分比都要对
    text = conclude(["month", "revenue"],
                    [["2011-01", 200.0], ["2011-02", 100.0]],
                    {"metric": "销售额"})
    assert "峰值在 2011-01" in text and "下降 50.0%" in text


def test_conclusion_single_row_multi_col_and_non_numeric():
    # 单行多列 (如复购率三列) 逐列陈述, 不套排名/趋势模板
    text = conclude(["customers", "repeat_customers", "repeat_rate_pct"],
                    [[100, 40, 40.0]])
    assert "customers=100" in text and "repeat_rate_pct=40.00" in text
    # 第二列非数值时只报行数, 不编造最高/占比
    assert conclude(["country", "note"],
                    [["France", "x"], ["Germany", "y"]]) == "共返回 2 行结果。"
