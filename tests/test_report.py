import csv
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.report import MAX_ROWS, render_csv, render_html, render_markdown


def sample_result(**overrides):
    result = {
        "question": "销售额最高的2个国家",
        "resolved_question": "2011年销售额最高的2个国家",
        "conclusion": "United Kingdom 销售额最高, 为 £8,000。",
        "sql": "SELECT country, SUM(revenue) AS revenue FROM transactions "
               "GROUP BY country ORDER BY revenue DESC LIMIT 2",
        "columns": ["country", "revenue"],
        "rows": [["United Kingdom", 8000.0], ["Germany", 2000.0]],
        "citations": [{"citation": "[销售额口径]",
                       "chunk": "销售额等于 quantity 乘以 price。"}],
        "verification": [
            {"check": "readonly_select", "pass": True,
             "detail": "sql_guard 复检通过"},
            {"check": "result_nonempty", "pass": False, "detail": "示例未通过"},
        ],
        "analysis": {"row_count": 2,
                     "numeric": {"revenue": {"count": 2, "mean": 5000.0,
                                              "median": 5000.0,
                                              "min": 2000.0, "max": 8000.0}}},
        "trace": [{"agent": "planner", "status": "ok", "ms": 1.5},
                  {"agent": "sql", "status": "ok", "ms": 12}],
        "engine": "rule",
    }
    result.update(overrides)
    return result


# ---------- 三格式内容 ----------

def test_markdown_content():
    md = render_markdown(sample_result())
    assert md.startswith("# 数据分析报告")
    assert "销售额最高的2个国家" in md
    assert "解析后问题: 2011年销售额最高的2个国家" in md
    assert "United Kingdom 销售额最高" in md
    assert "| country | revenue |" in md
    assert "| United Kingdom | 8000.0 |" in md
    assert "```sql" in md and "SELECT country" in md
    assert "[销售额口径]" in md and "quantity 乘以 price" in md
    assert "readonly_select" in md and "sql_guard 复检通过" in md
    assert "[通过]" in md and "[未通过]" in md
    assert "生成时间" in md and "UCI Online Retail II" in md
    assert "口径说明" in md and "GBP" in md
    assert "引擎: rule" in md
    assert "planner" in md  # 执行轨迹
    assert "mean=5000" in md  # 分析摘要


def test_markdown_question_override():
    md = render_markdown(sample_result(), question="覆盖的问题")
    assert "覆盖的问题" in md
    # resolved 与覆盖问题不同, 仍展示
    assert "2011年销售额最高的2个国家" in md


def test_html_content_self_contained():
    page = render_html(sample_result())
    assert page.startswith("<!DOCTYPE html>")
    assert "<style>" in page  # 内联 CSS
    assert "<link" not in page and "<script" not in page  # 无外部资源
    assert "销售额最高的2个国家" in page
    assert "United Kingdom 销售额最高" in page
    assert "<th>country</th>" in page and "<td>Germany</td>" in page
    assert "<pre><code>SELECT country" in page
    assert "[销售额口径]" in page and "quantity 乘以 price" in page
    assert "readonly_select" in page
    assert "生成时间" in page and "UCI Online Retail II" in page
    assert "口径说明" in page


def test_csv_content_and_quoting():
    text = render_csv(["country", "note"],
                      [["France", "a,b"], ["Germany", 'say "hi"'],
                       ["Spain", "line1\nline2"], [None, 123]])
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["country", "note"]
    assert rows[1] == ["France", "a,b"]
    assert rows[2] == ["Germany", 'say "hi"']
    assert rows[3] == ["Spain", "line1\nline2"]
    assert rows[4] == ["", "123"]  # None 显示为空


# ---------- XSS 转义 ----------

def test_html_xss_escaped_everywhere():
    payload = '<script>alert("xss")</script>'
    img = '<img src=x onerror=alert(1)>'
    result = sample_result(
        question=payload, resolved_question=payload, conclusion=img,
        sql=f"SELECT '{payload}' FROM transactions",
        columns=[payload, "revenue"], rows=[[img, 1]],
        citations=[{"citation": payload, "chunk": img}],
        verification=[{"check": payload, "pass": True, "detail": img}],
        analysis={"note": payload},
        trace=[{"agent": payload, "status": img, "ms": 1}],
        engine=payload)
    page = render_html(result)
    assert payload not in page and img not in page
    assert "<script>" not in page and "<img" not in page
    assert "&lt;script&gt;" in page and "&lt;img" in page
    assert "&quot;xss&quot;" in page


# ---------- Markdown 管道转义 / None / 行数上限 ----------

def test_markdown_pipe_escape_and_none():
    result = sample_result(columns=["na|me", "value"],
                           rows=[["a|b", None], ["x\ny", "z"]])
    md = render_markdown(result)
    assert r"| na\|me | value |" in md
    assert r"| a\|b |  |" in md  # 管道转义 + None 显示为空
    assert "| x<br>y | z |" in md  # 换行不破坏表格行


def test_row_cap_500():
    rows = [[f"c{i}", i] for i in range(MAX_ROWS + 5)]
    result = sample_result(rows=rows)
    md = render_markdown(result)
    assert f"c{MAX_ROWS - 1}" in md
    assert f"c{MAX_ROWS}" not in md
    assert f"共 {MAX_ROWS + 5} 行, 仅显示前 {MAX_ROWS} 行" in md
    page = render_html(result)
    assert f"<td>c{MAX_ROWS - 1}</td>" in page
    assert f"<td>c{MAX_ROWS}</td>" not in page


# ---------- CSV 公式注入防护 ----------

@pytest.mark.parametrize("cell", [
    "=SUM(A1:A2)", "+1+1", "-2+3", "@SUM(A1)", "\t=cmd", "\rcmd",
])
def test_csv_formula_injection(cell):
    rows = list(csv.reader(io.StringIO(render_csv(["v"], [[cell]]))))
    assert rows[1][0] == "'" + cell


def test_csv_formula_injection_header_and_safe_values():
    text = render_csv(["=evil", "ok"],
                      [["normal", -5], ["=x", 3.5], ["", None]])
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["'=evil", "ok"]  # 表头同样防护
    assert rows[1] == ["normal", "-5"]  # 负数数值不加引号
    assert rows[2] == ["'=x", "3.5"]
    assert rows[3] == ["", ""]


# ---------- 空结果 / 缺字段容错 ----------

def test_empty_result():
    result = sample_result(columns=["country", "revenue"], rows=[],
                           conclusion="", citations=[], verification=[],
                           analysis={}, trace=[], sql="")
    md = render_markdown(result)
    assert "无结果数据" in md and "| country | revenue |" in md
    page = render_html(result)
    assert "无结果数据" in page and "<th>country</th>" in page
    assert render_csv(["country", "revenue"], []) == "country,revenue\r\n"
    assert render_csv([], []) == ""
    assert render_csv(None, None) == ""


def test_missing_and_malformed_fields_do_not_crash():
    for bad in ({}, None, {"columns": None, "rows": None},
                {"question": 123, "conclusion": None, "sql": None,
                 "columns": ["a"], "rows": [[1, 2], "scalar", {"a": 3}],
                 "citations": ["plain", {"chunk": "only chunk"}, None],
                 "verification": ["plain", {"pass": True}, None],
                 "analysis": {"nested": {"x": [1, 2]}, "seq": [1, 2, 3]},
                 "trace": ["plain", {"agent": "sql"}],
                 "engine": None}):
        md = render_markdown(bad)
        page = render_html(bad)
        assert "数据分析报告" in md and "UCI Online Retail II" in md
        assert "数据分析报告" in page and "UCI Online Retail II" in page
