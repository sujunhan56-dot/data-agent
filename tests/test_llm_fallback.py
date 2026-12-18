"""LLM 非法 SQL 回退规则路径 (P1, 2026-12-18)。

无真实 key: monkeypatch 掉 llm_available/llm_nl2sql 模拟 LLM 返回,
验证回退逻辑本身; 真实 key 端到端仍未测 (见 TASK_BACKLOG P2-2)。
"""
import pytest

import app.nl2sql as nl
from app.nl2sql import NlParseError, nl2sql
from app.sql_guard import validate_sql

Q = "2011年每月销售额趋势"


def _fake_llm(monkeypatch, fn):
    monkeypatch.setattr(nl, "llm_available", lambda: True)
    monkeypatch.setattr(nl, "llm_nl2sql", fn)


@pytest.mark.parametrize("bad_sql", [
    "SELECT * FROM users",                                   # 表不在白名单
    "SELECT group_concat(revenue) FROM transactions",        # 函数不在白名单
    "DELETE FROM transactions",                              # 写操作
    "SELECT revenue FROM transactions; DROP TABLE transactions",  # 多语句
    "SELECT password FROM transactions",                     # 列不在白名单
])
def test_llm_invalid_sql_falls_back_to_rule(monkeypatch, bad_sql):
    _fake_llm(monkeypatch, lambda q: bad_sql)
    sql, engine, intent = nl2sql(Q)
    assert engine == "rule(fallback)"
    assert "未通过安全校验" in intent["fallback_reason"]
    assert intent["metric"] == "销售额" and intent["dimension"] == "月份"
    assert validate_sql(sql)  # 回退产出的 SQL 必须过同一套校验
    assert bad_sql not in sql


def test_llm_valid_sql_passes_through(monkeypatch):
    good = ("SELECT country, ROUND(SUM(revenue),2) AS revenue "
            "FROM transactions WHERE quantity > 0 AND price > 0 "
            "GROUP BY country ORDER BY revenue DESC LIMIT 5")
    _fake_llm(monkeypatch, lambda q: good)
    sql, engine, intent = nl2sql("销售额最高的5个国家")
    assert (sql, engine, intent) == (good, "llm", {})


def test_llm_call_failure_falls_back(monkeypatch):
    def boom(q):
        raise RuntimeError("connection reset")
    _fake_llm(monkeypatch, boom)
    sql, engine, intent = nl2sql(Q)
    assert engine == "rule(fallback)"
    assert "LLM 调用失败" in intent["fallback_reason"]
    assert validate_sql(sql)


def test_both_paths_fail_reports_both_reasons(monkeypatch):
    _fake_llm(monkeypatch, lambda q: "SELECT * FROM users")
    with pytest.raises(NlParseError) as exc:
        nl2sql("今天天气怎么样")
    msg = str(exc.value)
    assert "未通过安全校验" in msg and "规则路径也无法解析" in msg


def test_unsupported_question_rejected_before_llm(monkeypatch):
    calls = []
    _fake_llm(monkeypatch, lambda q: calls.append(q) or
              "SELECT SUM(revenue) FROM transactions")
    with pytest.raises(NlParseError):
        nl2sql("明年销售额会涨吗")
    assert calls == []  # 不允许 LLM 用历史数冒充预测
