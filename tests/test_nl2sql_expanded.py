"""无 key 规则能力扩展回归 (2026-12-18 晚)。

合成小库逐项核对新指标/维度/形态的数值语义, 不依赖真实 retail.db;
本地 Ollama 路径用 monkeypatch 模拟 HTTP, 未做真实模型端到端。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.nl2sql as nl
from app.conclusion import conclude
from app.nl2sql import NlParseError, llm_config, llm_info, nl2sql, rule_nl2sql
from app.sql_guard import run_query, validate_sql

ROWS = [
    # invoice, stock, desc, qty, date, price, customer, country, revenue
    ("1", "10001A", "HEART MUG", 2, "2011-01-03 10:00:00", 10, 1, "France", 20),
    ("2", "10002B", "PLAIN", 1, "2011-01-04 13:00:00", 30, 1, "France", 30),
    ("3", "10001A", "HEART PLATE", 3, "2011-02-05 10:00:00", 10, 2, "Germany", 30),
    ("4", "10003C", "CUP", 1, "2011-02-06 19:00:00", 5, 3, "Germany", 5),
    ("C5", "10001A", "HEART MUG", -1, "2011-02-07 10:00:00", 10, 1, "France", -10),
    ("6", "10004D", "BOX", 10, "2011-03-01 15:00:00", 10, None,
     "United Kingdom", 100),
]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "t.db"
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
    return run_query(db, sql), intent


@pytest.mark.parametrize("q,expected", [
    ("人均消费是多少", 28.33),        # 分子只算可识别客户 85/3
    ("每单平均买几件", 3.4),
    ("平均每位客户下几单", 1.33),
    ("退货率是多少", 16.67),          # 取消订单 1 / 全部订单 6
    ("商品种类有多少", 4),
    ("国家数有多少", 3),
    ("最高单价是多少", 30.0),
    ("France销售额", 50.0),
    ("2011年第一季度销售额", 185.0),
    ("2011年1月到2月销售额", 85.0),
    ("2011年一月销售额", 50.0),
    ("上午销售额", 50.0),
    ("周末销售额是多少", 35.0),
    ("最近1个月销售额", 135.0),       # 相对数据集最大日期
    ("复购客户有多少", 1),
    ("下单至少2次的客户有多少", 1),
    ("2011年新增客户数", 3),
    ("消费超过25的客户有多少", 2),
    ("商品编码10001A销售额", 50.0),
])
def test_expanded_scalars(db, q, expected):
    out, _ = ask(db, q)
    assert out["rows"][0][0] == pytest.approx(expected)


def test_expanded_grouped(db):
    out, intent = ask(db, "工作日和周末销售额对比")
    assert dict(out["rows"]) == {"工作日": 150.0, "周末": 35.0}
    out, _ = ask(db, "上午和下午销售额对比")
    assert dict(out["rows"])["下午"] == 130.0
    out, intent = ask(db, "各国家销售额和订单数")
    assert intent["metric"] == "销售额+订单数"
    assert out["rows"][0] == ["United Kingdom", 100.0, 1]  # 按首指标排序
    out, intent = ask(db, "各国家每月销售额")
    assert intent["dimension"] == "月份×国家"
    assert ["2011-01", "France", 50.0] in out["rows"]
    out, _ = ask(db, "销售额超过40的国家有哪些")
    assert [r[0] for r in out["rows"]] == ["United Kingdom", "France"]
    out, _ = ask(db, "包含HEART的商品销售额")
    assert dict(out["rows"]) == {"HEART MUG": 20.0, "HEART PLATE": 30.0}
    out, _ = ask(db, "销售额最高的前二个国家")
    assert len(out["rows"]) == 2 and out["rows"][0][0] == "United Kingdom"


def test_expanded_series_and_lifecycle(db):
    out, _ = ask(db, "销售额最高的月份")
    assert out["rows"] == [["2011-03", 100.0]]
    out, _ = ask(db, "哪个时段销售额最高")
    assert out["rows"] == [[15, 100.0]]
    out, _ = ask(db, "累计销售额按月")
    assert out["rows"][-1] == ["2011-03", 100.0, 185.0]
    out, _ = ask(db, "2个月移动平均销售额")
    assert out["rows"][1][2] == pytest.approx(42.5)
    out, _ = ask(db, "一次性客户占比")
    assert out["rows"][0] == [3, 2, 66.67]
    out, intent = ask(db, "每月新增客户数")
    assert out["rows"] == [["2011-01", 1], ["2011-02", 2]]
    assert "存量" in intent["note"]


@pytest.mark.parametrize("q", [
    "各国家各商品每月销售额",       # 三维拒绝
    "销售额和退货金额",             # 多指标口径不一致
    "销售额超过100万",              # 阈值无维度不静默忽略
    "销售额和订单数同比",           # 多指标不支持同比
])
def test_expanded_rejects(q):
    with pytest.raises(NlParseError):
        rule_nl2sql(q)


def test_conclusion_two_dim_and_moving():
    text = conclude(["month", "country", "revenue"],
                    [["2011-11", "United Kingdom", 100.0],
                     ["2011-10", "France", 50.0]],
                    {"metric": "销售额", "dimension": "月份×国家"})
    assert "最高组合是 2011-11 / United Kingdom" in text
    text = conclude(["month", "value", "moving_avg_3m"],
                    [["2011-01", 10.0, 10.0], ["2011-02", 100.0, 55.0]],
                    {"metric": "销售额3个月移动平均", "dimension": "月份"})
    assert "峰值在 2011-02(£55.00)" in text  # 看移动平均列而非原始值


def test_local_ollama_config_without_key(monkeypatch):
    for k in ("LLM_API_KEY", "LLM_PROVIDER", "OLLAMA_MODEL",
              "INSIGHTFLOW_LOCAL_LLM"):
        monkeypatch.delenv(k, raising=False)
    assert llm_config() is None and llm_info()["enabled"] is False
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    cfg = llm_config()
    assert cfg["local"] is True
    assert cfg["base_url"] == "http://127.0.0.1:11434/v1"
    assert cfg["model"] == "qwen2.5:7b"
    assert llm_info() == {"enabled": True, "provider": "ollama",
                           "model": "qwen2.5:7b", "local": True}


def test_local_ollama_call_and_engine(monkeypatch):
    import httpx
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content":
                    "SELECT country, ROUND(SUM(revenue),2) AS revenue "
                    "FROM transactions GROUP BY country LIMIT 5"}}]}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, model=json["model"], timeout=timeout)
        return Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    sql, engine, _ = nl2sql("各国家销售额")
    assert engine == "llm(local)" and "GROUP BY country" in sql
    assert seen["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert seen["model"] == "qwen2.5:7b" and seen["timeout"] == 120
