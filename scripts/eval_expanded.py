"""无 key 规则扩展评测集: 2026-12-18 晚随功能扩充同步写定的回归集。

覆盖新指标/维度/形态 (人均/退货率/双维度/多指标/阈值/累计/移动
平均/新增客户/时段/价格区间/最近N月/中文数字等), 每题带手写参考
SQL 独立计算期望。注意: 本集与功能同批写定, 是回归集不是留出集,
满分只证明已支持句式结果正确, 不证明任意问句泛化。
运行: .venv/bin/python scripts/eval_expanded.py (需 data/retail.db)
结果: eval/expanded_results.json; 全部正确退出码 0。
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("LLM_API_KEY", None)
os.environ.pop("LLM_PROVIDER", None)
os.environ.pop("OLLAMA_MODEL", None)

from app.nl2sql import NlParseError, rule_nl2sql  # noqa: E402
from app.sql_guard import run_query  # noqa: E402

DB = ROOT / "data" / "retail.db"
V = "quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"
R = "(quantity < 0 OR invoice LIKE 'C%')"

CASES = [
    ("人均消费是多少", "新指标",
     f"SELECT ROUND(SUM(CASE WHEN customer_id IS NOT NULL THEN revenue ELSE 0 END)/COUNT(DISTINCT customer_id),2) FROM transactions WHERE {V}", "scalar"),
    ("退货率是多少", "新指标",
     f"SELECT ROUND(100.0*COUNT(DISTINCT CASE WHEN {R} THEN invoice END)/COUNT(DISTINCT invoice),2) FROM transactions", "scalar"),
    ("商品种类有多少", "新指标",
     f"SELECT COUNT(DISTINCT stock_code) FROM transactions WHERE {V}", "scalar"),
    ("每单平均买几件", "新指标",
     f"SELECT ROUND(1.0*SUM(quantity)/COUNT(DISTINCT invoice),2) FROM transactions WHERE {V}", "scalar"),
    ("日均销售额是多少", "新指标",
     f"SELECT ROUND(SUM(revenue)/COUNT(DISTINCT substr(invoice_date,1,10)),2) FROM transactions WHERE {V}", "scalar"),
    ("2011年第三季度销售额", "时间过滤",
     f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND invoice_date>='2011-07-01' AND invoice_date<'2011-10-01'", "scalar"),
    ("2011年1月到6月销售额", "时间过滤",
     f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND invoice_date>='2011-01-01' AND invoice_date<'2011-07-01'", "scalar"),
    ("最近3个月销售额", "时间过滤",
     f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND invoice_date>=date((SELECT MAX(invoice_date) FROM transactions),'-3 months')", "scalar"),
    ("France销售额是多少", "英文国家",
     f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country='France'", "scalar"),
    ("工作日和周末销售额对比", "新维度",
     f"SELECT CASE WHEN strftime('%w',invoice_date) IN ('0','6') THEN '周末' ELSE '工作日' END, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC", "rows"),
    ("上午和下午销售额对比", "新维度",
     f"SELECT CASE WHEN CAST(strftime('%H',invoice_date) AS INTEGER)<12 THEN '上午' WHEN CAST(strftime('%H',invoice_date) AS INTEGER)<18 THEN '下午' ELSE '晚上' END, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC", "rows"),
    ("按价格区间销售额", "新维度",
     f"SELECT CASE WHEN price<1 THEN '0-1' WHEN price<5 THEN '1-5' WHEN price<10 THEN '5-10' WHEN price<20 THEN '10-20' ELSE '20+' END, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY MIN(price)", "rows"),
    ("每周订单数", "新维度",
     f"SELECT strftime('%Y-W%W',invoice_date), COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("哪个时段销售额最高", "新维度",
     f"SELECT CAST(strftime('%H',invoice_date) AS INTEGER), ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", "first"),
    ("各国家销售额和订单数", "多指标",
     f"SELECT country, ROUND(SUM(revenue),2), COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "first3"),
    ("各国家每月销售额", "双维度",
     f"SELECT strftime('%Y-%m',invoice_date), country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1,2 ORDER BY 3 DESC LIMIT 500", "first3"),
    ("销售额超过100000的国家有哪些", "阈值",
     f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY country HAVING SUM(revenue)>100000 ORDER BY 2 DESC", "rows"),
    ("消费超过1万的客户有多少", "阈值",
     f"SELECT COUNT(*) FROM (SELECT customer_id FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id HAVING SUM(revenue)>10000)", "scalar"),
    ("销售额最高的月份", "峰值",
     f"SELECT strftime('%Y-%m',invoice_date), ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", "first"),
    ("累计销售额按月", "累计",
     f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V}", "cell:2011-12:2"),
    ("3个月移动平均销售额", "移动平均",
     f"WITH m AS (SELECT strftime('%Y-%m',invoice_date) AS mo, SUM(revenue) AS v FROM transactions WHERE {V} GROUP BY mo) SELECT ROUND(AVG(v),2) FROM m WHERE mo IN ('2011-01','2011-02','2011-03')", "cell:2011-03:2"),
    ("一次性客户占比是多少", "生命周期",
     f"SELECT ROUND(100.0*SUM(CASE WHEN n=1 THEN 1 ELSE 0 END)/COUNT(*),2) FROM (SELECT customer_id, COUNT(DISTINCT invoice) AS n FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id)", "cell1:2"),
    ("下单至少10次的客户有多少", "生命周期",
     f"SELECT COUNT(*) FROM (SELECT customer_id FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id HAVING COUNT(DISTINCT invoice)>=10)", "scalar"),
    ("2011年新增客户数", "新增客户",
     f"SELECT COUNT(*) FROM (SELECT customer_id, MIN(invoice_date) AS f FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id) WHERE f>='2011-01-01' AND f<'2012-01-01'", "scalar"),
    ("销售额最高的前十个国家", "中文数字",
     f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "rows"),
    ("包含HEART的商品销售额", "关键词",
     f"SELECT description, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND description LIKE '%HEART%' GROUP BY description ORDER BY 2 DESC LIMIT 10", "first"),
]


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.02 or abs(a - b) <= abs(b) * 1e-4
    return str(a) == str(b)


def _check(rows, ref, mode) -> bool:
    if mode == "scalar":
        return bool(rows) and _close(rows[0][0], ref[0][0])
    if mode == "first":
        return bool(rows) and str(rows[0][0]) == str(ref[0][0]) \
            and _close(rows[0][1], ref[0][1])
    if mode == "first3":
        if not rows:
            return False
        second_ok = str(rows[0][1]) == str(ref[0][1]) \
            if isinstance(ref[0][1], str) else _close(rows[0][1], ref[0][1])
        return str(rows[0][0]) == str(ref[0][0]) and second_ok \
            and _close(rows[0][2], ref[0][2])
    if mode == "rows":
        return len(rows) == len(ref) and all(
            str(r[0]) == str(e[0]) and _close(r[1], e[1])
            for r, e in zip(rows, ref))
    if mode.startswith("cell:"):
        _, label, col = mode.split(":")
        hit = [r for r in rows if str(r[0]) == label]
        return bool(hit) and _close(hit[0][int(col)], ref[0][0])
    if mode.startswith("cell1:"):
        return bool(rows) and _close(rows[0][int(mode.split(":")[1])], ref[0][0])
    raise ValueError(mode)


def main() -> int:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    results, correct = [], 0
    for question, category, ref_sql, mode in CASES:
        entry = {"question": question, "category": category, "check": mode}
        try:
            sql, intent = rule_nl2sql(question)
            out = run_query(DB, sql)
            ref = [list(r) for r in con.execute(ref_sql)]
            entry.update(sql=sql, intent=intent, rows=out["row_count"],
                         elapsed_ms=out["elapsed_ms"])
            entry["passed"] = _check(out["rows"], ref, mode)
            if not entry["passed"]:
                entry["got_first_rows"] = out["rows"][:3]
                entry["expected_first_rows"] = ref[:3]
        except Exception as exc:  # noqa: BLE001
            entry.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        correct += entry["passed"]
        results.append(entry)
        print(f"{'PASS' if entry['passed'] else 'FAIL'}  [{category}] {question}"
              + (f"  -- {entry.get('error', '')}" if not entry["passed"] else ""))
    con.close()
    summary = {"note": "与功能同批写定的回归集, 非留出集",
               "total": len(CASES), "correct": correct,
               "accuracy": f"{correct}/{len(CASES)}", "results": results}
    out_path = ROOT / "eval" / "expanded_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n扩展评测正确 {correct}/{len(CASES)}, 明细: {out_path}")
    return 0 if correct == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
