"""留出评测集（holdout）：与 37 题回归集不重叠的新句式/新问法。

建立目的：37 题是开发期自拟回归集（已支持句式），满分只证明不回归，
不证明泛化。本集 2026-12-18 一次性写定后首跑，结果如实记录；
此后若针对本集调规则，本集即降级为回归集，须另建新留出集并注明。
失败题保留在结果里，不删题、不改期望来凑分。

NL2SQL 20 题：换说法/换词序/组合过滤，参考 SQL 手写独立计算。
RAG 8 题：口径问题换问法，期望 doc_id 为内置文档。
运行: .venv/bin/python scripts/eval_holdout.py（需 data/retail.db）
结果: eval/holdout_results.json；退出码恒 0（评测报告而非门禁）。
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("LLM_API_KEY", None)  # 只测规则路径

from app.nl2sql import NlParseError, rule_nl2sql  # noqa: E402
from app.rag import KnowledgeBase  # noqa: E402
from app.sql_guard import run_query  # noqa: E402

DB = ROOT / "data" / "retail.db"
V = "quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"
R = "(quantity < 0 OR invoice LIKE 'C%')"

# (问题, 类别, 参考SQL, 校验方式) —— 校验方式同 scripts/eval.py
CASES = [
    ("2011年英国总收入", "换说法", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country='United Kingdom' AND strftime('%Y',invoice_date)='2011'", "scalar"),
    ("法国2010年订单量", "换说法", f"SELECT COUNT(DISTINCT invoice) FROM transactions WHERE {V} AND country='France' AND strftime('%Y',invoice_date)='2010'", "scalar"),
    ("2011年下半年总销售额", "组合过滤", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND invoice_date>='2011-07-01' AND invoice_date<'2012-01-01'", "scalar"),
    ("每个季度订单数", "维度", f"SELECT strftime('%Y',invoice_date)||'-Q'||((CAST(strftime('%m',invoice_date) AS INTEGER)-1)/3+1), COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("每年销量是多少", "维度", f"SELECT strftime('%Y',invoice_date), SUM(quantity) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("销量最高的5个国家", "排名", f"SELECT country, SUM(quantity) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 5", "rows"),
    ("各国家客户数", "维度", f"SELECT country, COUNT(DISTINCT customer_id) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "rows"),
    ("2011年12月销售额是多少", "年月", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2011-12'", "scalar"),
    ("荷兰客单价", "国家指标", f"SELECT ROUND(SUM(revenue)/COUNT(DISTINCT invoice),2) FROM transactions WHERE {V} AND country='Netherlands'", "scalar"),
    ("2010年退货金额", "退货", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {R} AND strftime('%Y',invoice_date)='2010'", "scalar"),
    ("海外订单数", "海外", f"SELECT COUNT(DISTINCT invoice) FROM transactions WHERE {V} AND country<>'United Kingdom'", "scalar"),
    ("星期几订单数最高", "排名", f"SELECT CASE CAST(strftime('%w',invoice_date) AS INTEGER) WHEN 0 THEN '周日' WHEN 1 THEN '周一' WHEN 2 THEN '周二' WHEN 3 THEN '周三' WHEN 4 THEN '周四' WHEN 5 THEN '周五' ELSE '周六' END, COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC LIMIT 7", "first"),
    ("德国2011年上半年销售额", "组合过滤", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country='Germany' AND invoice_date>='2011-01-01' AND invoice_date<'2011-07-01'", "scalar"),
    ("平均价格最高的国家", "排名", f"SELECT country, ROUND(AVG(price),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "first"),
    ("各国家订单数占比", "占比", f"SELECT country, COUNT(DISTINCT invoice), ROUND(100.0*COUNT(DISTINCT invoice)/(SELECT COUNT(DISTINCT invoice) FROM transactions WHERE {V}),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "first3"),
    ("客户14646消费了多少", "客户", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND customer_id=14646", "scalar"),
    ("2011年每月订单数趋势", "趋势", f"SELECT strftime('%Y-%m',invoice_date), COUNT(DISTINCT invoice) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2011' GROUP BY 1 ORDER BY 1", "rows"),
    ("销售额最低的3个商品", "排名", f"SELECT description, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND description IS NOT NULL GROUP BY description ORDER BY 2 ASC LIMIT 3", "rows"),
    ("明年销售额会涨吗", "边界", None, "reject"),
    ("帮我写一封邮件给客户", "边界", None, "reject"),
]

RAG_CASES = [
    ("每单平均花多少钱这个指标怎么算", "avg-order-value"),
    ("取消的订单算进销售额吗", "valid-sales"),
    ("买过两次以上的客户占比怎么定义", "repurchase"),
    ("和去年同一个月比增长多少叫什么", "yoy-growth"),
    ("退货的钱怎么统计", "returns-cancellations"),
    ("没有客户编号的数据怎么处理", "field-dictionary"),
    ("哪个月的数据不完整要注意", "data-scope"),
    ("前几大国家占了多少份额怎么算", "revenue-share-ranking"),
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
        return bool(rows) and str(rows[0][0]) == str(ref[0][0]) \
            and _close(rows[0][1], ref[0][1]) and _close(rows[0][2], ref[0][2])
    if mode == "rows":
        return len(rows) == len(ref) and all(
            str(r[0]) == str(e[0]) and _close(r[1], e[1])
            for r, e in zip(rows, ref))
    raise ValueError(mode)


def main() -> int:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    results, executed, correct = [], 0, 0
    for question, category, ref_sql, mode in CASES:
        entry = {"question": question, "category": category, "check": mode}
        try:
            sql, intent = rule_nl2sql(question)
            out = run_query(DB, sql)
            executed += 1
            entry.update(sql=sql, intent=intent, rows=out["row_count"])
            if mode == "reject":
                entry.update(passed=False, error="应拒绝但返回了结果")
            else:
                ref = [list(r) for r in con.execute(ref_sql)]
                entry["passed"] = _check(out["rows"], ref, mode)
                if not entry["passed"]:
                    entry["got_first_rows"] = out["rows"][:3]
                    entry["expected_first_rows"] = ref[:3]
        except NlParseError as exc:
            entry["passed"] = mode == "reject"
            entry["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            entry.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        correct += entry["passed"]
        results.append(entry)
        print(f"{'PASS' if entry['passed'] else 'FAIL'}  [{category}] {question}"
              + (f"  -- {entry.get('error', '')}" if not entry["passed"] else ""))
    con.close()

    kb = KnowledgeBase()
    rag_results, hits, rr = [], 0, 0.0
    for q, expect in RAG_CASES:
        ids = [r["doc_id"] for r in kb.search(q, k=3)]
        rank = ids.index(expect) + 1 if expect in ids else None
        if rank:
            hits += 1
            rr += 1.0 / rank
        rag_results.append({"question": q, "expected": expect,
                            "got": ids, "rank": rank})
        print(f"{'PASS' if rank else 'FAIL'}  [RAG] {q} -> {ids} (期望 {expect})")

    summary = {
        "note": "留出集 2026-12-18 写定首跑；针对本集调规则后即降级为回归集",
        "nl2sql": {"total": len(CASES), "executed": executed,
                   "correct": correct,
                   "accuracy": f"{correct}/{len(CASES)}", "results": results},
        "rag": {"total": len(RAG_CASES), "recall_at_3": f"{hits}/{len(RAG_CASES)}",
                "mrr": round(rr / len(RAG_CASES), 3), "results": rag_results},
    }
    out_path = ROOT / "eval" / "holdout_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nNL2SQL 留出: 执行 {executed}/{len(CASES)}, 正确 {correct}/{len(CASES)}")
    print(f"RAG 留出: Recall@3 {hits}/{len(RAG_CASES)}, "
          f"MRR {round(rr / len(RAG_CASES), 3)}")
    print(f"明细: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
