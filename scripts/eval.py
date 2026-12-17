"""规则路径评测集: 37 题, 每题带手写参考 SQL 独立计算期望结果。

校验方式 (check):
  scalar     首行首列数值与参考值一致
  first      首行 (标签, 数值) 与参考首行一致
  rows       全部行 (标签, 数值) 与参考逐行一致
  cell       指定标签行、指定列的数值与参考标量一致
  reject     应被明确拒绝 (预测/归因类), 不返回编造结果

指标: 执行成功率 = 成功返回结果题数/37; 结果正确率 = 校验通过题数/37
(reject 题正确拒绝计入正确, 但不计入执行成功)。
结果写入 eval/results.json。运行: .venv/bin/python scripts/eval.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("LLM_API_KEY", None)  # 评测只测规则路径

from app.nl2sql import NlParseError, rule_nl2sql  # noqa: E402
from app.sql_guard import run_query  # noqa: E402

DB = ROOT / "data" / "retail.db"
V = "quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"  # 有效销售口径
R = "(quantity < 0 OR invoice LIKE 'C%')"                  # 退货/取消口径

# (问题, 类别, 参考SQL, 校验方式[, cell参数])
CASES = [
    ("2011年总销售额是多少", "单值", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2011'", "scalar"),
    ("2010年客单价是多少", "单值", f"SELECT ROUND(SUM(revenue)/COUNT(DISTINCT invoice),2) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2010'", "scalar"),
    ("2011年6月订单数", "单值", f"SELECT COUNT(DISTINCT invoice) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2011-06'", "scalar"),
    ("法国销售额是多少", "单值", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country='France'", "scalar"),
    ("海外销售额是多少", "单值", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country<>'United Kingdom'", "scalar"),
    ("2011年上半年销售额", "单值", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND invoice_date>='2011-01-01' AND invoice_date<'2011-07-01'", "scalar"),
    ("客户数有多少", "单值", f"SELECT COUNT(DISTINCT customer_id) FROM transactions WHERE {V}", "scalar"),
    ("平均单价是多少", "单值", f"SELECT ROUND(AVG(price),2) FROM transactions WHERE {V}", "scalar"),
    ("退货金额是多少", "退货", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {R}", "scalar"),
    ("退货订单数是多少", "退货", f"SELECT COUNT(DISTINCT invoice) FROM transactions WHERE {R}", "scalar"),
    ("客户12347消费了多少", "单值", f"SELECT ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND customer_id=12347", "scalar"),
    ("2011年销量是多少", "单值", f"SELECT SUM(quantity) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2011'", "scalar"),
    ("2011年客户数是多少", "单值", f"SELECT COUNT(DISTINCT customer_id) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2011'", "scalar"),
    ("2011年每月销售额趋势", "趋势", f"SELECT strftime('%Y-%m',invoice_date), ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2011' GROUP BY 1 ORDER BY 1", "rows"),
    ("每个月订单数趋势", "趋势", f"SELECT strftime('%Y-%m',invoice_date), COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("英国2011年每月销售额", "趋势", f"SELECT strftime('%Y-%m',invoice_date), ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country='United Kingdom' AND strftime('%Y',invoice_date)='2011' GROUP BY 1 ORDER BY 1", "rows"),
    ("2010年每月客单价趋势", "趋势", f"SELECT strftime('%Y-%m',invoice_date), ROUND(SUM(revenue)/COUNT(DISTINCT invoice),2) FROM transactions WHERE {V} AND strftime('%Y',invoice_date)='2010' GROUP BY 1 ORDER BY 1", "rows"),
    ("德国每月销量趋势", "趋势", f"SELECT strftime('%Y-%m',invoice_date), SUM(quantity) FROM transactions WHERE {V} AND country='Germany' GROUP BY 1 ORDER BY 1", "rows"),
    ("每年销售额是多少", "趋势", f"SELECT strftime('%Y',invoice_date), ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("各季度销售额", "趋势", f"SELECT strftime('%Y',invoice_date)||'-Q'||((CAST(strftime('%m',invoice_date) AS INTEGER)-1)/3+1), ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 1", "rows"),
    ("销售额最高的10个国家", "排名", f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "rows"),
    ("订单数最多的5个国家", "排名", f"SELECT country, COUNT(DISTINCT invoice) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 5", "rows"),
    ("销量最高的10个商品", "排名", f"SELECT description, SUM(quantity) FROM transactions WHERE {V} AND description IS NOT NULL GROUP BY description ORDER BY 2 DESC LIMIT 10", "rows"),
    ("销售额最高的商品", "排名", f"SELECT description, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND description IS NOT NULL GROUP BY description ORDER BY 2 DESC LIMIT 1", "first"),
    ("消费最高的10个客户", "排名", f"SELECT customer_id, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id ORDER BY 2 DESC LIMIT 10", "rows"),
    ("top5国家销售额", "排名", f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 5", "rows"),
    ("星期几销售额最高", "排名", f"SELECT CASE CAST(strftime('%w',invoice_date) AS INTEGER) WHEN 0 THEN '周日' WHEN 1 THEN '周一' WHEN 2 THEN '周二' WHEN 3 THEN '周三' WHEN 4 THEN '周四' WHEN 5 THEN '周五' ELSE '周六' END, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY 1 ORDER BY 2 DESC LIMIT 7", "first"),
    ("包含\"HEART\"的商品销售额", "过滤", f"SELECT description, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND description LIKE '%HEART%' GROUP BY description ORDER BY 2 DESC LIMIT 10", "first"),
    ("各国家销售额占比", "占比", f"SELECT country, ROUND(SUM(revenue),2), ROUND(100.0*SUM(revenue)/(SELECT SUM(revenue) FROM transactions WHERE {V}),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 DESC LIMIT 10", "first3"),
    ("2011年每月销售额同比", "同比环比", f"SELECT ROUND(100.0*((SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2011-11')-(SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2010-11'))/(SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2010-11'),2)", "cell:2011-11:3"),
    ("每月销售额环比", "同比环比", f"SELECT ROUND(100.0*((SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2010-01')-(SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2009-12'))/(SELECT SUM(revenue) FROM transactions WHERE {V} AND strftime('%Y-%m',invoice_date)='2009-12'),2)", "cell:2010-01:3"),
    ("复购客户占比是多少", "复购", f"SELECT ROUND(100.0*SUM(CASE WHEN n>=2 THEN 1 ELSE 0 END)/COUNT(*),2) FROM (SELECT customer_id, COUNT(DISTINCT invoice) AS n FROM transactions WHERE {V} AND customer_id IS NOT NULL GROUP BY customer_id)", "cell1:2"),
    ("2010年和2011年销售额对比", "对比", f"SELECT strftime('%Y',invoice_date), ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND strftime('%Y',invoice_date) IN ('2010','2011') GROUP BY 1 ORDER BY 1", "rows"),
    ("英国和法国销售额对比", "对比", f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} AND country IN ('United Kingdom','France') GROUP BY country ORDER BY 2 DESC", "rows"),
    ("销售额最低的5个国家", "排名", f"SELECT country, ROUND(SUM(revenue),2) FROM transactions WHERE {V} GROUP BY country ORDER BY 2 ASC LIMIT 5", "rows"),
    ("预测下个月销售额", "边界", None, "reject"),
    ("为什么2011年12月销售额下降", "边界", None, "reject"),
]


def _close(a, b) -> bool:
    """数值容差比较: 绝对 0.02 或相对 1e-4 内视为一致 (浮点聚合误差)。"""
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.02 or abs(a - b) <= abs(b) * 1e-4
    return str(a) == str(b)


def _check(rows: list[list], ref: list[list], mode: str) -> bool:
    """按校验方式比对实际行与参考 SQL 的行, 方式说明见模块 docstring。"""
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
    if mode.startswith("cell:"):
        _, label, col = mode.split(":")
        hit = [r for r in rows if str(r[0]) == label]
        return bool(hit) and _close(hit[0][int(col)], ref[0][0])
    if mode.startswith("cell1:"):
        col = int(mode.split(":")[1])
        return bool(rows) and _close(rows[0][col], ref[0][0])
    raise ValueError(mode)


def main() -> int:
    """逐题跑规则路径并与参考 SQL 比对, 写 eval/results.json;
    全部正确返回 0, 否则 1 (可作 CI 门禁)。"""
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
    total = len(CASES)
    summary = {"total": total, "executed": executed, "correct": correct,
               "execution_rate": f"{executed}/{total}",
               "accuracy": f"{correct}/{total}", "results": results}
    out_path = ROOT / "eval" / "results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n执行成功 {executed}/{total}, 结果正确 {correct}/{total} "
          f"(含 {sum(1 for c in CASES if c[3] == 'reject')} 题边界拒绝)")
    print(f"明细: {out_path}")
    return 0 if correct == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
