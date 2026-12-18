"""RAG 评测门禁（无数据库依赖，可在 CI 跑）。

四组题，共 30 题检索 + 5 题拒答：
- 回归集 8 题（eval_insightflow 同款，须全中）；
- 留出集 8 题（eval_holdout，Recall@3 须 >=6/8，防检索退化；
  首跑实测 7/8、MRR 0.812）；
- 扩题集 14 题（EXPANDED_CASES，覆盖全部 10 篇内置文档，
  口语化新问法、与回归+留出 16 题不重叠，问的是各文档的子话题
  而非换个说法重复定义；门禁见 EXPANDED_MIN_HITS）；
- 拒答集 5 题（REFUSAL_CASES，与业务口径无关的问题，
  期望 search 返回空列表，须全对）。
任一门禁不过退出码 1。失败题如实保留在结果里，不删题、不改期望凑分。
结果明细写入 eval/rag_results.json。
运行: .venv/bin/python scripts/eval_rag.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag import KnowledgeBase  # noqa: E402
from scripts.eval_holdout import RAG_CASES as HOLDOUT_CASES  # noqa: E402

REGRESSION_CASES = [
    ("客单价怎么计算", "avg-order-value"), ("有效销售口径是什么", "valid-sales"),
    ("复购客户怎么定义", "repurchase"), ("同比和环比区别", "yoy-growth"),
    ("退货取消单怎么处理", "returns-cancellations"),
    ("customer_id为空怎么办", "field-dictionary"),
    ("异常检测用什么方法", "anomaly-detection"),
    ("数据时间范围和币种", "data-scope"),
]

# 扩题集 14 题：10 篇内置文档全覆盖（复购/异常/占比/客户国家维度各 2 题，
# 其余各 1 题）。问法口语化，角度与已有 16 题错开：问子话题（分母口径、
# 窗口可比性、两种退货率、并列排名、按国家时缺失行去留等），不是同义改写。
EXPANDED_CASES = [
    ("我想把退货也算进销售额里，能跟平时的口径混着算吗", "valid-sales"),
    ("一张单买了好几样东西，算客单价时订单数是按单算还是按行算",
     "avg-order-value"),
    ("复购率的分母，是全部客户还是只能认出来的那些客户", "repurchase"),
    ("拿半年的复购率跟两年的直接比，公平吗", "repurchase"),
    ("退货率到底拿什么除以什么，听说有两种算法", "returns-cancellations"),
    ("invoice_date这个字段长什么样，时间格式是啥样的", "field-dictionary"),
    ("对照的那个月销售额是零，增长率是不是就填零", "yoy-growth"),
    ("某个月的数突然蹿得老高，怎么判断它是不是异常点", "anomaly-detection"),
    ("判断异常为啥不用平均数加标准差，非要用中位数那一套",
     "anomaly-detection"),
    ("这批零售数据是哪来的，里面的钱是人民币吗", "data-scope"),
    ("只看前十名的时候算占比，分母用前十名的合计还是全部的合计",
     "revenue-share-ranking"),
    ("两个国家销售额一模一样并列了，排名顺序会不会每次都不一样",
     "revenue-share-ranking"),
    ("按国家算销售额时，没客户编号的那些行要不要剔掉",
     "customer-country-dimensions"),
    ("客户数、订单数、商品数，分别按哪个字段去重数",
     "customer-country-dimensions"),
]

# 拒答集：与经营指标口径无关的问题，期望 search 返回 []（不编造口径）。
REFUSAL_CASES = [
    "明天南宁会不会下雨，出门要带伞吗",
    "红烧肉怎么做才肥而不腻",
    "光合作用是植物怎么制造氧气的",
    "世界杯足球决赛的门票在哪里买",
    "吉他弦断了应该怎么换",
]

# 扩题组门禁按首跑真实结果设定（下限 10/14）：2026-12-18 首跑
# Recall@3 14/14、MRR 1.000、NDCG@3 1.000，故门禁定为 14/14 全中。
EXPANDED_MIN_HITS = 14


def _score(kb, cases):
    """单相关文档评测：Recall@3 / MRR / NDCG@3（IDCG=1，即命中排第 1）。"""
    results, hits, rr_sum, dcg_sum = [], 0, 0.0, 0.0
    for q, expect in cases:
        ids = [r["doc_id"] for r in kb.search(q, k=3)]
        rank = ids.index(expect) + 1 if expect in ids else None
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
            dcg_sum += 1.0 / math.log2(rank + 1)
        results.append({"question": q, "expected": expect,
                        "got": ids, "rank": rank, "hit": bool(rank)})
    n = len(cases)
    metrics = {
        "total": n,
        "hits": hits,
        "recall_at_3": f"{hits}/{n}",
        "recall_at_3_value": round(hits / n, 3) if n else 0.0,
        "mrr": round(rr_sum / n, 3) if n else 0.0,
        "ndcg_at_3": round(dcg_sum / n, 3) if n else 0.0,
    }
    return metrics, results


def _score_refusal(kb, cases):
    """拒答评测：返回空列表为对。无期望文档、无排名，故三项指标
    均定义为拒答正确率（返回空=1，否则 0），并在结果中注明。"""
    results, correct = [], 0
    for q in cases:
        ids = [r["doc_id"] for r in kb.search(q, k=3)]
        passed = ids == []
        correct += passed
        results.append({"question": q, "expected": [], "got": ids,
                        "passed": passed})
    n = len(cases)
    rate = round(correct / n, 3) if n else 0.0
    metrics = {
        "total": n,
        "correct": correct,
        "accuracy": f"{correct}/{n}",
        "recall_at_3": f"{correct}/{n}",
        "recall_at_3_value": rate,
        "mrr": rate,
        "ndcg_at_3": rate,
        "metric_definition": "拒答组无期望文档、无排名，三项均为拒答正确率"
                             "（search 返回空=1，否则 0）",
    }
    return metrics, results


def main() -> int:
    kb = KnowledgeBase()
    reg, reg_results = _score(kb, REGRESSION_CASES)
    hold, hold_results = _score(kb, HOLDOUT_CASES)
    exp, exp_results = _score(kb, EXPANDED_CASES)
    ref, ref_results = _score_refusal(kb, REFUSAL_CASES)
    # 总计 = 回归+留出+扩题 30 题合并后按题平均（拒答组不计入 30 题）。
    total_cases = REGRESSION_CASES + list(HOLDOUT_CASES) + EXPANDED_CASES
    total, _ = _score(kb, total_cases)

    gates = {
        "regression": f"须 {len(REGRESSION_CASES)}/{len(REGRESSION_CASES)}",
        "holdout": "须 >=6/8",
        "expanded": f"须 >={EXPANDED_MIN_HITS}/{len(EXPANDED_CASES)}",
        "refusal": f"须 {len(REFUSAL_CASES)}/{len(REFUSAL_CASES)} 全对",
    }
    ok = (reg["hits"] == len(REGRESSION_CASES)
          and hold["hits"] >= 6
          and exp["hits"] >= EXPANDED_MIN_HITS
          and ref["correct"] == len(REFUSAL_CASES))

    out = {
        "note": "30 题检索（回归 8 + 留出 8 + 扩题 14）+ 5 题拒答；"
                "每题单个期望 doc_id，NDCG@3 的 IDCG=1；"
                "失败题如实保留，不删题、不改期望。",
        "gates": gates,
        "passed": ok,
        "regression": {**reg, "results": reg_results},
        "holdout": {**hold, "results": hold_results},
        "expanded": {**exp, "results": exp_results},
        "total": total,
        "refusal": {**ref, "results": ref_results},
    }
    out_path = ROOT / "eval" / "rag_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    summary = {name: {k: v for k, v in out[name].items() if k != "results"}
               for name in ("regression", "holdout", "expanded", "total",
                            "refusal")}
    print(json.dumps({"gates": gates, "passed": ok, **summary},
                     ensure_ascii=False, indent=2))
    for name, results in (("regression", reg_results),
                          ("holdout", hold_results),
                          ("expanded", exp_results)):
        for r in results:
            if not r["hit"]:
                print(f"FAIL [{name}] {r['question']} -> {r['got']} "
                      f"(期望 {r['expected']})", file=sys.stderr)
    for r in ref_results:
        if not r["passed"]:
            print(f"FAIL [refusal] {r['question']} -> {r['got']} "
                  f"(期望 [])", file=sys.stderr)
    print(f"明细: {out_path}")
    if not ok:
        print("RAG 门禁未过：回归须全中，留出 Recall@3 须 >=6/8，"
              f"扩题须 >={EXPANDED_MIN_HITS}/{len(EXPANDED_CASES)}，"
              "拒答须全对", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
