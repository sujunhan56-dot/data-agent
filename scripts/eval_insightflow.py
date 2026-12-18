"""InsightFlow 评测：NL2SQL(复用37题) + RAG Recall@3/MRR + API延迟。"""
from __future__ import annotations
import json, statistics, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAG_CASES = [
    ("客单价怎么计算", "avg-order-value"), ("有效销售口径是什么", "valid-sales"),
    ("复购客户怎么定义", "repurchase"), ("同比和环比区别", "yoy-growth"),
    ("退货取消单怎么处理", "returns-cancellations"), ("customer_id为空怎么办", "field-dictionary"),
    ("异常检测用什么方法", "anomaly-detection"), ("数据时间范围和币种", "data-scope"),
]

def main():
    from app.rag import KnowledgeBase
    kb = KnowledgeBase()
    hits, rr = 0, 0.0
    for q, expect in RAG_CASES:
        res = kb.search(q, k=3)
        ids = [r["doc_id"] for r in res]
        if expect in ids:
            hits += 1; rr += 1.0 / (ids.index(expect) + 1)
    # API 延迟（真实库，规则路径）
    from app.agents import InsightFlow
    flow = InsightFlow(ROOT / "data" / "retail.db")
    lat = []
    for q in ["2011年总销售额是多少", "销售额最高的10个国家", "2011年每月销售额趋势"]:
        t0 = time.perf_counter(); flow.ask(q); lat.append(round((time.perf_counter()-t0)*1000))
    out = {"rag_cases": len(RAG_CASES), "rag_recall_at_3": f"{hits}/{len(RAG_CASES)}",
           "rag_mrr": round(rr/len(RAG_CASES), 3),
           "api_latency_ms": lat, "api_latency_median_ms": statistics.median(lat),
           "note": "NL2SQL 37题见 scripts/eval.py 与 eval/results.json；RAG期望doc_id以实际内置文档为准，不匹配如实计0"}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (ROOT / "eval" / "insightflow.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
