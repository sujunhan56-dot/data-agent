"""向量 embedding 混合检索对照评测 (需可选依赖 + 模型, 不进 CI)。

同一 RAG 30 题集 (回归 8 + 留出 8 + 扩题 14) + 5 题拒答, 分别跑
纯词法 (TF-IDF/BM25) 与混合 (词法 + 本地 ONNX embedding 三路 RRF),
输出 Recall@3 / MRR / NDCG@3 对照与逐题差异, 结果写入
eval/rag_embedding_results.json。变差如实呈现, 不删题不改期望。

前置: pip install -r requirements-embedding.txt
运行: .venv/bin/python scripts/eval_rag_embedding.py
模型默认 BAAI/bge-small-zh-v1.5 (可用 INSIGHTFLOW_EMBEDDING_MODEL
指定其他 fastembed 模型); 首次运行下载模型 (约 91MB), 之后离线。
模型不可用时明确报错退出码 2, 不假装通过。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embedding import DEFAULT_MODEL, FastEmbedEmbedder  # noqa: E402
from app.rag import KnowledgeBase  # noqa: E402
from scripts.eval_holdout import RAG_CASES as HOLDOUT_CASES  # noqa: E402
from scripts.eval_rag import (  # noqa: E402
    EXPANDED_CASES, REFUSAL_CASES, REGRESSION_CASES, _score, _score_refusal)


def main() -> int:
    model_name = (os.environ.get("INSIGHTFLOW_EMBEDDING_MODEL") or "").strip()
    if model_name.lower() in {"", "default", "1", "true", "off"}:
        model_name = DEFAULT_MODEL
    embedder = FastEmbedEmbedder(
        model_name=model_name,
        cache_dir=(os.environ.get("INSIGHTFLOW_EMBEDDING_CACHE_DIR")
                   or "").strip() or None,
        local_files_only=(os.environ.get("INSIGHTFLOW_EMBEDDING_LOCAL_ONLY")
                          or "").strip().lower() in {"1", "true", "yes"})

    total_cases = REGRESSION_CASES + list(HOLDOUT_CASES) + EXPANDED_CASES
    lexical = KnowledgeBase()
    lex_metrics, lex_results = _score(lexical, total_cases)
    lex_refusal, _ = _score_refusal(lexical, REFUSAL_CASES)

    t0 = time.perf_counter()
    hybrid = KnowledgeBase(embedder=embedder)  # 建索引触发模型加载/下载
    index_seconds = round(time.perf_counter() - t0, 2)
    status = hybrid.stats()["embedding"]
    if not status["enabled"]:
        print(f"embedding 不可用, 未做对照: {status['error']}",
              file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    hyb_metrics, hyb_results = _score(hybrid, total_cases)
    hyb_refusal, hyb_refusal_results = _score_refusal(hybrid, REFUSAL_CASES)
    query_seconds = round(time.perf_counter() - t0, 2)

    diffs = []
    for lex, hyb in zip(lex_results, hyb_results):
        if lex["rank"] != hyb["rank"]:
            diffs.append({"question": lex["question"],
                          "expected": lex["expected"],
                          "lexical_rank": lex["rank"],
                          "hybrid_rank": hyb["rank"],
                          "lexical_got": lex["got"],
                          "hybrid_got": hyb["got"]})
    out = {
        "note": "同一 30 题集 (回归8+留出8+扩题14) + 5 题拒答; "
                "词法=TF-IDF/BM25 两路 RRF, 混合=再加向量余弦第三路 RRF; "
                "小语料 (10 文档) 指标不代表大规模效果。",
        "model": model_name,
        "embedding_status": status,
        "index_seconds_including_model_load": index_seconds,
        "query_seconds_35_questions": query_seconds,
        "lexical": {"total": lex_metrics, "refusal": lex_refusal},
        "hybrid": {"total": hyb_metrics, "refusal": hyb_refusal},
        "rank_diffs": diffs,
        "hybrid_refusal_results": hyb_refusal_results,
        "hybrid_results": hyb_results,
    }
    out_path = ROOT / "eval" / "rag_embedding_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    for name, m, r in (("词法", lex_metrics, lex_refusal),
                       ("混合", hyb_metrics, hyb_refusal)):
        print(f"{name}: Recall@3 {m['recall_at_3']} MRR {m['mrr']} "
              f"NDCG@3 {m['ndcg_at_3']} 拒答 {r['accuracy']}")
    print(f"模型 {model_name} 维度 {status['dimension']}; "
          f"建索引(含加载) {index_seconds}s, 35 题查询 {query_seconds}s")
    for d in diffs:
        print(f"排名变化: {d['question']} 期望 {d['expected']} "
              f"词法 rank={d['lexical_rank']} -> 混合 rank={d['hybrid_rank']}")
    print(f"明细: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
