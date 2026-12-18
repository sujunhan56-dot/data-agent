import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag import BUILTIN_DOCUMENTS, KnowledgeBase, chunk_text, tokenize


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


# ---------- 内置文档与统计 ----------
def test_builtin_documents(kb):
    assert len(BUILTIN_DOCUMENTS) >= 8
    ids = [d["id"] for d in BUILTIN_DOCUMENTS]
    assert len(ids) == len(set(ids))
    for expected in ("valid-sales", "avg-order-value", "repurchase",
                     "returns-cancellations", "field-dictionary",
                     "yoy-growth", "anomaly-detection", "data-scope"):
        assert expected in kb
    stats = kb.stats()
    assert stats["document_count"] == len(BUILTIN_DOCUMENTS)
    assert stats["chunk_count"] >= stats["document_count"]
    assert stats["vocabulary_size"] > 100
    assert stats["average_chunk_chars"] > 0
    assert set(stats["document_ids"]) == set(ids)


# ---------- 检索命中 ----------
@pytest.mark.parametrize("query,doc_id", [
    ("客单价怎么算", "avg-order-value"),
    ("有效销售口径是什么", "valid-sales"),
    ("复购率怎么定义", "repurchase"),
    ("退货和取消怎么区分", "returns-cancellations"),
    ("同比和环比有什么区别", "yoy-growth"),
    ("数据范围到什么时候", "data-scope"),
    ("异常点怎么判定", "anomaly-detection"),
    ("销售额占比的分母是什么", "revenue-share-ranking"),
    ("customer_id 为空怎么办", "customer-country-dimensions"),
    ("AOV", "avg-order-value"),
])
def test_search_hits_expected_doc(kb, query, doc_id):
    results = kb.search(query, k=3)
    assert results, query
    assert results[0]["doc_id"] == doc_id


def test_search_result_shape_and_order(kb):
    results = kb.search("有效销售口径是什么", k=3)
    assert 1 <= len(results) <= 3
    for r in results:
        assert {"doc_id", "title", "chunk", "citation", "score"} <= set(r)
        assert r["doc_id"] in r["citation"] and r["title"] in r["citation"]
        assert 0 < r["score"] <= 1.0
        assert r["chunk"]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert len(kb.search("有效销售", k=1)) == 1


def test_search_deterministic(kb):
    assert kb.search("客单价怎么算") == kb.search("客单价怎么算")


# ---------- 无关拒答 ----------
@pytest.mark.parametrize("query", [
    "今天天气怎么样适合去爬山吗",
    "量子计算机的原理是什么",
    "怎么做红烧肉",
    "股票明天涨还是跌",
    "足球比赛谁赢了",
])
def test_search_refuses_irrelevant(kb, query):
    assert kb.search(query) == []


def test_search_empty_and_bad_k(kb):
    assert kb.search("") == []
    assert kb.search("   ") == []
    assert kb.search("客单价", k=0) == []
    assert KnowledgeBase([]).search("客单价") == []
    assert KnowledgeBase([]).stats()["document_count"] == 0


def test_search_threshold_configurable():
    strict = KnowledgeBase(min_cosine=0.99)
    assert strict.search("客单价怎么算") == []


# ---------- 增删改 ----------
def test_add_replace_delete():
    kb = KnowledgeBase([])
    n = kb.add_document("promo", "促销口径", "促销订单指使用优惠券的订单, "
                                             "促销销售额单独统计。")
    assert n >= 1 and len(kb) == 1
    assert kb.search("促销订单")[0]["doc_id"] == "promo"

    # 同 id 替换: 文档数不变, 旧内容不再命中
    kb.add_document("promo", "清仓口径", "清仓商品指库存积压的尾货商品。")
    assert len(kb) == 1
    assert kb.search("优惠券") == []
    assert kb.search("清仓商品")[0]["title"] == "清仓口径"

    assert kb.delete_document("promo") is True
    assert kb.delete_document("promo") is False
    assert kb.search("清仓商品") == []
    assert kb.stats()["chunk_count"] == 0


def test_add_document_validation():
    kb = KnowledgeBase([])
    for args in [("", "标题", "正文"), ("x", "", "正文"), ("x", "标题", "  "),
                 (None, "标题", "正文")]:
        with pytest.raises(ValueError):
            kb.add_document(*args)
    assert len(kb) == 0


def test_custom_documents_constructor():
    kb = KnowledgeBase([
        {"id": "a", "title": "苹果口径", "text": "苹果销售额按有效销售统计。"},
        ("b", "香蕉口径", "香蕉销售额按有效销售统计。"),
    ])
    assert len(kb) == 2
    assert kb.search("苹果销售额")[0]["doc_id"] == "a"
    assert "valid-sales" not in kb  # 自定义语料不混入内置文档


# ---------- tokenize / chunk ----------
def test_tokenize_chinese_bigram_and_english():
    assert tokenize("客单价") == ["客单", "单价"]
    assert tokenize("退") == ["退"]
    assert tokenize("Revenue GBP 2011") == ["revenue", "gbp", "2011"]
    assert tokenize("客单价 AOV") == ["客单", "单价", "aov"]
    assert tokenize("") == [] and tokenize(None) == []


def test_chunk_text_respects_max_chars():
    text = "。".join(f"第{i}条口径说明需要仔细核对分子与分母" for i in range(30)) + "。"
    chunks = chunk_text(text, max_chars=60, overlap=15)
    assert len(chunks) > 1
    assert all(len(c) <= 60 for c in chunks)
    assert chunk_text("") == []
    assert chunk_text("短句。") == ["短句。"]


def test_chunk_text_long_sentence_hard_split_with_overlap():
    text = "数" * 500
    chunks = chunk_text(text, max_chars=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 6  # 步长 80: 0,80,...,400
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=0)
