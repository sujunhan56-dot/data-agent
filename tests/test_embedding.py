"""向量 embedding 混合检索测试。

这里用手工假向量只验证融合/拒答/回退逻辑, 不代表语义效果;
真实模型 (bge-small-zh-v1.5) 的效果由 scripts/eval_rag_embedding.py
在同一 RAG 30 题集上与词法路径对照实测, 不进 CI (需下载模型)。
"""
from app.embedding import (
    DEFAULT_MODEL, EmbeddingUnavailable, FastEmbedEmbedder,
    _sanitized_no_proxy, embedder_from_env)
from app.rag import KnowledgeBase

DOCS = [
    ("alpha", "甲口径", "甲指标按订单去重计数, 分母是订单数。"),
    ("beta", "乙口径", "乙指标按客户去重计数, 分母是客户数。"),
]


class FakeEmbedder:
    """按关键词给固定方向的假向量: 含「订单」->[1,0], 含「客户」->[0,1]。"""
    model_name = "fake-for-tests"

    def _vec(self, text):
        if "订单" in text:
            return [1.0, 0.0]
        if "客户" in text:
            return [0.0, 1.0]
        return [0.6, 0.8]  # 与两篇都有中等相似, 低于默认向量阈值上方

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class BrokenEmbedder:
    model_name = "broken-for-tests"

    def embed_documents(self, texts):
        raise EmbeddingUnavailable("模型下载失败 (测试模拟)")

    def embed_query(self, text):
        raise EmbeddingUnavailable("模型下载失败 (测试模拟)")


class QueryBrokenEmbedder(FakeEmbedder):
    def embed_query(self, text):
        raise RuntimeError("推理崩了 (测试模拟)")


def test_dense_only_hit_when_no_lexical_overlap():
    # 查询词不在词表里 (词法零命中), 向量路应能召回。
    kb = KnowledgeBase(DOCS, embedder=FakeEmbedder())
    assert kb.stats()["embedding"] == {
        "enabled": True, "model": "fake-for-tests",
        "dimension": 2, "error": None}
    hits = kb.search("每单平均花多少钱订单", k=3)
    assert hits and hits[0]["doc_id"] == "alpha"
    assert hits[0]["dense_cosine"] == 1.0
    # 纯词法对照: 同一查询无向量路时靠词法也能中, 但 dense 字段为 None
    plain = KnowledgeBase(DOCS)
    plain_hits = plain.search("订单去重", k=3)
    assert plain_hits and plain_hits[0]["dense_cosine"] is None
    assert plain.stats()["embedding"]["enabled"] is False


def test_dense_below_threshold_still_refuses():
    kb = KnowledgeBase(DOCS, embedder=FakeEmbedder(),
                       min_dense_cosine=0.95)
    # 假向量对无关查询给出 0.6/0.8 相似, 低于 0.95 且词法零命中 -> 拒答
    assert kb.search("火星天气怎么样", k=3) == []


def test_broken_embedder_falls_back_to_lexical():
    kb = KnowledgeBase(DOCS, embedder=BrokenEmbedder())
    status = kb.stats()["embedding"]
    assert status["enabled"] is False
    assert "模型下载失败" in status["error"]
    hits = kb.search("订单去重计数", k=3)  # 词法路径照常工作
    assert hits and hits[0]["doc_id"] == "alpha"
    assert hits[0]["dense_cosine"] is None
    # 增删文档不因 embedding 失败而抛错
    kb.add_document("gamma", "丙口径", "丙指标按商品去重计数。")
    assert kb.search("商品去重", k=3)[0]["doc_id"] == "gamma"
    assert kb.delete_document("gamma") is True


def test_query_time_failure_degrades_and_records():
    kb = KnowledgeBase(DOCS, embedder=QueryBrokenEmbedder())
    assert kb.stats()["embedding"]["enabled"] is True
    hits = kb.search("客户去重计数", k=3)
    assert hits and hits[0]["doc_id"] == "beta"  # 词法结果不受影响
    status = kb.stats()["embedding"]
    assert status["enabled"] is False and "查询时降级" in status["error"]


def test_wrong_dimension_vectors_rejected():
    class BadDim(FakeEmbedder):
        def embed_documents(self, texts):
            return [[1.0], [1.0, 0.0]][:len(texts)] if len(texts) == 2 \
                else [[1.0]] * len(texts)
    kb = KnowledgeBase(DOCS, embedder=BadDim())
    assert kb.stats()["embedding"]["enabled"] is False
    assert kb.search("订单去重", k=3)  # 回退词法仍可检索


def test_embedder_from_env_defaults_off():
    assert embedder_from_env({}) is None
    assert embedder_from_env({"INSIGHTFLOW_EMBEDDING_MODEL": "off"}) is None
    assert embedder_from_env({"INSIGHTFLOW_EMBEDDING_MODEL": "  "}) is None
    emb = embedder_from_env({"INSIGHTFLOW_EMBEDDING_MODEL": "default"})
    assert isinstance(emb, FastEmbedEmbedder)
    assert emb.model_name == DEFAULT_MODEL  # 构造不下载, 懒加载
    emb = embedder_from_env({
        "INSIGHTFLOW_EMBEDDING_MODEL": "some/model",
        "INSIGHTFLOW_EMBEDDING_CACHE_DIR": "/tmp/models",
        "INSIGHTFLOW_EMBEDDING_LOCAL_ONLY": "1"})
    assert emb.model_name == "some/model"
    assert emb.cache_dir == "/tmp/models" and emb.local_files_only is True


def test_sanitized_no_proxy_drops_bracketed_ipv6():
    assert _sanitized_no_proxy("localhost,127.0.0.1,::1,[::1]") == \
        "localhost,127.0.0.1,::1"
    assert _sanitized_no_proxy("") == ""
