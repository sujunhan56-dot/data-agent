"""业务知识 RAG: 指标口径文档的确定性检索, 默认纯标准库、无外部调用。

流程: 文档按句切 chunk -> 中文 bigram + 英文词 tokenize ->
TF-IDF 余弦与 BM25 两路打分 -> RRF (Reciprocal Rank Fusion) 融合排序。
可选第三路: 传入 embedder (app/embedding.py, 本地 ONNX 语义模型,
默认关闭) 时加稠密向量余弦一路做混合检索; embedder 不可用时自动
回退两路词法检索, 状态见 stats()["embedding"], 不冒充已启用。
无关问题拒答: 候选 chunk 的 TF-IDF 余弦低于阈值 (默认 0.08) 且
(无向量路或向量余弦低于 min_dense_cosine) 时不返回, 即 search
返回空列表, 调用方应据此回答"知识库中没有相关口径"而不是编造。

内置文档与 app/schema.py 的白名单口径保持一致 (字段、有效销售过滤、
数据范围 2009-12-01 至 2011-12-09、金额单位 GBP)。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

# ---------------------------------------------------------------- 内置文档
BUILTIN_DOCUMENTS: list[dict] = [
    {
        "id": "valid-sales",
        "title": "有效销售口径",
        "text": (
            "有效销售是所有经营指标的默认口径, 过滤条件为 quantity > 0 "
            "AND price > 0 AND invoice NOT LIKE 'C%'。即只统计数量为正、"
            "单价为正、且订单号不以 C 开头的行。取消单、退货行和零价行"
            "不计入销售额、订单数、客单价等指标。销售额是有效销售行的 "
            "revenue 之和, revenue 等于 quantity 乘以 price, 单位为英镑 GBP。"
            "如果问题明确要求包含退货或取消, 必须单独说明口径变化, "
            "不能与有效销售口径混算。"
        ),
    },
    {
        "id": "avg-order-value",
        "title": "客单价口径",
        "text": (
            "客单价 (average order value, AOV) 等于有效销售额除以有效订单数, "
            "订单数按 invoice 去重计数, 不是按行数计数, 因为一张订单可以"
            "包含多行商品。客单价与件均价不同: 件均价是单价 price 的平均, "
            "客单价反映每张订单平均花多少钱。客单价也不同于人均消费, "
            "人均消费的分母是去重客户数 customer_id。计算客单价时分子分母"
            "必须使用同一套有效销售过滤, 否则退货行会同时压低分子并虚增分母。"
        ),
    },
    {
        "id": "repurchase",
        "title": "复购口径",
        "text": (
            "复购客户指在观察窗口内有效销售订单数大于等于 2 的客户, "
            "按 customer_id 分组、invoice 去重计数。复购率等于复购客户数"
            "除以有购买记录的客户总数。customer_id 为 NULL 的行无法归属"
            "客户, 计算复购时必须排除, 这类行约占两成多, 所以复购率的"
            "分母只是可识别客户。复购率受观察窗口长度影响: 窗口越长越容易"
            "凑满两单, 跨期比较复购率时要使用等长窗口。复购订单占比是另一"
            "指标, 指复购客户的订单数占全部订单数的比例, 不要与复购率混淆。"
        ),
    },
    {
        "id": "returns-cancellations",
        "title": "退货与取消口径",
        "text": (
            "订单号 invoice 以 C 开头的是取消单; quantity 为负的行是退货行;"
            "price 小于等于 0 的行多为零价或调整行。三类行都不计入有效销售。"
            "退货金额通常取退货行 revenue 之和的相反数, 即负数金额的绝对值;"
            "退货率可以用退货金额除以有效销售额, 也可以用退货行数除以总行数,"
            "引用时必须注明是哪一种。取消单与退货行可能重叠, 统计退货和取消"
            "时要避免同一行重复计数。分析销售额下降时应先看退货金额是否放大,"
            "再看有效销售本身的变化。"
        ),
    },
    {
        "id": "field-dictionary",
        "title": "字段含义",
        "text": (
            "transactions 表每行是一张订单中的一行商品。invoice 是订单号, "
            "以 C 开头为取消单; stock_code 是商品编码; description 是商品名称, "
            "可以为 NULL; quantity 是数量, 退货或取消时为负; invoice_date 是"
            "下单时间, 格式为 YYYY-MM-DD HH:MM:SS; price 是单价, 单位英镑 GBP;"
            "customer_id 是客户 ID, 可以为 NULL; country 是国家或地区;"
            "revenue 是行金额, 等于 quantity 乘以 price。按月、季度、星期"
            "分析时从 invoice_date 派生时间维度, 按客户分析时注意 customer_id "
            "缺失行无法归属。"
        ),
    },
    {
        "id": "yoy-growth",
        "title": "同比与环比口径",
        "text": (
            "环比是本期相对上一期的变化率, 公式为 (本期 - 上期) / |上期|;"
            "同比是本期相对上一年同期的变化率, 月度数据即与 12 个月前同月"
            "比较。同比能消除季节性, 环比反映短期动量, 零售数据季节性强, "
            "看趋势优先用同比, 看拐点参考环比。对照期为 0 或缺失时变化率"
            "无定义, 应记为空而不是 0。注意数据末月 2011 年 12 月只到 12 月 "
            "9 日, 是不完整月份, 其环比和同比会系统性偏低, 引用时必须注明。"
        ),
    },
    {
        "id": "anomaly-detection",
        "title": "异常检测口径",
        "text": (
            "月度或类别序列的异常点用 MAD 修正 z 分数判定: z 等于 0.6745 "
            "乘以 (x - 中位数) 再除以 MAD, MAD 是绝对偏差的中位数。"
            "绝对值大于 3.5 判为异常。MAD 方法对异常值本身不敏感, 比均值加"
            "标准差更稳健。发现异常点后先排查数据原因, 如月份不完整、"
            "大客户集中下单、退货集中入账, 再考虑业务原因; 异常只是提示"
            "值得核查的位置, 不能直接当作归因结论。序列太短或过半数值相同"
            "时异常判定不可靠。"
        ),
    },
    {
        "id": "data-scope",
        "title": "数据范围与单位",
        "text": (
            "数据来自 UCI Online Retail II 在线零售交易数据, 时间范围为 "
            "2009 年 12 月 1 日至 2011 年 12 月 9 日, 金额单位为英镑 GBP。"
            "2011 年 12 月只有上旬数据, 是不完整月份, 与完整月份直接比较"
            "会低估。数据覆盖多个国家和地区, customer_id 有相当比例缺失, "
            "客户类指标只能基于可识别客户。所有金额结论应带英镑单位或注明 "
            "GBP, 不要默认换算成人民币。超出数据时间范围的问题无法用本数据"
            "回答, 应明确说明数据边界。"
        ),
    },
    {
        "id": "revenue-share-ranking",
        "title": "销售额占比与排名口径",
        "text": (
            "类别占比等于该类别有效销售额除以全部有效销售额, 分母是全量"
            "合计而不是返回的 Top N 行合计; 只看 Top N 时要区分全量占比与"
            "返回行内占比。排名按指标降序, 累计份额是排名靠前类别占比的"
            "累加, 常用于看头部集中度, 例如前五大国家累计占多少。并列时"
            "排名顺序应保持确定性。占比的分母口径必须与分子一致, 分子用"
            "有效销售时分母也必须用有效销售总额。"
        ),
    },
    {
        "id": "customer-country-dimensions",
        "title": "客户与国家维度口径",
        "text": (
            "按国家 country 分析时, 销售额和订单数包含 customer_id 缺失的行,"
            "因为国家字段不缺失; 按客户 customer_id 分析时则必须排除缺失行,"
            "两类结论的覆盖范围不同, 不能直接互相推导。客户数按 customer_id "
            "去重, 订单数按 invoice 去重, 商品数按 stock_code 去重。"
            "description 为空不代表商品不存在, 商品维度应以 stock_code 为准。"
            "星期和季度维度由 invoice_date 派生, 注意跨年同季度比较要用同比"
            "口径。"
        ),
    },
]

# ---------------------------------------------------------------- 切分与分词
_SENTENCE_RE = re.compile(r"[^。；;.!?！？\n]+[。；;.!?！？]?")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u3400-\u4dbf\u4e00-\u9fff]+")


def chunk_text(text: str, max_chars: int = 240, overlap: int = 40) -> list[str]:
    """按段落/句子切 chunk, 每块不超过 max_chars (超长单句硬切并带 overlap)。

    相邻块之间以尾句做重叠 (尾句长度不超过 overlap 时), 避免口径定义
    被切在块边界上丢失上下文。空文本返回 []。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须为正")
    overlap = max(0, min(overlap, max_chars - 1))
    sentences: list[str] = []
    for para in re.split(r"\n+", text or ""):
        for s in _SENTENCE_RE.findall(para):
            s = s.strip()
            if s:
                sentences.append(s)

    chunks: list[str] = []
    current = ""
    for s in sentences:
        if len(s) > max_chars:  # 超长单句: 先收尾当前块, 再硬切
            if current:
                chunks.append(current)
                current = ""
            step = max_chars - overlap
            for start in range(0, len(s), step):
                piece = s[start:start + max_chars]
                if piece:
                    chunks.append(piece)
                if start + max_chars >= len(s):
                    break
            continue
        if not current:
            current = s
        elif len(current) + len(s) <= max_chars:
            current += s
        else:
            chunks.append(current)
            tail = _SENTENCE_RE.findall(current)
            seed = tail[-1].strip() if tail else ""
            current = seed + s if 0 < len(seed) <= overlap \
                and len(seed) + len(s) <= max_chars else s
    if current:
        chunks.append(current)
    return chunks


def tokenize(text: str) -> list[str]:
    """中文按 bigram 切分 (单字成词), 英文/数字按词切分并小写。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer((text or "").lower()):
        piece = match.group(0)
        if "\u3400" <= piece[0] <= "\u9fff":
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


# ---------------------------------------------------------------- 知识库
class KnowledgeBase:
    """内存业务知识库: TF-IDF 余弦 + BM25 (+可选向量路), RRF 融合。

    documents 为 None 时加载内置业务文档; 传空列表得到空库;
    元素可以是 {id/doc_id, title, text} 字典或 (id, title, text) 元组。
    min_cosine 是词法拒答阈值: 最高 TF-IDF 余弦低于它、且向量路
    (若启用) 最高余弦低于 min_dense_cosine 时 search 返回 []。
    embedder 须提供 embed_documents(list[str]) 与 embed_query(str),
    返回 L2 归一化向量; 为 None (默认) 时纯词法检索, 行为与此前一致。
    embedder 在建索引或查询时失败会自动降级词法路径并记录状态。
    语料规模小, 每次增删后全量重建索引, 保证结果确定且无增量漂移。
    """

    _RRF_K = 60
    _BM25_K1 = 1.5
    _BM25_B = 0.75

    def __init__(self, documents: Iterable | None = None, *,
                 min_cosine: float = 0.08,
                 chunk_size: int = 240, chunk_overlap: int = 40,
                 embedder=None, min_dense_cosine: float = 0.48):
        self.min_cosine = min_cosine
        self.min_dense_cosine = min_dense_cosine
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._embedder = embedder
        self._embedding_status: dict = {
            "enabled": False,
            "model": getattr(embedder, "model_name", None),
            "dimension": None,
            "error": None if embedder is not None else "未启用 (默认词法检索)",
        }
        self._docs: dict[str, dict] = {}
        self._chunks: list[dict] = []
        self._idf_tfidf: dict[str, float] = {}
        self._idf_bm25: dict[str, float] = {}
        self._avg_len = 0.0
        source = BUILTIN_DOCUMENTS if documents is None else documents
        for doc in source:
            if isinstance(doc, dict):
                self._store(doc.get("id", doc.get("doc_id")),
                            doc.get("title"), doc.get("text"))
            else:
                doc_id, title, text = doc
                self._store(doc_id, title, text)
        self._rebuild()

    # -- 增删 ------------------------------------------------------------
    def _store(self, doc_id, title, text) -> None:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("文档 id 必须为非空字符串")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("文档 title 必须为非空字符串")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("文档 text 必须为非空字符串")
        self._docs[doc_id] = {"id": doc_id, "title": title, "text": text}

    def add_document(self, id: str, title: str, text: str) -> int:
        """添加文档, 同 id 直接替换旧文档; 返回该文档切出的 chunk 数。"""
        self._store(id, title, text)
        self._rebuild()
        return sum(1 for c in self._chunks if c["doc_id"] == id)

    def delete_document(self, id: str) -> bool:
        """删除文档; 存在并删除返回 True, 不存在返回 False。"""
        if id not in self._docs:
            return False
        del self._docs[id]
        self._rebuild()
        return True

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    # -- 索引 ------------------------------------------------------------
    def _rebuild(self) -> None:
        self._chunks = []
        for doc in self._docs.values():
            pieces = chunk_text(doc["text"], self.chunk_size, self.chunk_overlap)
            for idx, piece in enumerate(pieces):
                # 标题词加倍计入, 让"客单价怎么算"这类标题型问题命中更稳。
                tokens = tokenize(doc["title"]) * 2 + tokenize(piece)
                self._chunks.append({
                    "doc_id": doc["id"], "title": doc["title"],
                    "chunk": piece, "chunk_index": idx,
                    "tf": Counter(tokens), "length": len(tokens),
                })
        n = len(self._chunks)
        df: Counter = Counter()
        for c in self._chunks:
            df.update(c["tf"].keys())
        self._idf_tfidf = {
            t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        self._idf_bm25 = {
            t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._avg_len = (sum(c["length"] for c in self._chunks) / n) if n else 0.0
        for c in self._chunks:  # 预计算 L2 归一化 TF-IDF 向量
            vec = {t: (1.0 + math.log(f)) * self._idf_tfidf[t]
                   for t, f in c["tf"].items()}
            norm = math.sqrt(sum(w * w for w in vec.values()))
            c["vector"] = {t: w / norm for t, w in vec.items()} if norm else {}
            c["dense"] = None
        self._rebuild_dense()

    def _rebuild_dense(self) -> None:
        """向量路建索引: 失败只降级这一路, 词法索引不受影响。"""
        if self._embedder is None:
            return
        status = {"enabled": False,
                  "model": getattr(self._embedder, "model_name", None),
                  "dimension": None, "error": None}
        if not self._chunks:
            status["error"] = "知识库为空, 未建向量索引"
            self._embedding_status = status
            return
        try:
            texts = [f"{c['title']} {c['chunk']}" for c in self._chunks]
            vectors = self._embedder.embed_documents(texts)
            if len(vectors) != len(self._chunks):
                raise ValueError(
                    f"向量数 {len(vectors)} 与 chunk 数 "
                    f"{len(self._chunks)} 不一致")
            dims = {len(v) for v in vectors}
            if len(dims) != 1 or 0 in dims:
                raise ValueError(f"向量维度不一致: {sorted(dims)}")
            if not all(math.isfinite(x) for v in vectors for x in v):
                raise ValueError("向量含非有限值")
        except Exception as e:  # 回退词法路径, 不让增删文档因此失败
            status["error"] = f"{type(e).__name__}: {e}"[:300]
            self._embedding_status = status
            return
        for c, v in zip(self._chunks, vectors):
            c["dense"] = [float(x) for x in v]
        status.update(enabled=True, dimension=len(vectors[0]))
        self._embedding_status = status

    # -- 检索 ------------------------------------------------------------
    def _dense_scores(self, query: str) -> dict[int, float]:
        """向量路余弦 (向量已归一化, 点积即余弦); 不可用时返回 {}。

        查询时推理失败会把向量路整体降级并记录状态, 本次及后续
        检索走词法路径, 不让单次推理异常打断问答。
        """
        if self._embedder is None or not self._embedding_status["enabled"]:
            return {}
        try:
            q = self._embedder.embed_query(query)
            dim = self._embedding_status["dimension"]
            if len(q) != dim or not all(math.isfinite(x) for x in q):
                raise ValueError("查询向量维度与索引不一致或含非有限值")
        except Exception as e:
            self._embedding_status = {
                **self._embedding_status, "enabled": False,
                "error": f"查询时降级: {type(e).__name__}: {e}"[:300]}
            for c in self._chunks:
                c["dense"] = None
            return {}
        return {i: sum(a * b for a, b in zip(q, c["dense"]))
                for i, c in enumerate(self._chunks) if c["dense"] is not None}

    def search(self, query: str, k: int = 3) -> list[dict]:
        """检索最相关 chunk, 返回 [{doc_id, title, chunk, citation, score, ...}]。

        score 是归一化 RRF 融合分 (0~1, 各路都排第一时为 1);
        另附 tfidf_cosine、bm25 与 dense_cosine (向量路未启用时为
        None) 原始分便于核查。无关问题 (词法余弦低于 min_cosine 且
        向量余弦低于 min_dense_cosine) 或空查询返回 [], 即拒答。
        """
        if k <= 0 or not self._chunks or not (query or "").strip():
            return []
        q_tf = Counter(t for t in tokenize(query)
                       if t in self._idf_tfidf)
        cosine: dict[int, float] = {}
        bm25: dict[int, float] = {}
        if q_tf:
            q_vec = {t: (1.0 + math.log(f)) * self._idf_tfidf[t]
                     for t, f in q_tf.items()}
            q_norm = math.sqrt(sum(w * w for w in q_vec.values()))
            q_vec = {t: w / q_norm for t, w in q_vec.items()}
            for i, c in enumerate(self._chunks):
                cos = sum(w * c["vector"].get(t, 0.0)
                          for t, w in q_vec.items())
                if cos <= 0:
                    continue
                cosine[i] = cos
                score = 0.0
                for t in q_tf:
                    f = c["tf"].get(t, 0)
                    if f:
                        denom = f + self._BM25_K1 * (
                            1 - self._BM25_B
                            + self._BM25_B * c["length"] / self._avg_len)
                        score += self._idf_bm25[t] * f \
                            * (self._BM25_K1 + 1) / denom
                bm25[i] = score

        dense = self._dense_scores(query)
        candidates = sorted(
            {i for i, cos in cosine.items() if cos >= self.min_cosine}
            | {i for i, cos in dense.items()
               if cos >= self.min_dense_cosine})
        if not candidates:
            return []

        def ranks(scores: dict[int, float]) -> dict[int, int]:
            ordered = sorted(scores, key=lambda i: (-scores[i], i))
            return {i: r + 1 for r, i in enumerate(ordered)}

        # 各路只对过该路阈值的 chunk 排名: 低于阈值的弱命中不算证据,
        # 否则纯语义强命中 (只有向量路) 会被词法弱命中压过。
        lex_pass = {i: c for i, c in cosine.items() if c >= self.min_cosine}
        legs = [ranks(lex_pass),
                ranks({i: bm25[i] for i in lex_pass})] if lex_pass else []
        dense_pass = {i: c for i, c in dense.items()
                      if c >= self.min_dense_cosine}
        if dense_pass:
            legs.append(ranks(dense_pass))
        max_rrf = len(legs) / (self._RRF_K + 1)
        fused = {}
        for i in candidates:
            raw = sum(1.0 / (self._RRF_K + leg[i])
                      for leg in legs if i in leg)
            fused[i] = raw / max_rrf if max_rrf else 0.0
        ordered = sorted(
            candidates,
            key=lambda i: (-fused[i], -cosine.get(i, 0.0),
                           -dense.get(i, 0.0), i))[:k]
        return [{
            "doc_id": self._chunks[i]["doc_id"],
            "title": self._chunks[i]["title"],
            "chunk": self._chunks[i]["chunk"],
            "chunk_id": f"{self._chunks[i]['doc_id']}#"
                        f"{self._chunks[i]['chunk_index']}",
            "citation": f"[{self._chunks[i]['doc_id']}] "
                        f"{self._chunks[i]['title']}",
            "score": fused[i],
            "tfidf_cosine": cosine.get(i, 0.0),
            "bm25": bm25.get(i, 0.0),
            "dense_cosine": dense.get(i) if dense else None,
        } for i in ordered]

    def stats(self) -> dict:
        """知识库规模统计。"""
        n = len(self._chunks)
        return {
            "document_count": len(self._docs),
            "chunk_count": n,
            "vocabulary_size": len(self._idf_tfidf),
            "average_chunk_chars": (
                sum(len(c["chunk"]) for c in self._chunks) / n if n else 0.0),
            "average_chunk_tokens": self._avg_len,
            "document_ids": list(self._docs),
            "embedding": dict(self._embedding_status),
        }
