"""可选向量 embedding: 本地 ONNX 模型 (fastembed), 无 key、数据不出本机。

设计边界 (与 docs/TASK_BACKLOG.md 大件2 验收一致):
- 默认关闭: 未设置 INSIGHTFLOW_EMBEDDING_MODEL 时 from_env() 返回 None,
  知识库走原 TF-IDF/BM25 词法路径, 不下载任何模型、不发外部请求。
- 启用方式: INSIGHTFLOW_EMBEDDING_MODEL=default (或具体模型名, 如
  BAAI/bge-small-zh-v1.5), 并安装可选依赖 requirements-embedding.txt。
  首次启用会从 Hugging Face 下载模型到缓存目录 (bge-small-zh-v1.5
  的 ONNX 版约 91MB, 512 维); 下载完成后可离线运行, 设置
  INSIGHTFLOW_EMBEDDING_LOCAL_ONLY=1 可禁止联网、只用本地缓存,
  缓存缺失时明确失败并回退词法路径。
- 失败即回退: 依赖未装、下载失败、推理异常都抛 EmbeddingUnavailable,
  由 app/rag.py 捕获后降级为词法检索, 不让问答接口因此不可用。
  加载失败会被记住, 本进程内不再重试下载 (重启后重试)。
- 这里是真实语义 embedding 模型, 不是哈希向量; 模型名/维度/状态
  通过 KnowledgeBase.stats() 如实暴露, 不冒充已启用。
"""
from __future__ import annotations

import math
import os
import threading

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
_DEFAULT_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "insightflow-models")
_OFF_VALUES = {"", "off", "none", "0", "false", "disabled"}


class EmbeddingUnavailable(RuntimeError):
    """embedding 不可用 (依赖/模型/推理失败), 调用方应回退词法检索。"""


def _sanitized_no_proxy(value: str) -> str:
    """去掉 NO_PROXY 里带方括号的 IPv6 条目。

    部分环境把 [::1] 写进 NO_PROXY, httpx (huggingface_hub 的下载
    客户端) 解析时会抛 InvalidURL, 导致模型下载在发请求前就失败。
    仅在加载模型期间临时使用过滤后的值, 加载后恢复原环境。
    """
    parts = [p.strip() for p in (value or "").split(",")]
    return ",".join(p for p in parts if p and "[" not in p)


def _normalize(vec) -> list[float]:
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in vals))
    if not norm or not math.isfinite(norm):
        raise EmbeddingUnavailable("embedding 向量为空或非有限值")
    return [x / norm for x in vals]


class FastEmbedEmbedder:
    """fastembed (ONNX Runtime) 懒加载封装; 构造时不下载、不推理。"""

    def __init__(self, model_name: str = DEFAULT_MODEL,
                 cache_dir: str | None = None,
                 local_files_only: bool = False):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name 必须为非空字符串")
        self.model_name = model_name.strip()
        self.cache_dir = cache_dir or _DEFAULT_CACHE_DIR
        self.local_files_only = bool(local_files_only)
        self._model = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise EmbeddingUnavailable(self._load_error)
        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error is not None:
                raise EmbeddingUnavailable(self._load_error)
            saved = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
            try:
                for key, val in saved.items():
                    if val and "[" in val:
                        os.environ[key] = _sanitized_no_proxy(val)
                from fastembed import TextEmbedding
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    local_files_only=self.local_files_only)
            except Exception as e:  # 依赖缺失/下载失败/模型名错误统一回退
                self._load_error = (
                    f"embedding 模型 {self.model_name} 不可用: "
                    f"{type(e).__name__}: {e}")[:300]
                raise EmbeddingUnavailable(self._load_error) from e
            finally:
                for key, val in saved.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
            return self._model

    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            fn = getattr(model, "query_embed" if is_query else "passage_embed",
                         None) or model.embed
            vectors = [_normalize(v) for v in fn(texts)]
        except EmbeddingUnavailable:
            raise
        except Exception as e:
            raise EmbeddingUnavailable(
                f"embedding 推理失败: {type(e).__name__}: {e}") from e
        if len(vectors) != len(texts):
            raise EmbeddingUnavailable(
                f"embedding 返回 {len(vectors)} 个向量, 期望 {len(texts)} 个")
        dims = {len(v) for v in vectors}
        if len(dims) != 1 or 0 in dims:
            raise EmbeddingUnavailable(f"embedding 维度不一致: {sorted(dims)}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档/chunk 向量 (L2 归一化, 余弦即点积)。"""
        return self._embed(list(texts), is_query=False)

    def embed_query(self, text: str) -> list[float]:
        """查询向量 (bge 等模型带检索指令前缀, 由 fastembed 处理)。"""
        return self._embed([text], is_query=True)[0]


def embedder_from_env(env: dict | None = None) -> FastEmbedEmbedder | None:
    """按环境变量决定是否启用 embedding; 未设置/关闭值返回 None。

    INSIGHTFLOW_EMBEDDING_MODEL: 未设置或 off = 关闭 (默认);
    default/1/true = DEFAULT_MODEL; 其他值视为 fastembed 模型名。
    INSIGHTFLOW_EMBEDDING_CACHE_DIR: 模型缓存目录。
    INSIGHTFLOW_EMBEDDING_LOCAL_ONLY=1: 只用本地缓存, 不联网下载。
    """
    env = os.environ if env is None else env
    raw = (env.get("INSIGHTFLOW_EMBEDDING_MODEL") or "").strip()
    if raw.lower() in _OFF_VALUES:
        return None
    model_name = DEFAULT_MODEL if raw.lower() in {"default", "1", "true"} \
        else raw
    return FastEmbedEmbedder(
        model_name=model_name,
        cache_dir=(env.get("INSIGHTFLOW_EMBEDDING_CACHE_DIR") or "").strip()
        or None,
        local_files_only=(env.get("INSIGHTFLOW_EMBEDDING_LOCAL_ONLY")
                          or "").strip().lower() in {"1", "true", "yes"})
