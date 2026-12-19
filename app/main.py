"""FastAPI 入口。

接口:
  GET  /            前端页
  GET  /health      健康检查 + 数据概览
  GET  /schema      白名单 schema
  GET  /examples    示例问题
  POST /ask         {question, session_id?} 自然语言问数 (多智能体编排)
  POST /query       {sql}      直查 SQL (过同一套安全校验)
  GET  /dictionary  数据字典
  GET  /quality     数据质量报告
  POST /rag/search  {query, k?} 业务口径检索
  GET  /rag/stats   知识库统计
  POST /rag/docs    {id, title, text} 新增/更新口径文档
  DELETE /rag/docs/{doc_id}    删除口径文档
  DELETE /sessions/{session_id} 清除会话记忆
  POST /datasets    {name, csv_text} 上传 CSV 数据集 (内存, 上限见 app/datasets.py)
  GET  /datasets    数据集列表; GET/DELETE /datasets/{id} 详情/删除
  POST /datasets/{id}/aggregate {group_by, metric?, agg, limit?} 分组聚合
  POST /report/export {question, format: md|html|csv} 报告下载
  (设置 INSIGHTFLOW_API_KEY 后, /query 与写/删接口需 X-API-Key 头)
  限流: /ask /query /rag/search 每 IP 默认 300 次/分钟 (env
  INSIGHTFLOW_RATE_LIMIT_PER_MINUTE, 0=禁用), 超限 429;
  重查询并发默认 4 (env INSIGHTFLOW_MAX_CONCURRENT_QUERIES),
  等待 5 秒仍满返回 503。/ask 响应附 RAG 口径 citations。
启动: .venv/bin/uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import json
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .chart import chart_spec
from .conclusion import conclude
from .nl2sql import NlParseError, llm_available, llm_info, nl2sql
from .schema import TABLES, schema_text
from .dialect import (POSTGRESQL, SQLITE, DatabaseConfig, DialectError,
                      config_from_env, redact_url)
from .sql_guard import SqlRejected, run_query
from .agents import InsightFlow, clear_session
from .quality import data_dictionary, quality_report
from .ratelimit import RateLimiter
from .datasets import DatasetError, DatasetStore
from .report import render_csv, render_html, render_markdown
try:
    from .embedding import embedder_from_env
    from .rag import BUILTIN_DOCUMENTS, KnowledgeBase
    # 向量路默认关闭 (INSIGHTFLOW_EMBEDDING_MODEL 未设置); 启用后
    # 模型不可用会自动回退词法检索, 状态见 GET /rag/stats。
    _kb = KnowledgeBase(embedder=embedder_from_env())
    _BUILTIN_IDS = {d["id"] for d in BUILTIN_DOCUMENTS}
except Exception:
    _kb = None
    _BUILTIN_IDS = set()


def _require_api_key(x_api_key: str | None) -> None:
    """可选 API Key 鉴权 (2026-12-18 安全审计新增)。

    设置环境变量 INSIGHTFLOW_API_KEY 后, 写接口与直查 SQL 必须带
    X-API-Key 头; 未设置时保持本地演示的开放模式 (部署到公网前
    必须设置, 或置于反向代理鉴权之后)。每次调用读环境, 便于测试
    与运行时轮换。"""
    expected = os.environ.get("INSIGHTFLOW_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="缺少或错误的 X-API-Key")

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("DATA_AGENT_DB", ROOT / "data" / "retail.db"))


def _db_config() -> DatabaseConfig:
    """当前数据库配置: INSIGHTFLOW_DATABASE_URL 优先 (PostgreSQL),
    未设置时 SQLite 默认路径, 与历史行为一致。每次调用读环境,
    便于测试与运行时切换; 配置非法收敛为 SqlRejected (422/503),
    不把连接串原文带进错误信息。"""
    try:
        return config_from_env(DB_PATH)
    except DialectError as exc:
        raise SqlRejected(f"数据库配置非法: {exc}") from exc

app = FastAPI(title="InsightFlow 企业级智能数据分析平台", version="2.0.0")

# ---- 限流与并发闸（进程内；多实例部署需网关层再做全局限流）----
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default

app.state.rate_limiter = RateLimiter(
    _env_int("INSIGHTFLOW_RATE_LIMIT_PER_MINUTE", 300), window_seconds=60.0)
app.state.query_semaphore = threading.BoundedSemaphore(
    max(1, _env_int("INSIGHTFLOW_MAX_CONCURRENT_QUERIES", 4)))
app.state.query_wait_seconds = 5.0
_RATE_LIMITED_PATHS = {"/ask", "/query", "/rag/search", "/datasets",
                       "/report/export"}
app.state.dataset_store = DatasetStore()

@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    if request.url.path in _RATE_LIMITED_PATHS:
        client = request.client.host if request.client else "unknown"
        ok, retry = request.app.state.rate_limiter.allow(client)
        if not ok:
            return JSONResponse(
                status_code=429,
                content={"detail": "请求过于频繁，请稍后重试"},
                headers={"Retry-After": str(max(1, math.ceil(retry)))})
    return await call_next(request)

def _run_heavy(fn):
    """重查询并发闸：信号量满时最多等 5 秒，仍满返回 503 而非无限排队。"""
    sem = app.state.query_semaphore
    if not sem.acquire(timeout=app.state.query_wait_seconds):
        raise HTTPException(status_code=503,
                            detail="查询并发已满，请稍后重试",
                            headers={"Retry-After": "5"})
    try:
        return fn()
    finally:
        sem.release()

EXAMPLES = [
    "2011年每月销售额趋势",
    "销售额最高的10个国家",
    "2011年总销售额是多少",
    "销量最高的10个商品",
    "每个月订单数趋势",
    "英国2011年每月销售额",
    "消费最高的10个客户",
    "2010年客单价是多少",
    "各国家销售额占比",
    "2011年每月销售额同比",
    "复购客户占比是多少",
    "各国家每月销售额",
    "销售额和订单数按月趋势",
    "人均消费是多少",
    "退货率是多少",
    "销售额超过10万的国家有哪些",
    "每月新增客户数",
    "累计销售额按月",
    "哪个时段销售额最高",
]


class AskBody(BaseModel):
    question: str = Field(max_length=500)
    session_id: str | None = Field(default=None, max_length=64)


class RagBody(BaseModel):
    query: str = Field(max_length=500)
    k: int = Field(default=3, ge=1, le=10)


class DocBody(BaseModel):
    id: str = Field(max_length=100)
    title: str = Field(max_length=200)
    text: str = Field(max_length=50_000)


class QueryBody(BaseModel):
    sql: str = Field(max_length=10_000)


class DatasetBody(BaseModel):
    name: str = Field(max_length=200)
    csv_text: str = Field(max_length=5_000_000)


class AggregateBody(BaseModel):
    group_by: str = Field(max_length=200)
    metric: str | None = Field(default=None, max_length=200)
    agg: str = Field(default="count", max_length=20)
    limit: int = Field(default=20, ge=1, le=100)


class ReportBody(BaseModel):
    question: str = Field(max_length=500)
    session_id: str | None = Field(default=None, max_length=64)
    format: str = Field(default="md", max_length=10)


@app.get("/")
def index():
    """托管单页前端 (原生 JS/canvas, 无构建步骤)。"""
    return FileResponse(ROOT / "static" / "index.html")


@lru_cache(maxsize=4)
def _db_info(config: DatabaseConfig) -> dict:
    """行数/时间范围: SQLite 优先读建库 stats.json 免全表扫描;
    PostgreSQL 直接查 (COUNT/MIN/MAX, 结果按配置缓存)。"""
    if config.dialect == SQLITE:
        stats_path = Path(config.sqlite_path).parent / "stats.json"
        if stats_path.exists():
            s = json.loads(stats_path.read_text(encoding="utf-8"))
            return {"rows": s["rows_total"], "date_min": s["date_min"],
                    "date_max": s["date_max"]}
    info = run_query(config,
                     "SELECT COUNT(*) AS rows, MIN(invoice_date) AS date_min, "
                     "MAX(invoice_date) AS date_max FROM transactions")
    return dict(zip(info["columns"], info["rows"][0]))


@app.get("/health")
def health():
    """健康检查: 库未构建/不可达返回 503 并提示下一步。"""
    try:
        config = _db_config()
    except SqlRejected as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if config.dialect == SQLITE and not Path(config.sqlite_path).exists():
        raise HTTPException(status_code=503,
                            detail="数据库未构建: 先运行 scripts/build_db.py")
    try:
        row = _db_info(config)
    except SqlRejected as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    db_name = (Path(config.sqlite_path).name if config.dialect == SQLITE
               else redact_url(config.url))
    return {"status": "ok", "db": db_name, "dialect": config.dialect, **row,
            "llm_enabled": llm_available(), "llm": llm_info()}


@app.get("/schema")
def schema():
    """返回白名单 schema (结构化 TABLES + 提示词文本)。"""
    return {"tables": TABLES, "text": schema_text()}


@app.get("/examples")
def examples():
    """返回前端可点的示例问题列表。"""
    return {"examples": EXAMPLES}


@app.post("/ask")
def ask(body: AskBody):
    """自然语言问数: nl2sql 生成 SQL 后过同一套校验只读执行,
    响应附图表规格与文字结论; 解析/校验失败统一 422。"""
    try:
        # 注入与 /rag/docs 同一知识库实例，用户新增口径对 /ask 立即生效
        return _run_heavy(
            lambda: InsightFlow(_db_config(), kb=_kb).ask(body.question,
                                                     body.session_id))
    except (NlParseError, SqlRejected) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/query")
def query(body: QueryBody, x_api_key: str | None = Header(default=None)):
    """直查 SQL: 与 /ask 共用 sql_guard, 不提供绕过校验的入口。"""
    _require_api_key(x_api_key)
    try:
        result = _run_heavy(lambda: run_query(_db_config(), body.sql))
    except SqlRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {**result, "chart": chart_spec(result["columns"], result["rows"]),
            "conclusion": conclude(result["columns"], result["rows"])}


@app.get("/dictionary")
def dictionary():
    return data_dictionary()


@app.get("/quality")
def quality():
    try:
        return quality_report(_db_config())
    except SqlRejected as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/rag/search")
def rag_search(body: RagBody):
    if _kb is None:
        raise HTTPException(status_code=503, detail="RAG 未就绪")
    hits = _kb.search(body.query, k=max(1, min(body.k, 10)))
    return {"query": body.query, "hits": hits,
            "refused": len(hits) == 0}


@app.get("/rag/stats")
def rag_stats():
    return _kb.stats() if _kb else {"documents": 0}


@app.post("/rag/docs")
def rag_add(body: DocBody, x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    if _kb is None:
        raise HTTPException(status_code=503, detail="RAG 未就绪")
    if body.id in _BUILTIN_IDS:
        raise HTTPException(status_code=403, detail="内置口径文档不可覆盖")
    if body.id not in _kb and len(_kb) >= 500:
        raise HTTPException(status_code=413, detail="知识库文档数已达上限 500")
    try:
        return {"chunks": _kb.add_document(body.id, body.title, body.text)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/rag/docs/{doc_id}")
def rag_delete(doc_id: str, x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    if doc_id in _BUILTIN_IDS:
        raise HTTPException(status_code=403, detail="内置口径文档不可删除")
    return {"deleted": _kb.delete_document(doc_id) if _kb else False}


@app.delete("/sessions/{session_id}")
def session_delete(session_id: str,
                   x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    return {"deleted": clear_session(session_id)}


# ---- CSV 数据集（内存存储，重启即失；上传/删除属写接口需 API Key）----
@app.post("/datasets")
def dataset_add(body: DatasetBody,
                x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    try:
        return app.state.dataset_store.add(body.name, body.csv_text)
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/datasets")
def dataset_list():
    return {"datasets": app.state.dataset_store.list()}


@app.get("/datasets/{dataset_id}")
def dataset_get(dataset_id: str):
    got = app.state.dataset_store.get(dataset_id)
    if got is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    return got


@app.delete("/datasets/{dataset_id}")
def dataset_delete(dataset_id: str,
                   x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    return {"deleted": app.state.dataset_store.delete(dataset_id)}


@app.post("/datasets/{dataset_id}/aggregate")
def dataset_aggregate(dataset_id: str, body: AggregateBody):
    try:
        return app.state.dataset_store.aggregate(
            dataset_id, body.group_by, body.metric, body.agg, body.limit)
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ---- 报告导出：服务端重跑问数后渲染，避免信任客户端伪造结果 ----
@app.post("/report/export")
def report_export(body: ReportBody):
    fmt = body.format.lower()
    if fmt not in ("md", "html", "csv"):
        raise HTTPException(status_code=422,
                            detail="format 只支持 md/html/csv")
    try:
        result = _run_heavy(
            lambda: InsightFlow(_db_config(), kb=_kb).ask(body.question,
                                                     body.session_id))
    except (NlParseError, SqlRejected) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if fmt == "csv":
        content, media, ext = (render_csv(result["columns"], result["rows"]),
                               "text/csv; charset=utf-8", "csv")
    elif fmt == "html":
        content, media, ext = (render_html(result, body.question),
                               "text/html; charset=utf-8", "html")
    else:
        content, media, ext = (render_markdown(result, body.question),
                               "text/markdown; charset=utf-8", "md")
    return Response(content=content, media_type=media, headers={
        "Content-Disposition":
            f'attachment; filename="insightflow-report.{ext}"'})
