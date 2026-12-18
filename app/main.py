"""FastAPI 入口。

接口:
  GET  /            前端页
  GET  /health      健康检查 + 数据概览
  GET  /schema      白名单 schema
  GET  /examples    示例问题
  POST /ask         {question} 自然语言问数
  POST /query       {sql}      直查 SQL (过同一套安全校验)
启动: .venv/bin/uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .chart import chart_spec
from .conclusion import conclude
from .nl2sql import NlParseError, llm_available, nl2sql
from .schema import TABLES, schema_text
from .sql_guard import SqlRejected, run_query
from .agents import InsightFlow, clear_session
from .quality import data_dictionary, quality_report
try:
    from .rag import BUILTIN_DOCUMENTS, KnowledgeBase
    _kb = KnowledgeBase()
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

app = FastAPI(title="InsightFlow 企业级智能数据分析平台", version="2.0.0")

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


@app.get("/")
def index():
    """托管单页前端 (原生 JS/canvas, 无构建步骤)。"""
    return FileResponse(ROOT / "static" / "index.html")


@lru_cache(maxsize=1)
def _db_info() -> dict:
    """行数/时间范围优先读建库时生成的 stats.json, 避免每次全表扫描。"""
    stats_path = DB_PATH.parent / "stats.json"
    if stats_path.exists():
        s = json.loads(stats_path.read_text(encoding="utf-8"))
        return {"rows": s["rows_total"], "date_min": s["date_min"],
                "date_max": s["date_max"]}
    info = run_query(DB_PATH,
                     "SELECT COUNT(*) AS rows, MIN(invoice_date) AS date_min, "
                     "MAX(invoice_date) AS date_max FROM transactions")
    return dict(zip(info["columns"], info["rows"][0]))


@app.get("/health")
def health():
    """健康检查: 库未构建返回 503 并提示先跑 build_db。"""
    if not DB_PATH.exists():
        raise HTTPException(status_code=503,
                            detail="数据库未构建: 先运行 scripts/build_db.py")
    try:
        row = _db_info()
    except SqlRejected as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "db": str(DB_PATH.name), **row,
            "llm_enabled": llm_available()}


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
        return InsightFlow(DB_PATH).ask(body.question, body.session_id)
    except (NlParseError, SqlRejected) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/query")
def query(body: QueryBody, x_api_key: str | None = Header(default=None)):
    """直查 SQL: 与 /ask 共用 sql_guard, 不提供绕过校验的入口。"""
    _require_api_key(x_api_key)
    try:
        result = run_query(DB_PATH, body.sql)
    except SqlRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {**result, "chart": chart_spec(result["columns"], result["rows"]),
            "conclusion": conclude(result["columns"], result["rows"])}


@app.get("/dictionary")
def dictionary():
    return data_dictionary()


@app.get("/quality")
def quality():
    return quality_report(DB_PATH)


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
