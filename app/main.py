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

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .chart import chart_spec
from .conclusion import conclude
from .nl2sql import NlParseError, llm_available, nl2sql
from .schema import TABLES, schema_text
from .sql_guard import SqlRejected, run_query

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("DATA_AGENT_DB", ROOT / "data" / "retail.db"))

app = FastAPI(title="经营数据 Agent", version="1.0.0")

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
    question: str


class QueryBody(BaseModel):
    sql: str


@app.get("/")
def index():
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
    return {"tables": TABLES, "text": schema_text()}


@app.get("/examples")
def examples():
    return {"examples": EXAMPLES}


@app.post("/ask")
def ask(body: AskBody):
    try:
        sql, engine, intent = nl2sql(body.question)
        result = run_query(DB_PATH, sql)
    except (NlParseError, SqlRejected) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"question": body.question, "engine": engine, "intent": intent,
            **result, "chart": chart_spec(result["columns"], result["rows"]),
            "conclusion": conclude(result["columns"], result["rows"], intent)}


@app.post("/query")
def query(body: QueryBody):
    try:
        result = run_query(DB_PATH, body.sql)
    except SqlRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {**result, "chart": chart_spec(result["columns"], result["rows"]),
            "conclusion": conclude(result["columns"], result["rows"])}
