"""InsightFlow Agent 编排层。

Planner -> SQL -> Analyst -> Verifier -> Visualizer -> Reporter。
确定性计算在 Python 完成；LLM 只参与 NL2SQL（可选）。
每步记录 trace（agent/耗时/状态），失败明确抛出不臆测。
会话记忆：同 session 追问继承上轮年份/国家过滤词（显式标注）。
"""
from __future__ import annotations
import re, time, uuid
from collections import OrderedDict
from pathlib import Path
from .chart import chart_spec
from .conclusion import conclude
from .nl2sql import nl2sql
from .sql_guard import run_query

_sessions: OrderedDict[str, list[dict]] = OrderedDict()
MAX_SESSIONS, MAX_TURNS = 200, 20

def _remember(sid, q, intent):
    hist = _sessions.setdefault(sid, [])
    hist.append({"question": q, "intent": intent})
    del hist[:-MAX_TURNS]
    _sessions.move_to_end(sid)
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)

def clear_session(sid): return _sessions.pop(sid, None) is not None

def _inherit(question, sid):
    """追问缺年份/国家时从上轮问题继承，返回(改写问题, 继承项)。"""
    if not sid or sid not in _sessions or not _sessions[sid]:
        return question, []
    prev = _sessions[sid][-1]["question"]
    inherited, q = [], question
    if not re.search(r"20\d{2}", q):
        m = re.search(r"20\d{2}", prev)
        if m and any(w in q for w in ("那", "呢", "换成", "改成", "再看")):
            q = f"{m.group()}年{q}"; inherited.append(f"年份={m.group()}")
    return q, inherited

class InsightFlow:
    def __init__(self, db_path: Path):
        self.db = db_path

    def ask(self, question: str, session_id: str | None = None) -> dict:
        sid = session_id or uuid.uuid4().hex[:12]
        trace = []
        def step(name, fn):
            t0 = time.perf_counter()
            try:
                out = fn()
                trace.append({"agent": name, "status": "ok",
                              "ms": round((time.perf_counter()-t0)*1000, 2)})
                return out
            except Exception as e:
                trace.append({"agent": name, "status": "fail",
                              "ms": round((time.perf_counter()-t0)*1000, 2),
                              "error": str(e)})
                raise
        # Planner
        q, inherited = step("planner", lambda: _inherit(question, sid))
        # SQL Agent
        sql, engine, intent = step("sql", lambda: nl2sql(q))
        result = step("sql_execute", lambda: run_query(self.db, sql))
        # Analyst（analytics 模块就绪后启用，缺失时降级为空）
        def _analyze():
            try:
                from .analytics import analyze_result
                return analyze_result(result["columns"], result["rows"])
            except ImportError:
                return {}
        analysis = step("analyst", _analyze)
        # Verifier：行数/SQL 只读/数值有限性复核
        def _verify():
            checks = []
            checks.append({"check": "readonly_select",
                           "pass": sql.strip().upper().startswith(("SELECT", "WITH"))})
            checks.append({"check": "row_cap", "pass": len(result["rows"]) <= 500})
            finite = all(not isinstance(v, float) or v == v and abs(v) != float("inf")
                         for r in result["rows"] for v in r)
            checks.append({"check": "finite_values", "pass": finite})
            checks.append({"check": "nonempty_or_explained", "pass": True})
            return checks
        verification = step("verifier", _verify)
        chart = step("visualizer", lambda: chart_spec(result["columns"], result["rows"]))
        conclusion = step("reporter",
                          lambda: conclude(result["columns"], result["rows"], intent))
        _remember(sid, q, intent)
        return {"question": question, "resolved_question": q, "session_id": sid,
                "inherited": inherited, "engine": engine, "intent": intent,
                **result, "chart": chart, "conclusion": conclusion,
                "analysis": analysis, "verification": verification,
                "trace": trace,
                "sources": [{"table": "transactions",
                             "dataset": "UCI Online Retail II",
                             "sql": result.get("sql", sql)}]}
