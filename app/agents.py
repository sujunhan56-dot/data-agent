"""InsightFlow Agent 编排层。

Planner -> SQL -> Analyst -> Verifier -> Visualizer -> Reporter。
确定性计算在 Python 完成；LLM 只参与 NL2SQL（可选）。
每步记录 trace（agent/耗时/状态），失败明确抛出不臆测。
会话记忆：同 session 追问继承上轮年份/年月/半年/国家过滤（显式标注）；
追问已明说国家、或改问国家维度/海外时不继承国家，避免口径被悄悄改掉。
"""
from __future__ import annotations
import re, threading, time, uuid
from collections import OrderedDict
from pathlib import Path
from .chart import chart_spec
from .conclusion import conclude
from .nl2sql import COUNTRIES, nl2sql
from .sql_guard import SqlRejected, run_query, validate_sql

_sessions: OrderedDict[str, list[dict]] = OrderedDict()
_lock = threading.Lock()  # FastAPI 同步端点跑在线程池，dict 需防并发改写
MAX_SESSIONS, MAX_TURNS = 200, 20
_FOLLOWUP = ("那", "呢", "换成", "改成", "再看", "只看")

def _remember(sid, q, intent):
    with _lock:
        hist = _sessions.setdefault(sid, [])
        hist.append({"question": q, "intent": intent})
        del hist[:-MAX_TURNS]
        _sessions.move_to_end(sid)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)

def clear_session(sid):
    with _lock:
        return _sessions.pop(sid, None) is not None

def _countries_in(q):
    """问题里提到的国家中文名（按英文名去重，保留首次出现的中文名）。"""
    seen, out = set(), []
    for cn, en in COUNTRIES.items():
        if cn in q and en not in seen:
            seen.add(en); out.append(cn)
    return out

def _inherit(question, sid):
    """追问缺时间/国家过滤时从上轮问题继承，返回(改写问题, 继承项)。

    只在带追问词（那/呢/换成…）时继承；新问题已明说的过滤不覆盖。
    """
    with _lock:
        hist = _sessions.get(sid) if sid else None
        prev = hist[-1]["question"] if hist else None
    if not prev or not any(w in question for w in _FOLLOWUP):
        return question, []
    inherited, prefix = [], ""
    # 国家：新问题没提国家、没问国家维度、没问海外时才继承上轮的
    if (not _countries_in(question)
            and not any(w in question for w in ("国家", "地区", "海外", "国外"))):
        for cn in _countries_in(prev):
            # 「英国以外/非英国」是海外口径，不是英国过滤，不继承
            if any(k in prev for k in ("海外", "非英国", "除英国", "英国以外", "国外")):
                break
            prefix += cn; inherited.append(f"国家={cn}")
    # 时间：年月 > 半年 > 年份，新问题已带年份则不继承
    if not re.search(r"20\d{2}", question):
        m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月", prev)
        half = next((h for h in ("上半年", "下半年") if h in prev), None)
        y = re.search(r"20\d{2}", prev)
        if m and not re.search(r"\d{1,2}\s*月", question):
            prefix += f"{m.group(1)}年{int(m.group(2))}月"
            inherited.append(f"年月={m.group(1)}-{int(m.group(2)):02d}")
        elif y:
            prefix += f"{y.group()}年{half or ''}"
            inherited.append(f"年份={y.group()}" + (f"（{half}）" if half else ""))
    return prefix + question, inherited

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
        # Verifier：四项全部真实判定（不设恒真项），空结果如实报告
        def _verify():
            try:
                validate_sql(sql); guard_ok, guard_detail = True, "sql_guard 复检通过"
            except SqlRejected as e:
                guard_ok, guard_detail = False, str(e)
            finite = all(not isinstance(v, float) or v == v and abs(v) != float("inf")
                         for r in result["rows"] for v in r)
            n = len(result["rows"])
            # SUM 等聚合在无数据时返回一行 NULL，行数非空不等于有结果
            has_value = any(v is not None for r in result["rows"] for v in r)
            return [
                {"check": "readonly_select", "pass": guard_ok, "detail": guard_detail},
                {"check": "row_cap", "pass": n <= 500, "detail": f"{n} 行（上限 500）"},
                {"check": "finite_values", "pass": finite,
                 "detail": "无 NaN/Inf" if finite else "存在 NaN/Inf"},
                {"check": "result_nonempty", "pass": has_value,
                 "detail": f"{n} 行" if has_value
                 else "结果为空：当前过滤条件下无数据（聚合为 NULL 或 0 行）"},
            ]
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
