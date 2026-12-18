"""报告导出: 把 /ask 响应渲染为 Markdown / 自包含 HTML / CSV。

接口:
  render_markdown(result, question=None) -> str
  render_html(result, question=None) -> str   (内联 CSS, 用户内容全转义)
  render_csv(columns, rows) -> str            (csv 模块, 公式注入防护)

result 为 /ask 响应 dict, 字段均可缺失 (容错不崩):
  question / resolved_question / conclusion / sql / columns / rows /
  citations[{citation, chunk}] / verification[{check, pass, detail}] /
  analysis(dict) / trace[{agent, status, ms}] / engine

报告表格最多展示 MAX_ROWS 行 (超出时注明总行数); CSV 为数据导出,
不截断。None 单元格显示为空。
"""
from __future__ import annotations

import csv
import html
import io
import json
from datetime import datetime

MAX_ROWS = 500
TITLE = "数据分析报告"
DATA_SOURCE = "UCI Online Retail II"
# 口径说明与 app/rag.py 内置 data-scope 文档一致, 报告自带以便离线阅读。
CALIBER_NOTES = (
    "数据来自 UCI Online Retail II 在线零售交易数据, 时间范围为 "
    "2009 年 12 月 1 日至 2011 年 12 月 9 日, 金额单位为英镑 (GBP), "
    "不默认换算人民币; 2011 年 12 月只有上旬数据, 为不完整月份, "
    "与完整月份直接比较会低估。customer_id 有相当比例缺失, "
    "客户类指标只能基于可识别客户; 按国家分析时包含 customer_id "
    "缺失的行。具体指标口径以报告中的 SQL 与口径引用为准。"
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


# ---------- 通用容错 / 格式化 ----------

def _as_dict(result) -> dict:
    return result if isinstance(result, dict) else {}


def _text(value) -> str:
    """任意值转文本; None 为空串。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _now_str() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _question_of(result: dict, question) -> str:
    if question is not None:
        return _text(question)
    return _text(result.get("question"))


def _columns_rows(result: dict) -> tuple[list[str], list[list]]:
    """规范化 columns/rows: 容忍 None、标量行、dict 行、参差不齐的行。"""
    raw_cols = result.get("columns")
    if isinstance(raw_cols, (list, tuple)):
        columns = [_text(c) for c in raw_cols]
    elif raw_cols is None:
        columns = []
    else:
        columns = [_text(raw_cols)]

    raw_rows = result.get("rows")
    rows: list[list] = []
    if isinstance(raw_rows, (list, tuple)):
        for row in raw_rows:
            if isinstance(row, dict):
                rows.append([row.get(c) for c in columns]
                            if columns else list(row.values()))
            elif isinstance(row, (list, tuple)):
                rows.append(list(row))
            else:
                rows.append([row])

    width = len(columns) or max((len(r) for r in rows), default=0)
    if not columns and width:
        columns = [f"col{i + 1}" for i in range(width)]
    rows = [(r + [None] * width)[:width] for r in rows]
    return columns, rows


def _items(result: dict, key: str) -> list:
    value = result.get(key)
    return list(value) if isinstance(value, (list, tuple)) else []


def _fmt_num(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _text(value)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def _short(value, limit: int = 500) -> str:
    """嵌套值压成一行 JSON 文本并截断, 供分析摘要展示。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _fmt_num(value)
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = _text(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _analysis_lines(analysis) -> list[tuple[str, str]]:
    """analysis dict -> (标签, 值) 列表; 已知结构展开, 其余原样摘要。"""
    if not isinstance(analysis, dict) or not analysis:
        return []
    lines: list[tuple[str, str]] = []
    handled = set()

    if analysis.get("row_count") is not None:
        lines.append(("行数", _fmt_num(analysis["row_count"])))
        handled.add("row_count")

    numeric = analysis.get("numeric")
    if isinstance(numeric, dict):
        for col, stats in numeric.items():
            if isinstance(stats, dict):
                parts = [f"{k}={_fmt_num(stats[k])}"
                         for k in ("count", "mean", "median", "min", "max")
                         if stats.get(k) is not None]
                if parts:
                    lines.append((f"数值列 {_text(col)}", ", ".join(parts)))
            elif stats is not None:
                lines.append((f"数值列 {_text(col)}", _short(stats)))
        handled.add("numeric")

    trend = analysis.get("trend")
    if trend:
        lines.append(("趋势", _short(trend)))
        handled.add("trend")

    ranking = analysis.get("ranking")
    if isinstance(ranking, (list, tuple)) and ranking:
        lines.append(("排名(前 5)", _short(list(ranking)[:5])))
        handled.add("ranking")

    anomalies = analysis.get("anomalies")
    if isinstance(anomalies, (list, tuple)) and anomalies:
        lines.append(("异常点", _short(list(anomalies)[:10])))
        handled.add("anomalies")

    correlations = analysis.get("correlations")
    if isinstance(correlations, dict) and correlations:
        lines.append(("相关性", _short(correlations)))
        handled.add("correlations")

    # 其余顶层字段: 标量直接展示, 大型嵌套结构 (time_series/growth/yoy
    # 等逐期序列) 只报规模, 避免报告被逐期数据刷屏。
    for key, value in analysis.items():
        if key in handled or value is None or value == [] or value == {}:
            continue
        if isinstance(value, (list, tuple)):
            lines.append((_text(key), f"共 {len(value)} 项"))
        elif isinstance(value, dict):
            lines.append((_text(key), _short(value, 300)))
        else:
            lines.append((_text(key), _short(value)))
    return lines


def _citation_parts(item) -> tuple[str, str]:
    if isinstance(item, dict):
        label = _text(item.get("citation")) or _text(item.get("title")) \
            or _text(item.get("doc_id"))
        return label, _text(item.get("chunk"))
    return _text(item), ""


def _verification_parts(item) -> tuple[str, bool, str]:
    if isinstance(item, dict):
        return (_text(item.get("check")) or "校验",
                bool(item.get("pass")),
                _text(item.get("detail")))
    return _text(item), False, ""


def _trace_parts(item) -> tuple[str, str, str]:
    if isinstance(item, dict):
        ms = item.get("ms")
        return (_text(item.get("agent")), _text(item.get("status")),
                "" if ms is None else f"{_fmt_num(ms)} ms")
    return _text(item), "", ""


# ---------- Markdown ----------

def _md_cell(value) -> str:
    """表格单元格: None 为空, 管道转义, 换行压成 <br>。"""
    text = _text(value)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("\r\n", "<br>").replace("\n", "<br>") \
               .replace("\r", "<br>")


def _md_table(columns: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(_md_cell(c) for c in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows[:MAX_ROWS]:
        lines.append("| " + " | ".join(_md_cell(v) for v in row) + " |")
    return lines


def render_markdown(result: dict, question: str | None = None) -> str:
    """把 /ask 响应渲染为 Markdown 报告; 缺字段容错, 不抛错。"""
    result = _as_dict(result)
    columns, rows = _columns_rows(result)
    generated = _now_str()
    q = _question_of(result, question)
    resolved = _text(result.get("resolved_question"))
    engine = _text(result.get("engine"))
    sql = _text(result.get("sql")).strip()

    out: list[str] = [f"# {TITLE}", ""]
    meta = f"生成时间: {generated} | 数据来源: {DATA_SOURCE}"
    if engine:
        meta += f" | 引擎: {engine}"
    out += [f"> {meta}", "", "## 问题", "", q or "(未提供问题)", ""]
    if resolved and resolved != q:
        out += [f"解析后问题: {resolved}", ""]

    out += ["## 结论", "", _text(result.get("conclusion")) or "(无结论)", ""]

    out += ["## 结果", ""]
    if columns:
        if len(rows) > MAX_ROWS:
            out.append(f"共 {len(rows)} 行, 仅显示前 {MAX_ROWS} 行。")
            out.append("")
        out += _md_table(columns, rows)
        out.append("")
        if not rows:
            out += ["(无结果数据)", ""]
    else:
        out += ["(无结果数据)", ""]

    analysis = _analysis_lines(result.get("analysis"))
    if analysis:
        out += ["## 分析摘要", ""]
        out += [f"- {label}: {value}" for label, value in analysis]
        out.append("")

    out += ["## SQL", ""]
    if sql:
        # 围栏长度超过 SQL 内最长反引号串, 防止代码块被提前闭合
        longest = run = 0
        for ch in sql:
            run = run + 1 if ch == "`" else 0
            longest = max(longest, run)
        fence = "`" * max(3, longest + 1)
        out += [f"{fence}sql", sql, fence, ""]
    else:
        out += ["(无 SQL)", ""]

    out += ["## 口径引用", ""]
    citations = _items(result, "citations")
    if citations:
        for item in citations:
            label, chunk = _citation_parts(item)
            line = f"- {label}" if label else "- (未命名引用)"
            if chunk:
                line += f": {chunk}"
            out.append(line)
    else:
        out.append("(无口径引用)")
    out.append("")

    out += ["## 校验", ""]
    verification = _items(result, "verification")
    if verification:
        for item in verification:
            check, passed, detail = _verification_parts(item)
            line = f"- [{'通过' if passed else '未通过'}] {check}"
            if detail:
                line += f": {detail}"
            out.append(line)
    else:
        out.append("(无校验结果)")
    out.append("")

    trace = _items(result, "trace")
    if trace:
        out += ["## 执行轨迹", ""]
        out += _md_table(["agent", "status", "耗时"],
                         [list(_trace_parts(t)) for t in trace])
        out.append("")

    out += ["## 数据来源与口径说明", "",
            f"- 数据来源: {DATA_SOURCE}",
            f"- 口径说明: {CALIBER_NOTES}",
            f"- 生成时间: {generated}",
            f"- 结果表格最多显示 {MAX_ROWS} 行, 空值显示为空。", ""]
    return "\n".join(out)


# ---------- HTML ----------

_CSS = """
body{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",
sans-serif;margin:0;background:#f6f7f9;color:#1f2328;line-height:1.6}
main{max-width:960px;margin:0 auto;padding:32px 20px 48px;background:#fff}
h1{font-size:26px;margin:0 0 8px}h2{font-size:19px;margin:28px 0 10px;
border-bottom:1px solid #e3e6ea;padding-bottom:6px}
.meta{color:#57606a;font-size:14px;margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid #d8dde3;padding:6px 10px;text-align:left;
vertical-align:top;word-break:break-word}
th{background:#eef1f4}
pre{background:#0d1117;color:#e6edf3;padding:14px 16px;border-radius:8px;
overflow-x:auto}pre code{font-family:ui-monospace,Consolas,monospace;
font-size:13px;white-space:pre}
ul{padding-left:20px}.empty{color:#57606a}
.pass{color:#137333}.fail{color:#b3261e}
footer{margin-top:36px;color:#57606a;font-size:14px}
""".strip()


def _esc(value) -> str:
    return html.escape(_text(value), quote=True)


def render_html(result: dict, question: str | None = None) -> str:
    """把 /ask 响应渲染为自包含 HTML (内联 CSS, 无外部资源)。

    全部用户内容 (问题/结论/表头/单元格/SQL/引用/校验/分析/轨迹/引擎)
    经 html.escape 转义, 防 XSS。
    """
    result = _as_dict(result)
    columns, rows = _columns_rows(result)
    generated = _now_str()
    q = _question_of(result, question)
    resolved = _text(result.get("resolved_question"))
    engine = _text(result.get("engine"))
    sql = _text(result.get("sql")).strip()

    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_esc(TITLE)}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        "<main>",
        f"<h1>{_esc(TITLE)}</h1>",
    ]
    meta = f"生成时间: {generated} | 数据来源: {DATA_SOURCE}"
    if engine:
        meta += f" | 引擎: {engine}"
    parts.append(f'<p class="meta">{_esc(meta)}</p>')

    parts += ["<h2>问题</h2>", f"<p>{_esc(q) or '(未提供问题)'}</p>"]
    if resolved and resolved != q:
        parts.append(f"<p>解析后问题: {_esc(resolved)}</p>")

    parts += ["<h2>结论</h2>",
              f"<p>{_esc(result.get('conclusion')) or '(无结论)'}</p>"]

    parts.append("<h2>结果</h2>")
    if columns:
        if len(rows) > MAX_ROWS:
            parts.append(f"<p>共 {len(rows)} 行, 仅显示前 {MAX_ROWS} 行。</p>")
        parts.append("<table><thead><tr>"
                     + "".join(f"<th>{_esc(c)}</th>" for c in columns)
                     + "</tr></thead><tbody>")
        for row in rows[:MAX_ROWS]:
            parts.append("<tr>"
                         + "".join(f"<td>{_esc(v)}</td>" for v in row)
                         + "</tr>")
        parts.append("</tbody></table>")
        if not rows:
            parts.append('<p class="empty">(无结果数据)</p>')
    else:
        parts.append('<p class="empty">(无结果数据)</p>')

    analysis = _analysis_lines(result.get("analysis"))
    if analysis:
        parts.append("<h2>分析摘要</h2><ul>")
        parts += [f"<li>{_esc(label)}: {_esc(value)}</li>"
                  for label, value in analysis]
        parts.append("</ul>")

    parts.append("<h2>SQL</h2>")
    if sql:
        parts.append(f"<pre><code>{_esc(sql)}</code></pre>")
    else:
        parts.append('<p class="empty">(无 SQL)</p>')

    parts.append("<h2>口径引用</h2>")
    citations = _items(result, "citations")
    if citations:
        parts.append("<ul>")
        for item in citations:
            label, chunk = _citation_parts(item)
            line = _esc(label) or "(未命名引用)"
            if chunk:
                line += f": {_esc(chunk)}"
            parts.append(f"<li>{line}</li>")
        parts.append("</ul>")
    else:
        parts.append('<p class="empty">(无口径引用)</p>')

    parts.append("<h2>校验</h2>")
    verification = _items(result, "verification")
    if verification:
        parts.append("<ul>")
        for item in verification:
            check, passed, detail = _verification_parts(item)
            cls = "pass" if passed else "fail"
            mark = "通过" if passed else "未通过"
            line = f'<span class="{cls}">[{mark}]</span> {_esc(check)}'
            if detail:
                line += f": {_esc(detail)}"
            parts.append(f"<li>{line}</li>")
        parts.append("</ul>")
    else:
        parts.append('<p class="empty">(无校验结果)</p>')

    trace = _items(result, "trace")
    if trace:
        parts.append("<h2>执行轨迹</h2>")
        parts.append("<table><thead><tr><th>agent</th><th>status</th>"
                     "<th>耗时</th></tr></thead><tbody>")
        for item in trace:
            agent, status, ms = _trace_parts(item)
            parts.append(f"<tr><td>{_esc(agent)}</td><td>{_esc(status)}</td>"
                         f"<td>{_esc(ms)}</td></tr>")
        parts.append("</tbody></table>")

    parts += [
        "<footer>",
        "<h2>数据来源与口径说明</h2>",
        "<ul>",
        f"<li>数据来源: {_esc(DATA_SOURCE)}</li>",
        f"<li>口径说明: {_esc(CALIBER_NOTES)}</li>",
        f"<li>生成时间: {_esc(generated)}</li>",
        f"<li>结果表格最多显示 {MAX_ROWS} 行, 空值显示为空。</li>",
        "</ul>",
        "</footer>",
        "</main>",
        "</body>",
        "</html>",
        "",
    ]
    return "\n".join(parts)


# ---------- CSV ----------

def _csv_cell(value):
    """公式注入防护: 字符串以 = + - @ 或 tab/CR 开头时加单引号前缀,
    避免被 Excel/Sheets 当作公式执行。数值 (含负数) 原样保留。"""
    if value is None:
        return ""
    if isinstance(value, str) and value[:1] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def render_csv(columns, rows) -> str:
    """columns + rows 渲染为 CSV 文本 (表头同样做公式注入防护)。"""
    cols = list(columns) if isinstance(columns, (list, tuple)) else \
        ([] if columns is None else [columns])
    buf = io.StringIO()
    writer = csv.writer(buf)
    if cols:
        writer.writerow([_csv_cell(c) for c in cols])
    if isinstance(rows, (list, tuple)):
        for row in rows:
            if isinstance(row, dict):
                values = [row.get(c) for c in cols] if cols \
                    else list(row.values())
            elif isinstance(row, (list, tuple)):
                values = list(row)
            else:
                values = [row]
            writer.writerow([_csv_cell(v) for v in values])
    return buf.getvalue()
