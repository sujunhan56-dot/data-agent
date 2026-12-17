"""SQL 安全校验与只读执行。

防线分层 (任一层拒绝即不执行):
1. 词法层: 只允许单条 SELECT / WITH...SELECT, 禁多语句、注释、写关键字。
2. 白名单层: 表名只能是 schema.TABLES 或本查询定义的 CTE; 函数只能在
   ALLOWED_FUNCTIONS 内; 列引用 (table.column) 的表前缀必须在白名单内。
3. 执行层: SQLite 以 mode=ro 打开 + authorizer 只放行 SELECT/READ/FUNCTION,
   progress handler 做超时熔断, 结果行数封顶 MAX_ROWS。
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

from .schema import ALLOWED_FUNCTIONS, MAX_ROWS, QUERY_TIMEOUT_MS, TABLES

FORBIDDEN = {
    "insert", "update", "delete", "drop", "alter", "create", "replace",
    "truncate", "attach", "detach", "pragma", "vacuum", "reindex",
    "analyze", "grant", "revoke", "trigger", "index", "view", "table",
    "into", "load_extension", "readfile", "writefile",
    "union", "intersect", "except",
}
KEYWORDS = {
    "select", "from", "where", "group", "by", "order", "limit", "offset",
    "having", "join", "left", "right", "inner", "outer", "cross", "on",
    "as", "and", "or", "not", "in", "is", "null", "like", "glob",
    "between", "case", "when", "then", "else", "end", "distinct", "all",
    "with", "recursive", "asc", "desc", "exists", "cast", "collate",
    "nocase", "escape", "over", "partition", "rows", "range",
    "preceding", "following", "unbounded", "current", "integer", "real",
    "text", "numeric",
}
_TOKEN = re.compile(
    r"'(?:[^']|'')*'"          # 字符串字面量
    r'|"(?:[^"]|"")*"'         # 双引号标识符
    r"|`[^`]*`|\[[^\]]*\]"     # 反引号/方括号标识符
    r"|\d+(?:\.\d+)?"          # 数字
    r"|[A-Za-z_][A-Za-z0-9_]*"  # 标识符/关键字
    r"|\S"                     # 符号
)


class SqlRejected(ValueError):
    pass


def _tokens(sql: str) -> list[str]:
    """粗分词: 字符串/引用标识符整体成 token, 禁止词只按标识符判定,
    因此字面量里的 'Delete' 之类过滤值不会误伤。"""
    return _TOKEN.findall(sql)


def _strip_literal(tok: str) -> str:
    """去掉双引号/反引号/方括号标识符的外壳, 便于与白名单比对。"""
    if tok[:1] in "\"`[":
        return tok[1:-1].replace('""', '"')
    return tok


def validate_sql(sql: str) -> str:
    """校验并返回可执行 SQL (自动补/封顶 LIMIT)。不通过抛 SqlRejected。"""
    if not sql or not sql.strip():
        raise SqlRejected("SQL 为空")
    sql = sql.strip()
    if "--" in sql or "/*" in sql:
        raise SqlRejected("不允许 SQL 注释")
    toks = _tokens(sql)
    # 多语句: 分号只能出现在末尾
    semis = [i for i, t in enumerate(toks) if t == ";"]
    if semis and semis != [len(toks) - 1]:
        raise SqlRejected("只允许单条语句")
    if semis:
        toks = toks[:-1]
        sql = sql.rstrip().rstrip(";").rstrip()
    words = [t.lower() for t in toks if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t)]
    if not words or words[0] not in ("select", "with"):
        raise SqlRejected("只允许 SELECT 查询")
    if words[0] == "with" and "select" not in words:
        raise SqlRejected("WITH 必须以 SELECT 结尾")
    bad = FORBIDDEN.intersection(words)
    if bad:
        raise SqlRejected(f"禁止关键字: {', '.join(sorted(bad))}")

    # CTE 名收集: WITH name AS (...), name2 AS (...)
    cte_names: set[str] = set()
    if words[0] == "with":
        for i, t in enumerate(toks[:-2]):
            if toks[i + 1].lower() == "as" and toks[i + 2] == "(":
                cte_names.add(_strip_literal(t).lower())

    allowed_tables = set(TABLES) | cte_names
    # 表名校验: FROM/JOIN 后第一个标识符
    for i, t in enumerate(toks):
        if t.lower() in ("from", "join") and i + 1 < len(toks):
            nxt = toks[i + 1]
            if nxt == "(":
                continue  # 子查询, 内部 FROM 会被同样检查
            name = _strip_literal(nxt).lower()
            if name not in allowed_tables:
                raise SqlRejected(f"表不在白名单: {name}")
    # 函数校验: 标识符紧跟 (
    for i, t in enumerate(toks[:-1]):
        if toks[i + 1] == "(" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            fn = t.lower()
            if fn in KEYWORDS or fn in cte_names:
                continue
            if fn not in ALLOWED_FUNCTIONS:
                raise SqlRejected(f"函数不在白名单: {fn}")
    # 列前缀校验: ident.ident 中前者须为白名单表或其别名位置的表名
    aliases = _aliases(toks)
    for i, t in enumerate(toks[:-2]):
        if toks[i + 1] == "." and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            prefix = t.lower()
            if prefix not in allowed_tables and prefix not in aliases:
                raise SqlRejected(f"未知表前缀: {prefix}")

    # 字段白名单: 每个标识符必须是白名单列、表/CTE 名、AS 别名、
    # 关键字或白名单函数, 否则拒绝 (如 SELECT password FROM ...)。
    columns = {c for cols in TABLES.values() for c in cols}
    allowed_idents = (columns | allowed_tables | aliases | KEYWORDS
                      | ALLOWED_FUNCTIONS | _cte_columns(toks, cte_names))
    for t in toks:
        if t.startswith("'") or re.fullmatch(r"\d+(?:\.\d+)?", t):
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            if t.lower() not in allowed_idents:
                raise SqlRejected(f"字段不在白名单: {t}")
        elif t[:1] in "\"`[":
            if _strip_literal(t).lower() not in allowed_idents:
                raise SqlRejected(f"字段不在白名单: {_strip_literal(t)}")

    # LIMIT 封顶
    m = re.search(r"\blimit\s+(\d+)", sql, re.IGNORECASE)
    if m:
        if int(m.group(1)) > MAX_ROWS:
            sql = sql[: m.start(1)] + str(MAX_ROWS) + sql[m.end(1):]
    else:
        sql = f"{sql} LIMIT {MAX_ROWS}"
    return sql


def _aliases(toks: list[str]) -> set[str]:
    """AS 别名 + 表别名 (FROM/JOIN transactions t)。"""
    out = set()
    ident = r"[A-Za-z_][A-Za-z0-9_]*"
    for i, t in enumerate(toks[:-1]):
        if t.lower() == "as" and re.fullmatch(ident, toks[i + 1]):
            out.add(toks[i + 1].lower())
        if t.lower() in ("from", "join") and i + 2 < len(toks) \
                and re.fullmatch(ident, toks[i + 1]) \
                and re.fullmatch(ident, toks[i + 2]) \
                and toks[i + 2].lower() not in KEYWORDS:
            out.add(toks[i + 2].lower())
    return out


def _cte_columns(toks: list[str], cte_names: set[str]) -> set[str]:
    """CTE 列名清单 WITH m(month, val) AS (...) 中的 month/val。"""
    out = set()
    for i, t in enumerate(toks[:-1]):
        if t.lower() in cte_names and toks[i + 1] == "(":
            for u in toks[i + 2:]:
                if u == ")":
                    break
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", u):
                    out.add(u.lower())
    return out


def run_query(db_path: str | Path, sql: str) -> dict:
    """校验后只读执行, 返回 {sql, columns, rows, row_count, elapsed_ms}。"""
    safe_sql = validate_sql(sql)
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        def authorizer(action, p1, p2, db, trigger):
            allowed = {
                sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
            }
            return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
        con.set_authorizer(authorizer)
        deadline = time.monotonic() + QUERY_TIMEOUT_MS / 1000
        con.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, 10000)
        start = time.monotonic()
        cur = con.execute(safe_sql)
        columns = [d[0] for d in cur.description or []]
        rows = [list(r) for r in cur.fetchmany(MAX_ROWS)]
        elapsed = round((time.monotonic() - start) * 1000, 1)
    except sqlite3.Error as exc:
        raise SqlRejected(f"执行被拒/失败: {exc}") from exc
    finally:
        con.close()
    return {
        "sql": safe_sql, "columns": columns, "rows": rows,
        "row_count": len(rows), "elapsed_ms": elapsed,
    }
