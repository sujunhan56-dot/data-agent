"""SQL 安全校验与只读执行。

防线分层 (任一层拒绝即不执行):
1. 词法层: 只允许单条 SELECT / WITH...SELECT, 禁多语句、注释、写关键字。
2. 白名单层: 表名只能是 schema.TABLES 或本查询定义的 CTE; 函数只能在
   ALLOWED_FUNCTIONS 内; 列引用 (table.column) 的表前缀必须在白名单内。
3. 执行层: SQLite 以 mode=ro 打开 + authorizer 只放行 SELECT/READ/FUNCTION,
   progress handler 做超时熔断, 结果行数封顶 MAX_ROWS。
"""
from __future__ import annotations

import datetime
import decimal
import re
import sqlite3
import time
from pathlib import Path

from .dialect import POSTGRESQL, SQLITE, DatabaseConfig, translate_sql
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
    "preceding", "following", "unbounded", "current", "row", "integer", "real",
    "text", "numeric",
}
# PostgreSQL 额外禁词: 守卫换方言只收紧不放宽。函数白名单同样按
# 方言切换 (PG 侧去掉 strftime/julianday/total/typeof 等 SQLite 函数,
# 只加翻译层生成的 to_char/extract/date_trunc/lpad)。
PG_FORBIDDEN = {
    "copy", "call", "do", "set", "show", "lock", "listen", "notify",
    "unlisten", "checkpoint", "discard", "prepare", "execute",
    "deallocate", "savepoint", "rollback", "commit", "begin",
    "cluster", "comment", "security", "refresh", "import", "foreign",
    "server", "mapping", "publication", "subscription", "policy",
    "rule", "extension", "domain", "type", "sequence", "schema",
    "database", "role", "user", "password", "connection",
}
PG_ALLOWED_FUNCTIONS = (ALLOWED_FUNCTIONS
                        - {"strftime", "julianday", "total", "typeof"})
PG_ALLOWED_FUNCTIONS |= {"to_char", "extract", "date_trunc", "lpad"}
PG_KEYWORDS = {
    "ilike", "interval", "timestamp", "double", "precision",
    "epoch", "dow", "isodow", "doy", "nulls", "first", "last",
    "true", "false",
}
_PG_CAST_TYPES = {"timestamp", "date", "numeric", "integer",
                  "text", "double precision", "real"}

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


# 资源上限 (2026-12-18 安全审计新增): 行数封顶之外再封 SQL 长度、
# 单单元格与结果总体积, 防巨型字符串拼接/批量导出绕过 MAX_ROWS。
MAX_SQL_CHARS = 10_000
MAX_CELL_CHARS = 10_000
MAX_RESULT_BYTES = 2_000_000


def _tokens(sql: str) -> list[str]:
    """粗分词: 字符串/引用标识符整体成 token, 禁止词只按标识符判定,
    因此字面量里的 'Delete' 之类过滤值不会误伤。"""
    return _TOKEN.findall(sql)


def _strip_literal(tok: str) -> str:
    """去掉双引号/反引号/方括号标识符的外壳, 便于与白名单比对。"""
    if tok[:1] in "\"`[":
        return tok[1:-1].replace('""', '"')
    return tok


def _spans(sql: str) -> list[tuple[str, int, int]]:
    """带起止位置的分词, 供按位置改写 LIMIT 而不碰字符串字面量。"""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(sql)]


def _cap_limits(sql: str) -> str:
    """把每个 LIMIT 的行数封顶到 MAX_ROWS, 无顶层 LIMIT 时补一个。

    按 token 位置改写, 因此字符串字面量里的 'limit 99999' 不会被
    误改。SQLite 的等价写法都处理: LIMIT -1 (无上限)、LIMIT +n、
    LIMIT (n)、LIMIT offset, count (封顶的是 count 不是 offset);
    表达式/小数/占位符等非整数字面量直接拒绝, 不猜测其值。
    子查询/CTE 内的 LIMIT 同样封顶, 且不代替顶层 LIMIT。
    """
    toks = _spans(sql)
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement)
    has_top_level = False
    depth = 0
    i = 0
    while i < len(toks):
        tok = toks[i][0]
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        elif tok.lower() == "limit" and (
                i == 0 or toks[i - 1][0].lower() != "as"):
            if depth == 0:
                has_top_level = True
            j = i + 1
            # 可选括号与符号: LIMIT ( -1 ) / LIMIT +n
            paren = j < len(toks) and toks[j][0] == "("
            if paren:
                j += 1
            sign = 1
            if j < len(toks) and toks[j][0] in ("+", "-"):
                sign = -1 if toks[j][0] == "-" else 1
                j += 1
            if j >= len(toks) or not re.fullmatch(r"\d+", toks[j][0]):
                raise SqlRejected("LIMIT 只允许整数字面量")
            first = sign * int(toks[j][0])
            j += 1
            if paren:
                if j >= len(toks) or toks[j][0] != ")":
                    raise SqlRejected("LIMIT 只允许整数字面量")
                j += 1
            # LIMIT offset, count: 封顶 count, offset 原样保留
            if j < len(toks) and toks[j][0] == ",":
                k = j + 1
                sign = 1
                count_start = toks[k][1] if k < len(toks) else 0
                if k < len(toks) and toks[k][0] in ("+", "-"):
                    sign = -1 if toks[k][0] == "-" else 1
                    k += 1
                if k >= len(toks) or not re.fullmatch(r"\d+", toks[k][0]):
                    raise SqlRejected("LIMIT 只允许整数字面量")
                count = sign * int(toks[k][0])
                if count < 0 or count > MAX_ROWS:
                    # 连符号一起替换, 否则 LIMIT 5, -1 会变成 -500 仍无上限
                    edits.append((count_start, toks[k][2], str(MAX_ROWS)))
                j = k + 1
            elif first < 0 or first > MAX_ROWS:
                # 整段替换为规范写法, 避免 LIMIT -1 LIMIT 500 之类拼接
                edits.append((toks[i][1], toks[j - 1][2],
                              f"LIMIT {MAX_ROWS}"))
            # 整数后只能跟 OFFSET / 右括号 / 结尾, 否则是 LIMIT 1+99999
            # 之类表达式, 其真实行数无法静态封顶, 直接拒绝
            if j < len(toks) and toks[j][0] != ")" \
                    and toks[j][0].lower() != "offset":
                raise SqlRejected("LIMIT 只允许整数字面量")
            i = j
            continue
        i += 1
    for start, end, repl in reversed(edits):
        sql = sql[:start] + repl + sql[end:]
    if not has_top_level:
        sql = f"{sql} LIMIT {MAX_ROWS}"
    return sql


def validate_sql(sql: str, dialect: str = SQLITE) -> str:
    """校验并返回可执行 SQL (自动补/封顶 LIMIT)。不通过抛 SqlRejected。

    dialect='postgresql' 时按 PG 词法/函数白名单复检翻译后 SQL:
    额外禁词、禁 dollar-quoting 与 E''/B''/X'' 前缀字符串、:: 只
    允许白名单类型。默认 SQLite 行为与历史一致。"""
    if dialect not in (SQLITE, POSTGRESQL):
        raise SqlRejected(f"未知方言: {dialect}")
    if not sql or not sql.strip():
        raise SqlRejected("SQL 为空")
    if len(sql) > MAX_SQL_CHARS:
        raise SqlRejected(f"SQL 过长 (上限 {MAX_SQL_CHARS} 字符)")
    sql = sql.strip()
    # 注释只在字面量外判定: 过滤值 'a--b' 不是注释, 不误伤
    masked = list(sql)
    for tok, start, end in _spans(sql):
        if tok.startswith(("'", '"', "`", "[")):
            masked[start:end] = " " * (end - start)
    if "--" in "".join(masked) or "/*" in "".join(masked):
        raise SqlRejected("不允许 SQL 注释")
    if dialect == POSTGRESQL:
        masked_sql = "".join(masked)
        if "$$" in masked_sql:
            raise SqlRejected("不允许 dollar-quoting")
        if re.search(r"(?i)\b[ebx]'", masked_sql):
            raise SqlRejected("不允许 E''/B''/X'' 前缀字符串")
        for m in re.finditer(r"::\s*([A-Za-z]+(?:\s+precision)?)",
                             masked_sql):
            if m.group(1).lower() not in _PG_CAST_TYPES:
                raise SqlRejected(f"CAST 类型不在白名单: {m.group(1)}")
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
    forbidden = FORBIDDEN | PG_FORBIDDEN if dialect == POSTGRESQL else FORBIDDEN
    bad = forbidden.intersection(words)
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
            if dialect == POSTGRESQL and t.lower() == "from" \
                    and nxt.lower() in PG_ALLOWED_FUNCTIONS:
                # EXTRACT(... FROM CAST/DATE_TRUNC(...)) 不是表引用;
                # 函数本身仍过下面的函数白名单, 表函数绕不过去
                continue
            name = _strip_literal(nxt).lower()
            if name not in allowed_tables:
                raise SqlRejected(f"表不在白名单: {name}")
    # 函数校验: 标识符紧跟 (
    for i, t in enumerate(toks[:-1]):
        if toks[i + 1] == "(" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            fn = t.lower()
            if fn in KEYWORDS or fn in PG_KEYWORDS or fn in cte_names:
                continue
            allowed_fns = (PG_ALLOWED_FUNCTIONS if dialect == POSTGRESQL
                           else ALLOWED_FUNCTIONS)
            if fn not in allowed_fns:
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
    keywords = KEYWORDS | PG_KEYWORDS if dialect == POSTGRESQL else KEYWORDS
    allowed_fns = (PG_ALLOWED_FUNCTIONS if dialect == POSTGRESQL
                   else ALLOWED_FUNCTIONS)
    allowed_idents = (columns | allowed_tables | aliases | keywords
                      | allowed_fns | _cte_columns(toks, cte_names))
    for t in toks:
        if t.startswith("'") or re.fullmatch(r"\d+(?:\.\d+)?", t):
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            if t.lower() not in allowed_idents:
                raise SqlRejected(f"字段不在白名单: {t}")
        elif t[:1] in "\"`[":
            if _strip_literal(t).lower() not in allowed_idents:
                raise SqlRejected(f"字段不在白名单: {_strip_literal(t)}")

    # LIMIT 封顶 (含 -1/逗号式等 SQLite 等价写法, 见 _cap_limits)
    return _cap_limits(sql)


def _aliases(toks: list[str]) -> set[str]:
    """AS 别名 + 表别名 (FROM/JOIN transactions t)。"""
    out = set()
    ident = r"[A-Za-z_][A-Za-z0-9_]*"
    # CAST(x AS 类型) 里的 AS 不是别名: 否则 CAST(revenue AS JSONB)
    # 会把 jsonb 当别名放进白名单, 类型校验被绕过
    cast_depths: list[int] = []
    depth = 0
    in_cast = []
    for i, t in enumerate(toks):
        if t == "(":
            depth += 1
            if i and toks[i - 1].lower() == "cast":
                cast_depths.append(depth)
        elif t == ")":
            if cast_depths and cast_depths[-1] == depth:
                cast_depths.pop()
            depth -= 1
        in_cast.append(bool(cast_depths))
    for i, t in enumerate(toks[:-1]):
        if t.lower() == "as" and not in_cast[i] \
                and re.fullmatch(ident, toks[i + 1]):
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


def run_query(db_path: "str | Path | DatabaseConfig", sql: str) -> dict:
    """校验后只读执行, 返回 {sql, columns, rows, row_count, elapsed_ms}。

    db_path 传 DatabaseConfig 时按方言执行 (run_query_config):
    SQLite 与传路径完全一致, PostgreSQL 走翻译+复检+只读事务。
    这样 agents/quality/main 无需各自判断方言。"""
    if isinstance(db_path, DatabaseConfig):
        return run_query_config(db_path, sql)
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
        # 引擎级字符串长度上限 (SQLITE_LIMIT_LENGTH=0): 超限表达式返回
        # NULL 而非分配巨型内存, 是词法/函数白名单之外的纵深防御。
        try:
            con.setlimit(0, 1_000_000)
        except Exception:
            pass
        deadline = time.monotonic() + QUERY_TIMEOUT_MS / 1000
        con.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, 10000)
        start = time.monotonic()
        cur = con.execute(safe_sql)
        columns = [d[0] for d in cur.description or []]
        rows = [list(r) for r in cur.fetchmany(MAX_ROWS)]
        _check_result_size(rows)
        elapsed = round((time.monotonic() - start) * 1000, 1)
    except sqlite3.Error as exc:
        raise SqlRejected(f"执行被拒/失败: {exc}") from exc
    finally:
        con.close()
    return {
        "sql": safe_sql, "columns": columns, "rows": rows,
        "row_count": len(rows), "elapsed_ms": elapsed,
    }


def _check_result_size(rows: list[list]) -> None:
    """结果体积封顶: 单单元格与总体积超限直接拒绝, 不把巨型结果
    序列化进 HTTP 响应 (行数封顶挡不住单行巨型字符串)。两方言共用。"""
    total_bytes = 0
    for row in rows:
        for v in row:
            if isinstance(v, (str, bytes)):
                if len(v) > MAX_CELL_CHARS:
                    raise SqlRejected(
                        f"结果单元格过大 (上限 {MAX_CELL_CHARS} 字符)")
                total_bytes += len(v)
    if total_bytes > MAX_RESULT_BYTES:
        raise SqlRejected(f"结果体积过大 (上限 {MAX_RESULT_BYTES} 字节)")


def _normalize_pg_value(v):
    """PG 返回类型归一到与 SQLite 相同的 JSON 形态:
    Decimal->float, date/datetime->ISO 文本, 其余原样。"""
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat(sep=" ") if isinstance(
            v, datetime.datetime) else v.isoformat()
    return v


def run_query_config(config: DatabaseConfig, sql: str,
                     connect_fn=None) -> dict:
    """按连接配置执行受限 SQL。

    SQLite: 与 run_query 完全一致。PostgreSQL: 原文先过 SQLite
    方言校验 -> 翻译 -> PG 方言复检 -> 只读事务 + statement_timeout
    执行。驱动 psycopg 懒加载 (未装明确报错); connect_fn 供测试注入
    假连接。真实 PG 16.2 已实测 (2026-12-19, 106 万行同题双库对照,
    见 docs/PROJECT_STATUS.md); 设置 INSIGHTFLOW_DATABASE_URL
    后入口层即走此路径, 未设置仍为 SQLite 默认。"""
    if config.dialect == SQLITE:
        if config.sqlite_path is None:
            raise SqlRejected("SQLite 配置缺少文件路径")
        return run_query(config.sqlite_path, sql)
    if config.dialect != POSTGRESQL:
        raise SqlRejected(f"未知方言: {config.dialect}")
    safe_sql = validate_sql(sql)  # 原文按受限形态校验并封顶 LIMIT
    pg_sql = validate_sql(translate_sql(safe_sql, POSTGRESQL),
                          dialect=POSTGRESQL)
    if connect_fn is None:
        try:
            import psycopg
        except ImportError as exc:
            raise SqlRejected(
                "PostgreSQL 驱动 psycopg 未安装, 无法执行 "
                "(pip install -r requirements.txt)") from exc
        connect_fn = lambda url: psycopg.connect(url)  # noqa: E731
    start = time.monotonic()
    try:
        con = connect_fn(config.url)
    except Exception as exc:  # 连接失败同样收敛, 不裸抛驱动异常
        raise SqlRejected(f"PostgreSQL 执行被拒/失败: {exc}") from exc
    try:
        cur = con.cursor()
        # 只读事务 + 单查询超时: 与 SQLite authorizer/熔断同级防线。
        # statement_timeout 为内部整数常量, 非用户输入。
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(f"SET LOCAL statement_timeout = {QUERY_TIMEOUT_MS}")
        cur.execute(pg_sql)
        columns = [d[0] for d in cur.description or []]
        rows = [[_normalize_pg_value(v) for v in r]
                for r in cur.fetchmany(MAX_ROWS)]
        _check_result_size(rows)
        elapsed = round((time.monotonic() - start) * 1000, 1)
    except SqlRejected:
        raise
    except Exception as exc:  # 驱动异常类型不固定, 统一收敛不泄连接串
        raise SqlRejected(f"PostgreSQL 执行被拒/失败: {exc}") from exc
    finally:
        try:
            con.rollback()
        except Exception:
            pass
        con.close()
    return {"sql": pg_sql, "columns": columns, "rows": rows,
            "row_count": len(rows), "elapsed_ms": elapsed}
