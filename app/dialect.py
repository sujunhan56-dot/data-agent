"""数据库方言层: SQLite (默认) 与 PostgreSQL 的配置、引用与 SQL 翻译。

定位与诚实边界 (2026-12-19 大件1):
- 规则 NL2SQL 仍生成 SQLite 形态 SQL; 本模块负责把它翻译成
  PostgreSQL 形态, 并提供连接配置解析。SQLite 路径不经过翻译,
  行为与此前完全一致。设置 INSIGHTFLOW_DATABASE_URL 后入口
  (/ask /query /quality /health) 走 PG, 未设置仍为 SQLite。
- 真实 PostgreSQL 16.2 已实测 (2026-12-19 第二轮): 嵌入式
  实例灌入全部 1,067,371 行, 评测集 83 题同题双库对照
  (70 一致 / 4 按设计拒绝 / 1 并列排序差异 / 5 SQLite 本地
  超时而 PG 成功 / 3 真实不兼容已修复), 方言探针与 API
  端到端 (/health /ask /query /quality) 均通过。已知残余
  差异: ROUND 半分边界与 AVG 末位 (numeric vs double, 差
  至多 1 分/末位)、并列行顺序、无 NULLIF 的除零 PG 报错
  而 SQLite 返回 NULL、date() 月末加月钳制语义不同、
  LLM 生成 SQL 若在 HAVING/WHERE 用输出别名 PG 会报错
  (规则路径已改重复表达式)。生产库仍需按目标环境复验
  连接/权限/索引, 不宣称开箱即生产。
- 翻译只处理已枚举的 SQLite 写法 (strftime/date/julianday/substr/
  ROUND 双参/total/CAST(invoice AS INTEGER)/LIKE 大小写/LIMIT
  逗号式/ORDER BY NULL 序)。枚举外的写法要么原样保留 (两方言
  通用), 要么抛 DialectTranslationError 明确拒绝, 不做近似翻译
  静默改口径 (例如 strftime 的 %U/%j 直接拒绝)。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

SQLITE = "sqlite"
POSTGRESQL = "postgresql"
DIALECTS = (SQLITE, POSTGRESQL)


class DialectError(ValueError):
    """配置或方言名不合法。"""


class DialectTranslationError(DialectError):
    """该 SQL 含未枚举的 SQLite 写法, 拒绝近似翻译。"""


@dataclass(frozen=True)
class DatabaseConfig:
    """连接配置。url 含密码时 repr 自动脱敏, 不进日志/响应。"""

    dialect: str
    url: str = ""                 # postgresql 连接串 (psycopg 形态)
    sqlite_path: Path | None = None

    def __repr__(self) -> str:  # 防密码经异常/日志泄漏
        if self.dialect == POSTGRESQL:
            return f"DatabaseConfig(dialect='postgresql', url={redact_url(self.url)!r})"
        return f"DatabaseConfig(dialect='sqlite', sqlite_path={self.sqlite_path!r})"

    @property
    def placeholder(self) -> str:
        return "%s" if self.dialect == POSTGRESQL else "?"


def redact_url(url: str) -> str:
    """连接串脱敏: 只保留 scheme/host/db, 密码与查询参数不外露。"""
    try:
        p = urlparse(url)
    except ValueError:
        return "<invalid-url>"
    host = p.hostname or ""
    port = f":{p.port}" if p.port else ""
    user = f"{unquote(p.username)}@" if p.username else ""
    # Unix socket 的 ?host= 不是秘密, 保留便于辨认目标; 其余参数丢弃
    from urllib.parse import parse_qs
    sock = parse_qs(p.query).get("host", [""])[0]
    suffix = f"?host={sock}" if sock and not host else ""
    return f"{p.scheme}://{user}{host}{port}{p.path}{suffix}"


def parse_database_url(url: str) -> DatabaseConfig:
    """解析 INSIGHTFLOW_DATABASE_URL。

    支持 postgresql:// / postgres:// / postgresql+psycopg:// 与
    sqlite:///相对或绝对路径; 其余 scheme 明确拒绝, 不猜测。
    """
    url = (url or "").strip()
    if not url:
        raise DialectError("数据库连接串为空")
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    if scheme in ("postgresql", "postgres", "postgresql+psycopg",
                  "postgres+psycopg"):
        p = urlparse(url)
        # 主机可在 netloc, 也可在 ?host= (Unix socket 形式
        # postgresql://user@/db?host=/var/run/postgresql)
        from urllib.parse import parse_qs
        if not (p.hostname or parse_qs(p.query).get("host")) \
                or not p.path.strip("/"):
            raise DialectError("PostgreSQL 连接串缺少主机或库名")
        # psycopg 只认 postgresql://, 去掉 SQLAlchemy 风格驱动后缀
        normalized = "postgresql://" + url.split("://", 1)[1]
        return DatabaseConfig(dialect=POSTGRESQL, url=normalized)
    if scheme == "sqlite":
        rest = url.split("://", 1)[1]
        # sqlite:////abs/path -> /abs/path; sqlite:///rel -> rel
        path = rest[1:] if rest.startswith("//") else rest.lstrip("/")
        if not path:
            raise DialectError("SQLite 连接串缺少文件路径")
        return DatabaseConfig(dialect=SQLITE, sqlite_path=Path(path))
    raise DialectError(f"不支持的数据库 scheme: {scheme or '(无)'}")


def config_from_env(default_sqlite: Path,
                    env: dict | None = None) -> DatabaseConfig:
    """环境配置: INSIGHTFLOW_DATABASE_URL 优先, 否则 SQLite 默认路径。

    未设置连接串时与历史行为一致 (DATA_AGENT_DB / data/retail.db
    由调用方传入 default_sqlite)。"""
    env = os.environ if env is None else env
    url = env.get("INSIGHTFLOW_DATABASE_URL", "").strip()
    if url:
        return parse_database_url(url)
    return DatabaseConfig(dialect=SQLITE, sqlite_path=Path(default_sqlite))


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def quote_ident(name: str, dialect: str = SQLITE) -> str:
    """标识符引用: 两方言都用双引号; 非法标识符直接拒绝不转义凑合。"""
    if dialect not in DIALECTS:
        raise DialectError(f"未知方言: {dialect}")
    if not _IDENT.fullmatch(name or ""):
        raise DialectError(f"非法标识符: {name!r}")
    return f'"{name}"'


def convert_placeholders(sql: str, dialect: str) -> str:
    """? 占位符按方言转换 (字符串字面量内的 ? 不动)。"""
    if dialect == SQLITE:
        return sql
    if dialect != POSTGRESQL:
        raise DialectError(f"未知方言: {dialect}")
    out, i, n = [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":  # 字面量整体复制 ('' 为转义引号)
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            out.append(sql[i:j])
            i = j
        elif ch == "?":
            out.append("%s")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------- 翻译
# 递归下降式函数改写: 先定位函数调用并按括号配平切分参数, 参数内部
# 先递归翻译, 再按函数名组装 PG 形态。字符串字面量全程不被改动。

_STRFTIME_MAP = {
    "%Y": "YYYY", "%m": "MM", "%d": "DD",
    "%H": "HH24", "%M": "MI", "%S": "SS",
}
_MODIFIER = re.compile(
    r"^([+-]\d+)\s+(day|days|month|months|year|years|"
    r"hour|hours|minute|minutes|second|seconds)$")
_FUNC_CALL = re.compile(r"\b(strftime|julianday|date|substr|round|total)\s*\(",
                        re.IGNORECASE)


def _split_args(sql: str, open_idx: int) -> tuple[list[str], int]:
    """从 '(' 处切分顶层逗号参数, 返回 (args, 右括号下标)。"""
    args, depth, start, i, n = [], 0, open_idx + 1, open_idx, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    break
                i += 1
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(sql[start:i].strip())
                return args, i
        elif ch == "," and depth == 1:
            args.append(sql[start:i].strip())
            start = i + 1
        i += 1
    raise DialectTranslationError("函数调用括号不配平")


def _literal(arg: str) -> str | None:
    """单引号字面量取值 ('' 还原), 非字面量返回 None。"""
    if len(arg) >= 2 and arg[0] == "'" and arg[-1] == "'":
        return arg[1:-1].replace("''", "'")
    return None


def _ts(expr: str) -> str:
    """时间表达式统一转 timestamp: 文本列与 timestamp 列都成立。"""
    return f"CAST(({expr}) AS TIMESTAMP)"


def _strftime(fmt: str, expr: str) -> str:
    if fmt == "%w":  # 星期日=0..星期六=6, 与 SQLite 一致, 返回文本
        return (f"CAST(CAST(EXTRACT(DOW FROM {_ts(expr)}) AS INTEGER) "
                f"AS TEXT)")
    # %W: 周一为周首、首个周一前为第 00 周。PG 的 WW/IW 口径都不同,
    # 用公式复刻: (doy-1+offset)/7, offset 由当年 1 月 1 日星期决定。
    # 公式已逐日对照 SQLite strftime('%W') 验证 (1990 起 50 年)。
    if "%W" in fmt:
        ts = _ts(expr)
        week = (
            f"CAST((CAST(EXTRACT(DOY FROM {ts}) AS INTEGER) - 1 + "
            f"((CAST(EXTRACT(ISODOW FROM DATE_TRUNC('year', {ts})) "
            f"AS INTEGER) + 5) % 7) + 1) / 7 AS INTEGER)")
        parts = fmt.split("%W")
        out = []
        for idx, part in enumerate(parts):
            if part:
                out.append(_strftime(part, expr) if "%" in part
                           else f"'{part}'")
            if idx < len(parts) - 1:
                out.append(f"LPAD(CAST({week} AS TEXT), 2, '0')")
        return "(" + " || ".join(out) + ")"
    pattern, i = "", 0
    while i < len(fmt):
        if fmt[i] == "%":
            code = fmt[i:i + 2]
            if code not in _STRFTIME_MAP:
                raise DialectTranslationError(
                    f"strftime 格式 {code} 未枚举, 拒绝近似翻译")
            pattern += _STRFTIME_MAP[code]
            i += 2
        else:
            # to_char 中字母有特殊含义, 字面段用双引号包住
            j = i
            while j < len(fmt) and fmt[j] != "%":
                j += 1
            lit = fmt[i:j].replace('"', '""')
            pattern += f'"{lit}"' if any(c.isalpha() for c in lit) else lit
            i = j
    return f"TO_CHAR({_ts(expr)}, '{pattern}')"


def _date(args: list[str]) -> str:
    base = _ts(args[0])
    for mod in args[1:]:
        lit = _literal(mod)
        m = _MODIFIER.match(lit or "")
        if not m:
            raise DialectTranslationError(
                f"date() 修饰符未枚举: {mod}, 拒绝近似翻译")
        # 注: 月末加月语义两库不同 (SQLite 溢出进位, PG 钳到月末);
        # 现有生成 SQL 只对月初/最大日期做月移, 不受影响, 文档标注。
        base = f"({base} + INTERVAL '{m.group(1)} {m.group(2)}')"
    # 返回 DATE 而非 TO_CHAR 文本: 真实 PG 实测 (2026-12-19) 文本与
    # timestamp 列比较无运算符 (invoice_date >= date(...) 直接报错);
    # DATE 与 timestamp/日期字面量均可比, SELECT 输出经
    # _normalize_pg_value 归一为 ISO 文本, 与 SQLite 形态一致。
    # 文本语境 (substr/拼接) 由 substr 翻译的 CAST AS TEXT 兜底。
    return f"CAST({base} AS DATE)"


def _translate_call(name: str, args: list[str]) -> str:
    name = name.lower()
    if name == "strftime":
        if len(args) < 2:
            raise DialectTranslationError("strftime 至少需要 (格式, 表达式)")
        fmt = _literal(args[0])
        if fmt is None:
            raise DialectTranslationError("strftime 格式必须是字面量")
        expr = args[1]
        for mod in args[2:]:  # strftime(fmt, x, '-1 year') 修饰符形态
            lit = _literal(mod)
            m = _MODIFIER.match(lit or "")
            if not m:
                raise DialectTranslationError(
                    f"strftime 修饰符未枚举: {mod}, 拒绝近似翻译")
            expr = f"({_ts(expr)} + INTERVAL '{m.group(1)} {m.group(2)}')"
        return _strftime(fmt, expr)
    if name == "julianday":
        if len(args) != 1:
            raise DialectTranslationError("julianday 只支持单参数")
        # +2440587.5 使绝对值与 SQLite 儒略日一致, 差值自然一致
        return (f"(EXTRACT(EPOCH FROM {_ts(args[0])}) / 86400.0 "
                f"+ 2440587.5)")
    if name == "date":
        return _date(args)
    if name == "substr":
        if len(args) not in (2, 3):
            raise DialectTranslationError("substr 只支持 2/3 参数")
        if re.fullmatch(r"-\d+", args[1]):
            # 负起点两库语义不同 (SQLite 从尾数, PG 截断), 拒绝
            raise DialectTranslationError("substr 负起点未枚举, 拒绝翻译")
        # SQLite substr 对任意类型先转文本; PG 只接受 text。
        # timestamp/date/整数列与 date() 表达式都须显式转 TEXT
        # (真实 PG 实测), 文本列多一层 CAST 无语义变化。
        src = f"CAST({args[0]} AS TEXT)"
        return f"SUBSTR({src}, {', '.join(args[1:])})"
    if name == "round":
        if len(args) == 1:
            return f"ROUND({args[0]})"
        if len(args) == 2:
            # PG 无 round(double, int), 须经 numeric; 转回 double
            # 保持与 SQLite 相同的 JSON 数值形态
            return (f"CAST(ROUND(CAST(({args[0]}) AS NUMERIC), {args[1]}) "
                    f"AS DOUBLE PRECISION)")
        raise DialectTranslationError("round 只支持 1/2 参数")
    if name == "total":
        if len(args) != 1:
            raise DialectTranslationError("total 只支持单参数")
        # SQLite total() 空集返回 0.0, PG SUM 返回 NULL
        return f"CAST(COALESCE(SUM({args[0]}), 0) AS DOUBLE PRECISION)"
    raise DialectTranslationError(f"未枚举函数: {name}")


def _translate_functions(sql: str) -> str:
    out, i = [], 0
    while True:
        m = _FUNC_CALL.search(sql, i)
        if not m:
            out.append(sql[i:])
            return "".join(out)
        # 字面量内的函数名不翻译: 若匹配点落在引号内则跳过
        if sql.count("'", 0, m.start()) % 2 == 1:
            out.append(sql[i:m.end()])
            i = m.end()
            continue
        args, close = _split_args(sql, m.end() - 1)
        args = [_translate_functions(a) for a in args]
        out.append(sql[i:m.start()])
        out.append(_translate_call(m.group(1), args))
        i = close + 1


def translate_to_postgresql(sql: str) -> str:
    """把受限 SQLite 形态 SQL 翻译为 PostgreSQL 形态。

    调用方须先用 sql_guard.validate_sql (SQLite 方言) 校验原文,
    翻译后再用 validate_sql(..., dialect='postgresql') 复检;
    本函数不做安全校验, 只做等价改写。"""
    # CAST(invoice AS INTEGER): 取消单号 'C...' 在 SQLite 转 0,
    # PG 直接报错; 用正则守卫复刻 0 语义
    sql = re.sub(
        r"(?i)\bCAST\(\s*invoice\s+AS\s+INTEGER\s*\)",
        "(CASE WHEN invoice ~ '^-?[0-9]+$' "
        "THEN CAST(invoice AS INTEGER) ELSE 0 END)", sql)
    sql = _translate_functions(sql)
    # LIKE: SQLite 对 ASCII 大小写不敏感, PG LIKE 敏感 -> ILIKE。
    # 只改字面量外的 LIKE 关键字 (含 NOT LIKE)
    sql = _replace_outside_literals(sql, r"(?i)\bLIKE\b", "ILIKE")
    # LIMIT offset, count 逗号式 PG 不支持 -> LIMIT count OFFSET offset
    sql = _replace_outside_literals(
        sql, r"(?i)\bLIMIT\s+(\d+)\s*,\s*(\d+)",
        lambda m: f"LIMIT {m.group(2)} OFFSET {m.group(1)}")
    # ORDER BY NULL 序: SQLite ASC 空值在前/DESC 在后, PG 相反;
    # 显式标注保持排名口径一致 (只处理顶层 ORDER BY 段)
    sql = _order_by_nulls(sql)
    return sql


def _replace_outside_literals(sql: str, pattern: str, repl) -> str:
    parts = re.split(r"('(?:[^']|'')*')", sql)
    for idx in range(0, len(parts), 2):
        parts[idx] = re.sub(pattern, repl, parts[idx])
    return "".join(parts)


def _order_by_nulls(sql: str) -> str:
    """逐个 ORDER BY (含窗口 OVER 内与子查询内) 补显式 NULLS 序。

    SQLite ASC 空值在前/DESC 在后, PG 相反。旧实现只处理第一个
    ORDER BY 且不看括号深度: 真实 PG 实测 (2026-12-19) 窗口
    ROW_NUMBER() OVER (ORDER BY ...) 被当顶层排序改写, 生成
    "GROUP BY country ASC NULLS FIRST" 非法 SQL。每组第一/累计/
    移动平均类问题都带窗口 ORDER BY, 必须按深度逐段处理:
    段尾为同深度 LIMIT/OFFSET/UNION 等关键字, 或使深度下降的
    右括号 (窗口/子查询结束)。窗口帧 ROWS/RANGE BETWEEN 前
    插入 NULLS 序, 帧本身不动。
    """
    # 先标出字面量外每个位置的括号深度
    depths = [0] * (len(sql) + 1)
    depth, i, n = 0, 0, len(sql)
    while i < n:
        ch = sql[i]
        depths[i] = depth
        if ch == "'":
            i += 1
            while i < n:
                depths[i] = depth
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        depths[i + 1] = depth
                        i += 2
                        continue
                    break
                i += 1
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    depths[n] = depth

    occurrences = []
    for m in re.finditer(r"(?i)\border\s+by\b", sql):
        if sql.count("'", 0, m.start()) % 2 == 1:
            continue  # 字面量内
        occurrences.append((m.start(), m.end(), depths[m.start()]))

    # 从右往左改写, 左侧偏移不受影响
    for _start, seg_start, seg_depth in reversed(occurrences):
        seg_end, i = n, seg_start
        while i < n:
            if depths[i] < seg_depth or (
                    sql[i] == ")" and depths[i] <= seg_depth):
                seg_end = i
                break
            if depths[i] == seg_depth:
                kw = re.match(
                    r"(?i)(limit|offset|union|intersect|except|fetch)\b",
                    sql[i:])
                if kw and (i == seg_start or not (
                        sql[i - 1].isalnum() or sql[i - 1] == "_")):
                    seg_end = i
                    break
            i += 1
        seg = sql[seg_start:seg_end]
        items, d, start_i = [], 0, 0
        for j, ch in enumerate(seg):
            if ch == "'":
                continue
            if ch == "(":
                d += 1
            elif ch == ")":
                d -= 1
            elif ch == "," and d == 0:
                items.append(seg[start_i:j])
                start_i = j + 1
        items.append(seg[start_i:])
        fixed = []
        for item in items:
            frame = re.search(r"(?i)\b(rows|range|groups)\s+between\b",
                              item)
            head = item[:frame.start()] if frame else item
            tail = item[frame.start():] if frame else ""
            stripped = head.strip()
            if not stripped or re.search(r"(?i)\bnulls\b", stripped):
                fixed.append(item)
            elif re.search(r"(?i)\bdesc\s*$", stripped):
                fixed.append(head.rstrip() + " NULLS LAST"
                             + (" " + tail if tail else ""))
            elif re.search(r"(?i)\basc\s*$", stripped):
                fixed.append(head.rstrip() + " NULLS FIRST"
                             + (" " + tail if tail else ""))
            else:
                fixed.append(head.rstrip() + " ASC NULLS FIRST"
                             + (" " + tail if tail else ""))
        joined = ",".join(fixed)
        if seg.endswith((" ", "\t")) and not joined.endswith(" "):
            joined += " "
        sql = sql[:seg_start] + joined + sql[seg_end:]
    return sql


def translate_sql(sql: str, dialect: str) -> str:
    """按目标方言翻译; SQLite 原样返回 (默认路径零改动)。"""
    if dialect == SQLITE:
        return sql
    if dialect == POSTGRESQL:
        return translate_to_postgresql(sql)
    raise DialectError(f"未知方言: {dialect}")
