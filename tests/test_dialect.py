"""PostgreSQL 方言层测试 (大件1)。

单元测试验证配置解析、SQL 翻译形态、PG 守卫不放宽、假连接下
只读/超时调用形态。真实 PG 16.2 实测 (2026-12-19, 106 万行
同题双库对照 + API 端到端) 见 docs/PROJECT_STATUS.md, 不在本
文件内跑 (CI 无 PG 实例)。
"""
import datetime
import decimal
import sqlite3
from pathlib import Path

import pytest

from app.dialect import (DialectError, DialectTranslationError,
                         config_from_env, convert_placeholders,
                         parse_database_url, quote_ident, redact_url,
                         translate_sql)
from app.nl2sql import nl2sql
from app.sql_guard import SqlRejected, run_query_config, validate_sql


def pg(sql: str) -> str:
    """完整管线: SQLite 形态校验 -> 翻译 -> PG 形态复检。"""
    return validate_sql(translate_sql(validate_sql(sql), "postgresql"),
                        dialect="postgresql")


# ---- 连接配置 ----
def test_parse_postgresql_url_and_redact():
    cfg = parse_database_url(
        "postgresql+psycopg://alice:s3cret@db.example.com:5433/shop")
    assert cfg.dialect == "postgresql"
    assert cfg.url.startswith("postgresql://alice:")
    assert "s3cret" not in repr(cfg)
    assert redact_url(cfg.url) == \
        "postgresql://alice@db.example.com:5433/shop"
    assert cfg.placeholder == "%s"


def test_parse_sqlite_url_and_env_default():
    cfg = parse_database_url("sqlite:////tmp/x.db")
    assert cfg.dialect == "sqlite" and cfg.sqlite_path == Path("/tmp/x.db")
    assert cfg.placeholder == "?"
    default = config_from_env(Path("data/retail.db"), env={})
    assert default.dialect == "sqlite"
    assert default.sqlite_path == Path("data/retail.db")
    env_cfg = config_from_env(
        Path("data/retail.db"),
        env={"INSIGHTFLOW_DATABASE_URL": "postgres://u:p@h/db"})
    assert env_cfg.dialect == "postgresql"


@pytest.mark.parametrize("url", ["mysql://u:p@h/db", "oracle://h/db",
                                 "", "postgresql://onlyhost",
                                 "sqlite://"])
def test_parse_rejects_unknown_or_incomplete(url):
    with pytest.raises(DialectError):
        parse_database_url(url)


def test_quote_ident_and_placeholders():
    assert quote_ident("transactions", "postgresql") == '"transactions"'
    assert quote_ident("month", "sqlite") == '"month"'
    with pytest.raises(DialectError):
        quote_ident('x"; DROP TABLE t', "postgresql")
    sql = "SELECT * FROM transactions WHERE country = ? AND note = 'a?b'"
    assert convert_placeholders(sql, "postgresql") == \
        "SELECT * FROM transactions WHERE country = %s AND note = 'a?b'"
    assert convert_placeholders(sql, "sqlite") == sql


# ---- 翻译形态 ----
def test_translate_month_round_like_limit_nulls():
    out = pg("SELECT strftime('%Y-%m', invoice_date) AS month, "
             "ROUND(SUM(revenue), 2) AS v FROM transactions "
             "WHERE description LIKE '%HEART%' GROUP BY month "
             "ORDER BY v DESC LIMIT 5, 10")
    assert "TO_CHAR(CAST((invoice_date) AS TIMESTAMP), 'YYYY-MM')" in out
    assert "ROUND(CAST((SUM(revenue)) AS NUMERIC), 2)" in out
    assert "ILIKE '%HEART%'" in out          # SQLite LIKE 大小写不敏感
    assert "ORDER BY v DESC NULLS LAST" in out
    assert out.endswith("LIMIT 10 OFFSET 5")


def test_translate_weekday_julianday_total_substr_invoice_cast():
    assert "EXTRACT(DOW FROM" in pg(
        "SELECT CAST(strftime('%w', invoice_date) AS INTEGER) AS wd "
        "FROM transactions")
    out = pg("SELECT CAST(julianday(MAX(invoice_date)) "
             "- julianday(MIN(invoice_date)) AS INTEGER) AS days "
             "FROM transactions")
    assert out.count("EXTRACT(EPOCH FROM") == 2
    assert "2440587.5" in out
    assert "COALESCE(SUM(revenue), 0)" in pg(
        "SELECT total(revenue) AS v FROM transactions")
    assert "SUBSTR(CAST(invoice_date AS TEXT), 1, 10)" in pg(
        "SELECT substr(invoice_date, 1, 10) AS day FROM transactions")
    # 取消单号 C... 在 SQLite CAST 转 0, PG 须守卫复刻而非报错
    assert "invoice ~ '^-?[0-9]+$'" in pg(
        "SELECT invoice FROM transactions "
        "ORDER BY CAST(invoice AS INTEGER) DESC LIMIT 3")


def test_translate_date_modifier_and_strftime_modifier():
    out = pg("SELECT country FROM transactions WHERE invoice_date >= "
             "date((SELECT MAX(invoice_date) FROM transactions), "
             "'-7 days')")
    assert "INTERVAL '-7 days'" in out
    out = pg("SELECT strftime('%Y-%m', invoice_date, '-1 year') AS ym "
             "FROM transactions")
    assert "INTERVAL '-1 year'" in out


def test_week_formula_matches_sqlite_percent_w():
    # 翻译层 %W 公式 (doy-1+offset)//7 逐日对照 SQLite, 防周口径漂移
    con = sqlite3.connect(":memory:")
    day = datetime.date(2009, 1, 1)
    for _ in range(365 * 6):
        expected = int(con.execute(
            "SELECT strftime('%W', ?)", (day.isoformat(),)).fetchone()[0])
        jan1 = datetime.date(day.year, 1, 1)
        offset = ((jan1.isoweekday() + 5) % 7) + 1
        got = (day.timetuple().tm_yday - 1 + offset) // 7
        assert got == expected, day
        day += datetime.timedelta(days=1)
    out = pg("SELECT strftime('%Y-W%W', invoice_date) AS week "
             "FROM transactions GROUP BY week")
    assert "EXTRACT(ISODOW FROM DATE_TRUNC('year'" in out
    assert "LPAD" in out


@pytest.mark.parametrize("sql", [
    "SELECT strftime('%U', invoice_date) AS w FROM transactions",
    "SELECT substr(description, -1) AS x FROM transactions",
    "SELECT date(invoice_date, 'start of month') AS d FROM transactions",
])
def test_translate_rejects_unenumerated(sql):
    with pytest.raises(DialectTranslationError):
        translate_sql(validate_sql(sql), "postgresql")


def test_sqlite_translation_is_identity():
    sql = "SELECT strftime('%Y-%m', invoice_date) AS m FROM transactions"
    assert translate_sql(sql, "sqlite") == sql


# ---- PG 守卫不放宽 ----
@pytest.mark.parametrize("sql", [
    "SELECT pg_sleep(10) FROM transactions",
    "COPY transactions TO '/tmp/x'",
    "SELECT country FROM transactions; DROP TABLE transactions",
    "SELECT $$x$$ AS v FROM transactions",
    "SELECT E'\\x41' AS v FROM transactions",
    "SELECT CAST(revenue AS JSONB) AS v FROM transactions",
    "SELECT strftime('%Y', invoice_date) AS y FROM transactions",
    "SELECT password FROM transactions",
    "SELECT country FROM pg_catalog.pg_tables",
    "SET statement_timeout = 0",
])
def test_pg_guard_rejects(sql):
    with pytest.raises(SqlRejected):
        validate_sql(sql, dialect="postgresql")


def test_sqlite_guard_still_rejects_pg_functions():
    with pytest.raises(SqlRejected):
        validate_sql("SELECT to_char(invoice_date, 'YYYY') AS y "
                     "FROM transactions")


# ---- 执行层 (假连接, 非真实 PG 实测) ----
class _FakeCursor:
    def __init__(self, con):
        self.con = con
        self.description = [("month",), ("v",), ("at",)]

    def execute(self, sql):
        self.con.statements.append(sql)

    def fetchmany(self, n):
        return [("2011-01", decimal.Decimal("12.30"),
                 datetime.datetime(2011, 1, 2, 3, 4, 5))]


class _FakeCon:
    def __init__(self):
        self.statements = []
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return _FakeCursor(self)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_pg_execution_readonly_timeout_and_normalize():
    fake = _FakeCon()
    cfg = parse_database_url("postgresql://u:p@h/db")
    result = run_query_config(
        cfg,
        "SELECT strftime('%Y-%m', invoice_date) AS month, "
        "ROUND(SUM(revenue), 2) AS v, MAX(invoice_date) AS at "
        "FROM transactions GROUP BY month",
        connect_fn=lambda url: fake)
    assert fake.statements[0] == "SET TRANSACTION READ ONLY"
    assert fake.statements[1].startswith("SET LOCAL statement_timeout =")
    assert "TO_CHAR" in fake.statements[2]
    assert result["rows"] == [["2011-01", 12.3, "2011-01-02 03:04:05"]]
    assert fake.rolled_back and fake.closed


def test_pg_execution_missing_driver_is_explicit():
    cfg = parse_database_url("postgresql://u:p@h/db")
    with pytest.raises(SqlRejected, match="psycopg 未安装|执行被拒"):
        run_query_config(cfg, "SELECT COUNT(*) AS n FROM transactions")


def test_pg_connect_failure_is_wrapped_not_raw():
    # 连接阶段失败 (驱动已装但连不上) 也必须收敛为 SqlRejected,
    # 不能裸抛驱动异常; 用注入的假连接确定性复现, 不依赖网络环境
    # (假主机名在某些网络会被通配 DNS 解析到真实地址)。
    cfg = parse_database_url("postgresql://u:p@db.example.com/db")

    def boom(url):
        raise ConnectionError("connection refused")

    with pytest.raises(SqlRejected, match="执行被拒"):
        run_query_config(cfg, "SELECT COUNT(*) AS n FROM transactions",
                         connect_fn=boom)


# ---- 规则路径生成 SQL 的翻译覆盖 ----
QUESTIONS = [
    "2011年每月销售额趋势", "销售额最高的10个国家", "2011年总销售额是多少",
    "销量最高的10个商品", "每个月订单数趋势", "英国2011年每月销售额",
    "消费最高的10个客户", "2010年客单价是多少", "各国家销售额占比",
    "2011年每月销售额同比", "复购客户占比是多少", "各国家每月销售额",
    "销售额和订单数按月趋势", "人均消费是多少", "退货率是多少",
    "销售额超过10万的国家有哪些", "每月新增客户数", "累计销售额按月",
    "哪个时段销售额最高", "每季度销售额", "每半年销售额", "每周销售额",
    "平均每周销售额", "季均销售额", "日均客户数", "星期几销售额最高",
    "含HEART的商品销售额", "最近30天销售额", "2011年每季度销售额同比",
    "法国占当季度销售额比例", "平均每季度客户数", "数据时间范围",
    "最大订单金额", "客户平均购买间隔", "每月增长率",
    "销售额最高的前三单", "退货金额是多少", "平均每天销售额",
    "每小时订单数", "双月销售额", "每个国家最畅销的商品",
    "每月销量最高的商品", "销售额移动平均", "最近3个月销售额",
    "昨天销售额", "有一单超过100元的客户数",
    "周一和周五订单数对比", "春季和夏季销售额对比",
]


def test_rule_sql_translates_and_passes_pg_guard():
    for q in QUESTIONS:
        sql = nl2sql(q)[0]
        out = pg(sql)  # 任一题翻译/复检失败即在此暴露
        assert "strftime" not in out.lower(), q
        assert "julianday" not in out.lower(), q


# ---- 2026-12-19 真实 PG 16.2 实测修复回归 ----
def test_window_order_by_nulls_inside_over():
    # 旧实现把窗口 ORDER BY 当顶层改写, 生成 GROUP BY x ASC NULLS
    # FIRST 非法 SQL; 每组第一/累计/移动平均都带窗口排序
    out = pg("SELECT country, ROW_NUMBER() OVER "
             "(ORDER BY SUM(revenue) DESC) AS rn FROM transactions "
             "GROUP BY country LIMIT 3")
    assert "OVER (ORDER BY SUM(revenue) DESC NULLS LAST)" in out
    assert "GROUP BY country LIMIT" in out
    out = pg("SELECT strftime('%Y-%m', invoice_date) AS month, "
             "SUM(SUM(revenue)) OVER (ORDER BY "
             "strftime('%Y-%m', invoice_date) "
             "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS ma "
             "FROM transactions GROUP BY month ORDER BY month")
    assert "ASC NULLS FIRST ROWS BETWEEN" in out
    assert "ORDER BY month ASC NULLS FIRST LIMIT 500" in out


def test_subquery_order_by_and_limit_spacing():
    out = pg("SELECT country, v FROM (SELECT country, SUM(revenue) AS v "
             "FROM transactions GROUP BY country ORDER BY v DESC "
             "LIMIT 5) ORDER BY country")
    assert "ORDER BY v DESC NULLS LAST LIMIT 5" in out
    assert "ORDER BY country ASC NULLS FIRST LIMIT 500" in out


def test_date_returns_date_type_for_timestamp_compare():
    # TO_CHAR 文本与 timestamp 列比较在 PG 无运算符, 必须返回 DATE
    out = pg("SELECT country FROM transactions WHERE invoice_date >= "
             "date((SELECT MAX(invoice_date) FROM transactions), "
             "'-7 days')")
    assert "CAST(" in out and "AS DATE)" in out
    assert "TO_CHAR" not in out


def test_substr_source_always_text():
    assert "SUBSTR(CAST(customer_id AS TEXT), 1, 2)" in pg(
        "SELECT substr(customer_id, 1, 2) AS v FROM transactions")
    assert "SUBSTR(CAST(description AS TEXT), 1, 3)" in pg(
        "SELECT substr(description, 1, 3) AS v FROM transactions")


def test_socket_database_url():
    cfg = parse_database_url(
        "postgresql://postgres:@/insightflow?host=/var/run/postgresql")
    assert cfg.dialect == "postgresql"
    assert "host=/var/run/postgresql" in repr(cfg)


def test_rule_having_repeats_expr_not_alias():
    # PG 不认 HAVING 输出别名 (真实实例实测报错), 生成端重复表达式
    for q in ("销售额超过10万的国家有哪些", "消费超过1万的客户有多少",
              "销售额超过德国的国家", "一单超过100元的订单数",
              "复购率超过30%的国家", "销售额在50到100000之间的国家"):
        sql = nl2sql(q)[0]
        assert "HAVING value" not in sql, q
        assert "HAVING revenue" not in sql, q
        pg(sql)
