"""LIMIT 封顶的等价写法回归测试。

背景: 旧实现用正则找第一个 limit 数字, 存在三类问题——
LIMIT offset, count 封顶的是 offset 而非 count (可绕过);
LIMIT -1/+n/(n) 不匹配正则, 追加后变成双 LIMIT 语法错误;
字符串字面量里的 'limit 99999' 被静默改写成 'limit 500'。
"""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sql_guard import SqlRejected, run_query, validate_sql

BASE = "SELECT country FROM transactions"


def test_limit_comma_form_caps_count_not_offset():
    assert validate_sql(f"{BASE} LIMIT 5, 99999").endswith("LIMIT 5, 500")
    assert validate_sql(f"{BASE} LIMIT 5, 10").endswith("LIMIT 5, 10")
    assert validate_sql(f"{BASE} LIMIT 5, -1").endswith("LIMIT 5, 500")


def test_limit_unlimited_and_signed_forms_normalized():
    # -1 在 SQLite 表示无上限, 必须封顶而不是拼出第二个 LIMIT
    for form in ("LIMIT -1", "LIMIT +99999", "LIMIT (99999)",
                 "LIMIT (-1)", "LIMIT 99999"):
        assert validate_sql(f"{BASE} {form}").endswith("LIMIT 500"), form
    assert validate_sql(f"{BASE} LIMIT 10").endswith("LIMIT 10")
    assert validate_sql(f"{BASE} LIMIT 0").endswith("LIMIT 0")


def test_limit_inside_string_literal_untouched():
    sql = validate_sql(
        f"{BASE} WHERE description LIKE '%limit 99999%'")
    assert "'%limit 99999%'" in sql
    assert sql.endswith("LIMIT 500")  # 顶层仍自动补齐


def test_comment_markers_inside_literal_allowed():
    sql = validate_sql(f"{BASE} WHERE description = 'a--b'")
    assert "'a--b'" in sql
    with pytest.raises(SqlRejected):
        validate_sql(f"{BASE} -- comment")
    with pytest.raises(SqlRejected):
        validate_sql(f"{BASE} /* comment */")


def test_inner_limit_capped_and_top_level_still_added():
    sql = validate_sql(
        "WITH m AS (SELECT country FROM transactions LIMIT 99999) "
        "SELECT * FROM m")
    assert "LIMIT 500) SELECT * FROM m LIMIT 500" in sql
    sql = validate_sql(
        "SELECT * FROM (SELECT country FROM transactions LIMIT 5)")
    assert sql.endswith("LIMIT 5) LIMIT 500")


@pytest.mark.parametrize("form", [
    "LIMIT 1+99999", "LIMIT 500+99999", "LIMIT 5, 1+99999",
    "LIMIT 1.5", "LIMIT ?", "LIMIT ALL",
])
def test_limit_non_integer_rejected(form):
    with pytest.raises(SqlRejected):
        validate_sql(f"{BASE} {form}")


def test_limit_forms_execute_and_cap_rows(tmp_path):
    db = tmp_path / "t.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE transactions (country TEXT, revenue REAL, "
                "quantity INTEGER, price REAL, invoice TEXT, "
                "invoice_date TEXT, customer_id INTEGER, "
                "description TEXT, stock_code TEXT)")
    con.executemany(
        "INSERT INTO transactions VALUES (?, 1, 1, 1, '1', "
        "'2011-01-01', 1, 'x', 'A')",
        [(f"C{i}",) for i in range(600)])
    con.commit()
    con.close()
    # 旧实现下 LIMIT -1 会拼成双 LIMIT 直接执行失败
    assert run_query(db, f"{BASE} LIMIT -1")["row_count"] == 500
    assert run_query(db, f"{BASE} LIMIT 550, 99999")["row_count"] == 50
