"""月份索引迁移脚本：幂等建索引 + 月度查询走索引（临时小库）。"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.add_month_index import bench, ensure_index, has_index


def _make_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE transactions (invoice TEXT, stock_code TEXT, "
        "description TEXT, quantity INTEGER, invoice_date TEXT, "
        "price REAL, customer_id INTEGER, country TEXT, revenue REAL)")
    rows = [
        (f"INV{i}", "S1", "item", 1, f"2011-{m:02d}-15 10:00:00",
         2.0, 100 + i % 5, "United Kingdom", 2.0)
        for i in range(240) for m in (i % 12 + 1,)
    ]
    con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_ensure_index_idempotent_and_used(tmp_path):
    db = tmp_path / "t.db"
    _make_db(db)
    assert ensure_index(db) is True   # 首次新建
    assert ensure_index(db) is False  # 幂等：已存在跳过
    con = sqlite3.connect(db)
    assert has_index(con)
    con.close()
    result = bench(db, repeats=1)
    assert result["monthly_trend_all"]["uses_month_index"]
    assert result["monthly_trend_2011"]["uses_month_index"]
    assert result["monthly_trend_all"]["median_ms"] >= 0
