"""给已有 retail.db 补月份表达式索引（幂等迁移，不必全量重建）。

背景：scripts/build_db.py 的 DDL 已含 idx_valid_month，但旧库
（2026-12-18 前构建）没有它，月度分组走全表扫描 + 临时 B 树，
复购/月度类查询在 106 万行上曾逼近 10 秒熔断。本脚本对已有库
CREATE INDEX IF NOT EXISTS，并用 EXPLAIN QUERY PLAN + 真实计时
验证月度趋势与复购查询确实走索引。

用法:
  .venv/bin/python scripts/add_month_index.py            # 迁移 + 验证
  .venv/bin/python scripts/add_month_index.py --bench    # 只计时不迁移
  .venv/bin/python scripts/add_month_index.py --db 路径  # 指定库
代价：库文件约 +64MB（索引覆盖常用指标列）。索引定义与 build_db.py
DDL 保持一致，重建库与迁移库结果相同。
"""
from __future__ import annotations

import argparse
import sqlite3
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "retail.db"

INDEX_NAME = "idx_valid_month"
INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_valid_month ON transactions("
    "strftime('%Y-%m', invoice_date), invoice_date, revenue, invoice, "
    "customer_id, quantity, price) WHERE quantity > 0 AND price > 0"
)

VALID = "quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"
# 与 app/nl2sql.py 实际生成的月度趋势/复购 SQL 同形
BENCH_QUERIES = {
    "monthly_trend_all": (
        "SELECT strftime('%Y-%m', invoice_date) AS month, "
        f"ROUND(SUM(revenue), 2) AS revenue FROM transactions WHERE {VALID} "
        "GROUP BY month ORDER BY month ASC LIMIT 100"),
    "monthly_trend_2011": (
        "SELECT strftime('%Y-%m', invoice_date) AS month, "
        f"ROUND(SUM(revenue), 2) AS revenue FROM transactions WHERE {VALID} "
        "AND invoice_date >= '2011-01-01' AND invoice_date < '2012-01-01' "
        "AND strftime('%Y-%m', invoice_date) >= '2011-01' "
        "AND strftime('%Y-%m', invoice_date) < '2012-01' "
        "GROUP BY month ORDER BY month ASC LIMIT 100"),
    "repurchase": (
        "WITH per_customer AS (SELECT customer_id, "
        "COUNT(DISTINCT invoice) AS orders FROM transactions "
        f"WHERE {VALID} AND customer_id IS NOT NULL GROUP BY customer_id) "
        "SELECT COUNT(*) AS customers, "
        "SUM(CASE WHEN orders >= 2 THEN 1 ELSE 0 END) AS repeat_customers "
        "FROM per_customer LIMIT 1"),
}


def has_index(con: sqlite3.Connection) -> bool:
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name=?",
        (INDEX_NAME,)).fetchone() is not None


def ensure_index(db_path: str | Path) -> bool:
    """幂等建索引；返回是否新建（已存在返回 False）。"""
    con = sqlite3.connect(db_path)
    try:
        existed = has_index(con)
        if not existed:
            con.execute(INDEX_DDL)
            con.commit()
        return not existed
    finally:
        con.close()


def bench(db_path: str | Path, repeats: int = 3) -> dict:
    """对代表性查询计时（中位数）并附 EXPLAIN QUERY PLAN 摘要。"""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        out = {}
        for name, sql in BENCH_QUERIES.items():
            plan = [r[3] for r in con.execute("EXPLAIN QUERY PLAN " + sql)]
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                con.execute(sql).fetchall()
                times.append((time.perf_counter() - t0) * 1000)
            out[name] = {
                "median_ms": round(statistics.median(times), 1),
                "plan": plan,
                "uses_month_index": any(INDEX_NAME in p for p in plan),
            }
        return out
    finally:
        con.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--bench", action="store_true", help="只计时，不迁移")
    args = ap.parse_args()
    db = Path(args.db)
    if not db.exists():
        print(f"数据库不存在: {db}（先运行 scripts/build_db.py）")
        return 1
    if not args.bench:
        created = ensure_index(db)
        print(f"{INDEX_NAME}: {'新建完成' if created else '已存在，跳过'}"
              f"（库大小 {db.stat().st_size / 1e6:.0f}MB）")
    for name, r in bench(db).items():
        print(f"{name}: 中位 {r['median_ms']}ms "
              f"走月份索引={r['uses_month_index']}")
        for line in r["plan"]:
            print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
