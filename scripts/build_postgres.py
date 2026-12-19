"""把本地 SQLite retail.db 灌入 PostgreSQL (大件1 方言层配套)。

用法:
    INSIGHTFLOW_DATABASE_URL=postgresql://user:pass@host:5432/insightflow \
        .venv/bin/python scripts/build_postgres.py [--replace]

- 目标库须已存在 (脚本不建库); 表 transactions 不存在时按下方 DDL
  建表+索引, 已存在且有数据时拒绝覆盖, 除非显式 --replace
  (DROP 后重建)。源库默认 data/retail.db (DATA_AGENT_DB 可覆盖),
  只读打开, 不修改源库。
- invoice_date 建 TIMESTAMP、price/revenue 建 DOUBLE PRECISION,
  与 SQLite REAL/ISO 文本的数值语义对应; 方言翻译层按此形态
  实测 (2026-12-19, PostgreSQL 16.2, 1,067,371 行 COPY 约 13 秒)。
- 连接串只从环境读, 日志只打印脱敏后的 host/db。
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.dialect import POSTGRESQL, parse_database_url, redact_url  # noqa: E402

TABLE_DDL = """
CREATE TABLE transactions (
    invoice      TEXT NOT NULL,
    stock_code   TEXT NOT NULL,
    description  TEXT,
    quantity     INTEGER NOT NULL,
    invoice_date TIMESTAMP NOT NULL,
    price        DOUBLE PRECISION NOT NULL,
    customer_id  INTEGER,
    country      TEXT NOT NULL,
    revenue      DOUBLE PRECISION NOT NULL
);
"""
INDEX_DDL = """
CREATE INDEX idx_tx_date     ON transactions(invoice_date);
CREATE INDEX idx_tx_country  ON transactions(country);
CREATE INDEX idx_tx_customer ON transactions(customer_id);
CREATE INDEX idx_tx_stock    ON transactions(stock_code);
CREATE INDEX idx_tx_invoice  ON transactions(invoice);
CREATE INDEX idx_valid_country ON transactions(country, revenue, invoice,
    customer_id, quantity, price) WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_date ON transactions(invoice_date, revenue, invoice,
    customer_id, quantity, price) WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_product ON transactions(description, revenue, quantity)
    WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_customer ON transactions(customer_id, revenue)
    WHERE quantity > 0 AND price > 0;
"""
# 注: SQLite 的 idx_valid_month 是 strftime 表达式索引, PG 侧月份
# 查询走 TO_CHAR(invoice_date) 不命中表达式索引; PG 规划器对
# invoice_date 区间谓词走 idx_valid_date, 故不建月份表达式索引。


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replace", action="store_true",
                    help="目标表已有数据时 DROP 后重建 (默认拒绝覆盖)")
    args = ap.parse_args()

    url = os.environ.get("INSIGHTFLOW_DATABASE_URL", "").strip()
    if not url:
        print("未设置 INSIGHTFLOW_DATABASE_URL", file=sys.stderr)
        return 2
    config = parse_database_url(url)
    if config.dialect != POSTGRESQL:
        print("INSIGHTFLOW_DATABASE_URL 不是 PostgreSQL 连接串",
              file=sys.stderr)
        return 2
    src_path = Path(os.environ.get("DATA_AGENT_DB",
                                   ROOT / "data" / "retail.db"))
    if not src_path.exists():
        print(f"源库不存在: {src_path} (先跑 scripts/build_db.py)",
              file=sys.stderr)
        return 2
    try:
        import psycopg
    except ImportError:
        print("psycopg 未安装: pip install -r requirements.txt",
              file=sys.stderr)
        return 2

    print(f"目标: {redact_url(config.url)}  源: {src_path}")
    with psycopg.connect(config.url, autocommit=True) as con:
        exists = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_name = 'transactions'").fetchone()[0]
        if exists:
            rows = con.execute(
                "SELECT COUNT(*) FROM transactions").fetchone()[0]
            if rows and not args.replace:
                print(f"目标表已有 {rows} 行, 拒绝覆盖; "
                      "确认重建请加 --replace", file=sys.stderr)
                return 1
            con.execute("DROP TABLE transactions")
        con.execute(TABLE_DDL)  # 先灌数后建索引, COPY 快约 3 倍
        src = sqlite3.connect(f"file:{src_path.resolve()}?mode=ro",
                              uri=True)
        t0 = time.time()
        n = 0
        with con.cursor().copy("COPY transactions FROM STDIN") as copy:
            for row in src.execute("SELECT * FROM transactions"):
                copy.write_row(row)
                n += 1
        src.close()
        con.execute(INDEX_DDL)
        con.execute("ANALYZE transactions")
        total = con.execute(
            "SELECT COUNT(*) FROM transactions").fetchone()[0]
    print(f"完成: COPY {n} 行, 目标表 {total} 行, "
          f"耗时 {time.time() - t0:.1f}s")
    return 0 if total == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
