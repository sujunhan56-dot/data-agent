"""Download the UCI Online Retail II dataset and build a local SQLite database.

Source: UCI Machine Learning Repository, dataset 502 "Online Retail II"
        https://archive.ics.uci.edu/dataset/502/online+retail+ii
License: CC BY 4.0 (as listed on the UCI dataset page).
The raw file is a real transaction log of a UK-based online retailer
(2009-12-01 to 2011-12-09). No rows are synthesized; the only derived
column is revenue = quantity * price.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "online_retail_ii.zip"
DB_PATH = ROOT / "data" / "retail.db"
STATS_PATH = ROOT / "data" / "stats.json"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

DDL = """
CREATE TABLE transactions (
    invoice      TEXT NOT NULL,
    stock_code   TEXT NOT NULL,
    description  TEXT,
    quantity     INTEGER NOT NULL,
    invoice_date TEXT NOT NULL,   -- ISO 'YYYY-MM-DD HH:MM:SS'
    price        REAL NOT NULL,   -- unit price, GBP
    customer_id  INTEGER,         -- NULL when not recorded in source
    country      TEXT NOT NULL,
    revenue      REAL NOT NULL    -- derived: quantity * price
);
CREATE INDEX idx_tx_date     ON transactions(invoice_date);
CREATE INDEX idx_tx_country  ON transactions(country);
CREATE INDEX idx_tx_customer ON transactions(customer_id);
CREATE INDEX idx_tx_stock    ON transactions(stock_code);
CREATE INDEX idx_tx_invoice  ON transactions(invoice);
CREATE INDEX idx_valid_country  ON transactions(country, revenue, invoice, customer_id, quantity, price) WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_date     ON transactions(invoice_date, revenue, invoice, customer_id, quantity, price) WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_product  ON transactions(description, revenue, quantity) WHERE quantity > 0 AND price > 0;
CREATE INDEX idx_valid_customer ON transactions(customer_id, revenue) WHERE quantity > 0 AND price > 0;
-- 月度表达式索引: 月份分组/区间过滤免临时 B 树, 覆盖常用指标列。
-- 实测 (106 万行): 全量月度趋势 987->232ms, 2011 逐月 655->120ms;
-- 代价库文件约 +64MB。旧库不重建也能跑 (规则路径的日期区间谓词走
-- idx_valid_date), 重跑本脚本重建后才有此索引。
CREATE INDEX idx_valid_month ON transactions(strftime('%Y-%m', invoice_date), invoice_date, revenue, invoice, customer_id, quantity, price) WHERE quantity > 0 AND price > 0;

"""


def download() -> None:
    """下载原始 zip 到 data/raw/; 已存在且大小正常则跳过 (可重跑)。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 1_000_000:
        print(f"raw zip already present: {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes)")
        return
    print(f"downloading {URL} ...")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"saved {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes)")


def sha256(path: Path) -> str:
    """流式计算文件 SHA-256, 写入 stats.json 供核对原始数据版本。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_from_xlsx(zip_path: Path):
    """Yield (sheet_name, row_tuple) for every data row in both sheets."""
    from openpyxl import load_workbook

    with zipfile.ZipFile(zip_path) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".xlsx")][0]
        xlsx_path = RAW_DIR / name
        if not xlsx_path.exists():
            zf.extract(name, RAW_DIR)
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        header = next(it)
        print(f"sheet {sheet!r} header={header}")
        for raw in it:
            if raw is None or raw[0] is None:
                continue
            invoice, stock, desc, qty, when, price, customer, country = raw[:8]
            if isinstance(when, datetime):
                when_s = when.strftime("%Y-%m-%d %H:%M:%S")
            else:
                when_s = str(when)
            qty_i = int(qty)
            price_f = float(price)
            yield sheet, (
                str(invoice).strip(),
                str(stock).strip(),
                (str(desc).strip() if desc is not None else None),
                qty_i,
                when_s,
                price_f,
                (int(customer) if customer is not None else None),
                str(country).strip(),
                round(qty_i * price_f, 4),
            )
    wb.close()


def build() -> dict:
    """全量重建 retail.db 并写 data/stats.json; 返回统计字典。

    注意会先删旧库再重建, 不要在服务运行中对同一文件执行。
    """
    download()
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.executescript(DDL)
    per_sheet: dict[str, int] = {}
    batch: list[tuple] = []
    total = 0
    for sheet, row in rows_from_xlsx(ZIP_PATH):
        per_sheet[sheet] = per_sheet.get(sheet, 0) + 1
        batch.append(row)
        if len(batch) >= 5000:
            con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", batch)
            total += len(batch)
            batch.clear()
    if batch:
        con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)", batch)
        total += len(batch)
    con.commit()

    q = lambda sql: con.execute(sql).fetchone()[0]
    stats = {
        "source": "UCI Machine Learning Repository, Online Retail II (dataset 502)",
        "source_url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        "download_url": URL,
        "license": "CC BY 4.0",
        "zip_sha256": sha256(ZIP_PATH),
        "rows_total": q("SELECT COUNT(*) FROM transactions"),
        "rows_per_sheet": per_sheet,
        "date_min": q("SELECT MIN(invoice_date) FROM transactions"),
        "date_max": q("SELECT MAX(invoice_date) FROM transactions"),
        "distinct_invoices": q("SELECT COUNT(DISTINCT invoice) FROM transactions"),
        "distinct_customers": q("SELECT COUNT(DISTINCT customer_id) FROM transactions"),
        "rows_missing_customer": q(
            "SELECT COUNT(*) FROM transactions WHERE customer_id IS NULL"),
        "distinct_countries": q("SELECT COUNT(DISTINCT country) FROM transactions"),
        "distinct_stock_codes": q("SELECT COUNT(DISTINCT stock_code) FROM transactions"),
        "cancellation_rows": q(
            "SELECT COUNT(*) FROM transactions WHERE invoice LIKE 'C%'"),
        "negative_quantity_rows": q(
            "SELECT COUNT(*) FROM transactions WHERE quantity < 0"),
        "zero_or_negative_price_rows": q(
            "SELECT COUNT(*) FROM transactions WHERE price <= 0"),
        "valid_sales_rows": q(
            "SELECT COUNT(*) FROM transactions "
            "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"),
        "valid_sales_revenue_gbp": round(q(
            "SELECT SUM(revenue) FROM transactions "
            "WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"), 2),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    con.close()
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    assert stats["rows_total"] == total
    return stats


if __name__ == "__main__":
    sys.exit(0 if build() else 1)
