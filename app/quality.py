"""数据质量检查与数据字典（确定性 SQL，只读）。"""
from __future__ import annotations
from pathlib import Path
from .schema import TABLES
from .sql_guard import run_query

def data_dictionary() -> dict:
    return {"tables": TABLES,
            "valid_sales": "quantity>0 AND price>0 AND invoice NOT LIKE 'C%'",
            "currency": "GBP", "range": "2009-12-01 至 2011-12-09",
            "note": "2011-12 为不完整月（截至12-09），同比需注意"}

def quality_report(db: Path) -> dict:
    q = ("SELECT COUNT(*) AS rows_total, "
         "SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS null_customer, "
         "SUM(CASE WHEN description IS NULL THEN 1 ELSE 0 END) AS null_desc, "
         "SUM(CASE WHEN quantity<=0 THEN 1 ELSE 0 END) AS nonpos_qty, "
         "SUM(CASE WHEN price<=0 THEN 1 ELSE 0 END) AS nonpos_price, "
         "SUM(CASE WHEN invoice LIKE 'C%' THEN 1 ELSE 0 END) AS cancel_rows, "
         "COUNT(DISTINCT invoice) AS invoices, "
         "COUNT(DISTINCT customer_id) AS customers, "
         "COUNT(DISTINCT country) AS countries FROM transactions")
    r = run_query(db, q)
    d = dict(zip(r["columns"], r["rows"][0]))
    total = d["rows_total"] or 1
    d["null_customer_pct"] = round(100*d["null_customer"]/total, 2)
    d["cancel_pct"] = round(100*d["cancel_rows"]/total, 2)
    return d
