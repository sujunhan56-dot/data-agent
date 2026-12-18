"""Schema 白名单: 唯一事实来源, NL2SQL 提示词与 SQL 校验共用。"""
from __future__ import annotations

TABLES: dict[str, dict[str, str]] = {
    "transactions": {
        "invoice": "TEXT 订单号, 以 C 开头为取消单",
        "stock_code": "TEXT 商品编码",
        "description": "TEXT 商品名称, 可为 NULL",
        "quantity": "INTEGER 数量, 退货/取消为负",
        "invoice_date": "TEXT 下单时间 ISO 'YYYY-MM-DD HH:MM:SS'",
        "price": "REAL 单价 GBP",
        "customer_id": "INTEGER 客户ID, 可为 NULL",
        "country": "TEXT 国家/地区",
        "revenue": "REAL 行金额 GBP = quantity * price",
    }
}

# 有效销售口径: 排除取消单、退货与零价行。所有经营指标默认带此过滤。
VALID_SALES = "quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'"

# 注意: 不放行 group_concat / printf —— 前者可把整表拼成单个巨型单元格
# 绕过行数封顶批量导出, 后者 printf('%100000000c') 可任意分配内存。
# 2026-12-18 安全审计实测两者均可绕过 MAX_ROWS, 故移除 (见 SECURITY_AUDIT.md)。
ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "round", "abs", "coalesce",
    "strftime", "substr", "length", "upper", "lower", "cast", "total",
    "date", "julianday", "typeof", "nullif",
    "lag", "lead", "row_number", "rank",
}

# 结果行数封顶与单查询超时熔断, sql_guard 的校验/执行两层共用。
MAX_ROWS = 500
QUERY_TIMEOUT_MS = 10000


def schema_text() -> str:
    """把白名单渲染成给 LLM 的提示词片段, 与校验共用同一份 TABLES。"""
    lines = []
    for table, cols in TABLES.items():
        lines.append(f"表 {table}:")
        for col, desc in cols.items():
            lines.append(f"  {col} -- {desc}")
    lines.append(f"有效销售口径 WHERE {VALID_SALES}")
    lines.append("数据时间范围 2009-12-01 至 2011-12-09, 金额单位 GBP。")
    return "\n".join(lines)
