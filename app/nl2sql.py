"""自然语言 -> SQL。

两条路径, 输出都必须再过 sql_guard.validate_sql:
1. LLM 路径: 配置 LLM_API_KEY 后走 OpenAI 兼容接口 (LLM_BASE_URL/LLM_MODEL),
   提示词只给 schema 白名单与有效销售口径, 要求只输出一条 SELECT。
   未配置 key 时不调用任何外部服务, 直接走规则路径; 调用失败回退规则
   路径并在响应 engine 字段如实标注。
2. 规则路径 (无 key 时默认): 意图解析器, 覆盖经营问数的常见句式:
   指标 (销售额/订单数/客户数/销量/客单价/平均单价/退货) x
   维度 (月/季/年/星期/国家/商品/客户) x 过滤 (年/年月/半年/国家/
   海外/客户ID/商品关键词) x Top N / 占比 / 同比 / 环比 / 复购。
   解析不了明确报错 (422), 不猜测。
"""
from __future__ import annotations

import os
import re

from .schema import VALID_SALES, schema_text


class NlParseError(ValueError):
    pass


# ---------------- LLM 路径 ----------------

def llm_available() -> bool:
    """是否配置了 LLM key; 未配置时全程走规则路径, 不发外部请求。"""
    return bool(os.environ.get("LLM_API_KEY"))


def extract_sql(text: str) -> str:
    """从 LLM 回复中抽 SQL: 优先代码块, 否则取首个 SELECT/WITH 起的片段。"""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    body = m.group(1) if m else text
    m = re.search(r"\b(WITH|SELECT)\b.*", body, re.IGNORECASE | re.DOTALL)
    if not m:
        raise NlParseError("LLM 回复中没有 SQL")
    return m.group(0).strip().rstrip(";").strip()


def llm_nl2sql(question: str) -> str:
    """调 OpenAI 兼容接口生成 SQL; 返回值仍须过 sql_guard 校验。"""
    import httpx

    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    prompt = (
        "你是经营数据分析的 SQL 生成器。根据 schema 把问题翻译成一条 SQLite SELECT。\n"
        f"{schema_text()}\n"
        "规则: 只输出 SQL 本身, 不要解释; 只查 transactions 表, 只用 schema 中的列; "
        "经营指标默认带有效销售口径; 按月分组用 strftime('%Y-%m', invoice_date); "
        "结果加 LIMIT 且不超过 500; 列别名必须用 AS + 英文小写下划线。\n"
        f"问题: {question}"
    )
    resp = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
        json={"model": model, "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=30,
    )
    resp.raise_for_status()
    return extract_sql(resp.json()["choices"][0]["message"]["content"])


# ---------------- 规则路径 ----------------

RETURNS = "(quantity < 0 OR invoice LIKE 'C%')"

METRICS = [
    # (关键词, SQL 表达式, 别名, 中文名) —— 顺序即优先级
    (("退货金额", "退款金额", "取消金额"), "ROUND(SUM(revenue),2)", "return_amount", "退货金额"),
    (("退货订单", "取消订单", "退货单", "取消单"), "COUNT(DISTINCT invoice)", "return_orders", "退货订单数"),
    (("客单价", "每单金额", "average order"), "ROUND(SUM(revenue)/NULLIF(COUNT(DISTINCT invoice),0),2)", "avg_order_value", "客单价"),
    (("平均单价", "均价", "平均价格", "average price"), "ROUND(AVG(price),2)", "avg_price", "平均单价"),
    (("销售额", "消费", "营收", "收入", "金额", "revenue", "sales"), "ROUND(SUM(revenue),2)", "revenue", "销售额"),
    (("订单数", "订单量", "单量", "多少单", "orders"), "COUNT(DISTINCT invoice)", "orders", "订单数"),
    (("客户数", "客户量", "多少客户", "多少个客户", "customers"), "COUNT(DISTINCT customer_id)", "customers", "客户数"),
    (("销量", "销售量", "件数", "卖了多少", "quantity"), "SUM(quantity)", "quantity", "销量"),
    (("退货", "取消", "refund", "cancel"), "COUNT(*)", "cancel_rows", "取消/退货行数"),
]
# (关键词, 表达式, 别名, 中文名, 固定排序) 固定排序 None 表示按指标排序
DIMENSIONS = [
    (("每月", "按月", "月度", "每个月", "monthly"),
     "strftime('%Y-%m', invoice_date)", "month", "月份", "month ASC"),
    (("每季度", "按季度", "季度", "quarterly"),
     "strftime('%Y', invoice_date) || '-Q' || "
     "((CAST(strftime('%m', invoice_date) AS INTEGER) - 1) / 3 + 1)",
     "quarter", "季度", "quarter ASC"),
    (("每年", "按年", "年度", "yearly"),
     "strftime('%Y', invoice_date)", "year", "年份", "year ASC"),
    (("星期", "周几", "weekday"),
     "CASE CAST(strftime('%w', invoice_date) AS INTEGER) "
     "WHEN 0 THEN '周日' WHEN 1 THEN '周一' WHEN 2 THEN '周二' "
     "WHEN 3 THEN '周三' WHEN 4 THEN '周四' WHEN 5 THEN '周五' "
     "ELSE '周六' END", "weekday", "星期", None),
    (("趋势", "走势", "trend"),
     "strftime('%Y-%m', invoice_date)", "month", "月份", "month ASC"),
    (("国家", "地区", "country"), "country", "country", "国家", None),
    (("商品", "产品", "product"), "description", "product", "商品", None),
    (("客户", "customer"), "customer_id", "customer_id", "客户", None),
]
COUNTRIES = {
    "英国": "United Kingdom", "法国": "France", "德国": "Germany",
    "荷兰": "Netherlands", "西班牙": "Spain", "意大利": "Italy",
    "比利时": "Belgium", "瑞士": "Switzerland", "葡萄牙": "Portugal",
    "澳大利亚": "Australia", "澳洲": "Australia", "挪威": "Norway",
    "瑞典": "Sweden", "芬兰": "Finland", "丹麦": "Denmark",
    "奥地利": "Austria", "波兰": "Poland", "日本": "Japan",
    "美国": "USA", "加拿大": "Canada", "爱尔兰": "EIRE",
    "香港": "Hong Kong", "新加坡": "Singapore", "韩国": "Korea",
    "巴西": "Brazil", "泰国": "Thailand", "以色列": "Israel",
    "希腊": "Greece", "芬兰": "Finland",
}
UNSUPPORTED = ("预测", "为什么", "原因", "未来", "下个月会", "建议")


def _years(q: str) -> list[str]:
    """抽问题里的年份; 优先「2011年」写法, 否则退回裸四位年份。"""
    return re.findall(r"(20\d{2})\s*年", q) or re.findall(r"\b(20\d{2})\b", q)


def _time_filter(q: str) -> str | None:
    """时间过滤条件: 年月 > 上/下半年 > 多年 IN > 单年, 都没有返回 None。"""
    m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月", q) or \
        re.search(r"(20\d{2})-(\d{1,2})\b", q)
    if m:
        return f"strftime('%Y-%m', invoice_date) = '{m.group(1)}-{int(m.group(2)):02d}'"
    years = _years(q)
    if "上半年" in q and years:
        return (f"strftime('%Y', invoice_date) = '{years[0]}' "
                f"AND CAST(strftime('%m', invoice_date) AS INTEGER) <= 6")
    if "下半年" in q and years:
        return (f"strftime('%Y', invoice_date) = '{years[0]}' "
                f"AND CAST(strftime('%m', invoice_date) AS INTEGER) >= 7")
    if len(years) >= 2:
        in_list = ", ".join(f"'{y}'" for y in dict.fromkeys(years))
        return f"strftime('%Y', invoice_date) IN ({in_list})"
    if years:
        return f"strftime('%Y', invoice_date) = '{years[0]}'"
    return None


def _filters(q: str, is_return: bool) -> list[str]:
    """拼 WHERE 条件列表: 口径 (有效销售/退货) + 时间 + 国家/海外 +
    客户 ID + 引号商品关键词 (LIKE 特殊字符转义防通配扩大)。"""
    where = [RETURNS if is_return else VALID_SALES]
    tf = _time_filter(q)
    if tf:
        where.append(tf)
    if any(k in q for k in ("海外", "非英国", "除英国", "英国以外", "国外")):
        where.append("country <> 'United Kingdom'")
    else:
        matched = [en for cn, en in COUNTRIES.items() if cn in q]
        matched = list(dict.fromkeys(matched))
        if len(matched) >= 2:
            where.append("country IN (%s)" % ", ".join(
                f"'{c}'" for c in matched))
        elif matched:
            where.append(f"country = '{matched[0]}'")
    m = re.search(r"客户\s*(?:ID|id|编号)?\s*[:：]?\s*(\d{4,6})", q)
    if m:
        where.append(f"customer_id = {int(m.group(1))}")
    m = re.search(r"[\"“「]([^\"”」]{2,40})[\"”」]", q)
    if m and any(k in q for k in ("商品", "包含", "名称", "描述")):
        kw = (m.group(1).replace("'", "''").replace("\\", "\\\\")
              .replace("%", "\\%").replace("_", "\\_"))
        where.append(f"description LIKE '%{kw}%' ESCAPE '\\'")
    return where


def _metric(q: str, ql: str):
    """按 METRICS 顺序 (即优先级) 匹配指标, 如退货金额先于销售额。"""
    return next((m for m in METRICS if any(k in ql for k in m[0])), None)


def _dimension(q: str, ql: str, metric_alias: str):
    """匹配分组维度; 「客户数」里的客户是指标不是维度, 需排除。"""
    dim = next((d for d in DIMENSIONS
                if any(k in ql for k in d[0])
                and not (d[2] == "customer_id" and metric_alias == "customers")),
               None)
    # 「客户数」里的客户不是维度; 「按客户/每个客户/Top 客户」才是
    if dim and dim[2] == "customer_id" and not any(
            k in q for k in ("按客户", "每个客户", "各客户")) \
            and "top" not in ql and "最高" not in q and "最多" not in q \
            and "前" not in q:
        dim = None
    return dim


def _limit(q: str, ql: str, dim) -> int:
    """Top N 解析: 显式数字封顶 100; 时间维度不截断; 「最高」类默认 1。"""
    m = re.search(r"(?:top|前)\s*(\d{1,3})", ql) or \
        re.search(r"(\d{1,3})\s*个", q)
    if m:
        return max(1, min(int(m.group(1)), 100))
    if dim and dim[2] in ("month", "quarter", "year", "weekday"):
        return 100  # 时间维度不截断 (全量 25 个月)
    if any(k in q for k in ("最高", "最多", "最大", "最低", "最少")) \
            and "哪些" not in q and "排名" not in q:
        return 1
    return 10


def rule_nl2sql(question: str) -> tuple[str, dict]:
    """规则意图解析: 问题 -> (SQL, intent)。支持句式见模块 docstring;
    复购/同比/环比是固定形态单独成型, 其余走指标 x 维度通用拼装。
    解析不了抛 NlParseError, 由上层转 422, 不猜测。"""
    q = question.strip()
    ql = q.lower()
    if any(k in q for k in UNSUPPORTED):
        raise NlParseError(
            "这类问题 (预测/归因/建议) 规则路径不支持; "
            "可问具体的指标数值, 例如「2011年每月销售额趋势」")

    # 复购: 下过 >=2 单的客户占比 (固定口径, 单独成型)
    if "复购" in q or "回头客" in q:
        where = " AND ".join(_filters(q, is_return=False)
                              + ["customer_id IS NOT NULL"])
        sql = (
            "WITH per_customer AS ("
            "SELECT customer_id, COUNT(DISTINCT invoice) AS orders "
            f"FROM transactions WHERE {where} GROUP BY customer_id) "
            "SELECT COUNT(*) AS customers, "
            "SUM(CASE WHEN orders >= 2 THEN 1 ELSE 0 END) AS repeat_customers, "
            "ROUND(100.0 * SUM(CASE WHEN orders >= 2 THEN 1 ELSE 0 END) "
            "/ COUNT(*), 2) AS repeat_rate_pct "
            "FROM per_customer LIMIT 1")
        return sql, {"metric": "复购率", "dimension": None, "limit": 1}

    metric = _metric(q, ql)
    if metric is None:
        raise NlParseError(
            "没听懂指标。可以问: 销售额/订单数/客户数/销量/客单价/退货, "
            "例如「2011年每月销售额趋势」「销售额最高的10个国家」")
    _, expr, alias, metric_name = metric
    is_return = alias in ("cancel_rows", "return_amount", "return_orders")
    where = _filters(q, is_return)

    # 同比: 指定年份逐月与上一年同月对比; 环比: 逐月与上月对比 (LAG)
    if "同比" in q or "环比" in q:
        years = _years(q)
        base_where = [w for w in where
                      if not w.startswith("strftime('%Y'")]
        if "同比" in q:
            if not years:
                raise NlParseError("同比需要指定年份, 例如「2011年每月销售额同比」")
            year = int(years[0])
            cond = " AND ".join(base_where)
            sql = (
                "WITH monthly AS ("
                "SELECT strftime('%Y-%m', invoice_date) AS month, "
                f"{expr} AS value FROM transactions WHERE {cond} "
                "GROUP BY month) "
                "SELECT cur.month AS month, cur.value AS value, "
                "prev.value AS prev_year_value, "
                "ROUND(100.0 * (cur.value - prev.value) "
                "/ NULLIF(prev.value, 0), 2) AS yoy_pct "
                "FROM monthly AS cur JOIN monthly AS prev "
                "ON prev.month = strftime('%Y-%m', cur.month || '-01', '-1 year') "
                f"WHERE cur.month LIKE '{year}-%' ORDER BY month ASC LIMIT 12")
            return sql, {"metric": metric_name + "同比", "dimension": "月份",
                         "limit": 12}
        cond = " AND ".join(where)
        sql = (
            "WITH monthly AS ("
            "SELECT strftime('%Y-%m', invoice_date) AS month, "
            f"{expr} AS value FROM transactions WHERE {cond} GROUP BY month) "
            "SELECT month, value, LAG(value) OVER (ORDER BY month) AS prev_value, "
            "ROUND(100.0 * (value - LAG(value) OVER (ORDER BY month)) "
            "/ NULLIF(LAG(value) OVER (ORDER BY month), 0), 2) AS mom_pct "
            "FROM monthly ORDER BY month ASC LIMIT 100")
        return sql, {"metric": metric_name + "环比", "dimension": "月份",
                     "limit": 100}

    dim = _dimension(q, ql, alias)
    # 两年对比但没写维度词: 「2010年和2011年销售额对比」-> 按年
    if dim is None and len(set(_years(q))) >= 2 and \
            any(k in q for k in ("对比", "比较", "和", "vs")):
        dim = DIMENSIONS[2]  # year
    # 多国对比: 「英国和法国销售额」-> 按国家分组
    if dim is None and len({en for cn, en in COUNTRIES.items()
                             if cn in q}) >= 2:
        dim = next(d for d in DIMENSIONS if d[2] == "country")

    if dim and dim[2] == "product":
        where.append("description IS NOT NULL")
    if dim and dim[2] == "customer_id":
        where.append("customer_id IS NOT NULL")
    cond = " AND ".join(where)
    limit = _limit(q, ql, dim)
    ascending = any(k in q for k in ("最低", "最少", "最小"))

    if dim:
        _, dim_expr, dim_alias, dim_name, fixed_order = dim
        order = fixed_order or f"{alias} {'ASC' if ascending else 'DESC'}"
        share = ""
        if any(k in q for k in ("占比", "份额", "比例")) and not fixed_order:
            share = (f", ROUND(100.0 * {expr} / SUM({expr}) OVER (), 2) "
                     f"AS share_pct")
            metric_name += "占比"
        sql = (f"SELECT {dim_expr} AS {dim_alias}, {expr} AS {alias}{share} "
               f"FROM transactions WHERE {cond} "
               f"GROUP BY {dim_alias} ORDER BY {order} LIMIT {limit}")
        intent = {"metric": metric_name, "dimension": dim_name, "limit": limit}
    else:
        sql = (f"SELECT {expr} AS {alias} FROM transactions "
               f"WHERE {cond} LIMIT 1")
        intent = {"metric": metric_name, "dimension": None, "limit": 1}
    return sql, intent


def nl2sql(question: str) -> tuple[str, str, dict]:
    """返回 (sql, engine, intent)。LLM 失败时回退规则路径并在 engine 标注。"""
    if llm_available():
        try:
            return llm_nl2sql(question), "llm", {}
        except Exception:
            sql, intent = rule_nl2sql(question)
            return sql, "rule(fallback)", intent
    sql, intent = rule_nl2sql(question)
    return sql, "rule", intent
