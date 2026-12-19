"""结果集 -> 文字结论。纯模板生成, 只陈述结果里能直接读出的事实:
单值、排名首位及其在返回行中的占比、时间序列的峰值/谷值/首尾变化。
不做归因和预测。"""
from __future__ import annotations

import re

_MONTH = re.compile(r"^\d{4}-\d{2}$")
_MONEY_COLS = {"revenue", "avg_order_value", "avg_price", "return_amount",
               "value", "prev_value", "prev_year_value", "avg_customer_value",
               "max_price", "min_price", "max_line_revenue", "daily_revenue",
               "monthly_revenue", "cumulative_value"}


def _fmt(col: str, v) -> str:
    """按列名决定格式: 金额列加 £ 与千分位, 计数列只加千分位。"""
    if v is None:
        return "无数据"
    if isinstance(v, float):
        s = f"{v:,.2f}"
    elif isinstance(v, int):
        s = f"{v:,}"
    else:
        return str(v)
    return f"£{s}" if col in _MONEY_COLS or col.startswith("moving_avg") else s


def conclude(columns: list[str], rows: list[list], intent: dict | None = None) -> str:
    """生成一句话结论, 只陈述结果里能直接读出的事实。

    分支: 空结果 / 单值 / 单行多列逐列陈述 / 月份序列的峰谷与首尾
    变化 / 类别排名的首位及其在返回行中的占比 (有 share_pct 列时
    再补全量占比)。intent 提供指标中文名, 缺失时退回列名。
    """
    if not rows:
        return "查询无结果: 当前过滤条件下没有数据。"
    metric = (intent or {}).get("metric") or (columns[-1] if columns else "结果")

    if len(rows) == 1 and len(columns) == 1:
        return f"{metric}为 {_fmt(columns[0], rows[0][0])}。"
    if len(rows) == 1:
        parts = [f"{c}={_fmt(c, v)}" for c, v in zip(columns, rows[0])]
        return "查询结果: " + ", ".join(parts) + "。"

    # 双维度 (月份×国家等): 首位组合陈述, 不套单维度模板
    if "×" in str((intent or {}).get("dimension") or "") \
            and len(columns) >= 3 \
            and all(isinstance(r[2], (int, float)) for r in rows):
        top = max(rows, key=lambda r: r[2])
        return (f"共 {len(rows)} 行, {metric}最高组合是 {top[0]} / {top[1]}"
                f"({_fmt(columns[2], top[2])})。")

    labels = [str(r[0]) for r in rows]
    # 累计/移动平均的结论看最后一列, 不是原始 value 列
    vcol = 2 if len(columns) >= 3 and (
        columns[2] == "cumulative_value"
        or columns[2].startswith("moving_avg")) else 1
    values = [r[vcol] if len(r) > vcol else None for r in rows]
    if not all(isinstance(v, (int, float)) for v in values):
        return f"共返回 {len(rows)} 行结果。"

    col = columns[vcol]
    if all(_MONTH.match(x) for x in labels) and labels == sorted(labels):
        peak = max(range(len(rows)), key=lambda i: values[i])
        trough = min(range(len(rows)), key=lambda i: values[i])
        text = (f"共 {len(rows)} 个月, {metric}峰值在 {labels[peak]}"
                f"({_fmt(col, values[peak])}), 谷值在 {labels[trough]}"
                f"({_fmt(col, values[trough])})")
        if values[0]:
            change = 100.0 * (values[-1] - values[0]) / abs(values[0])
            text += (f"; 从 {labels[0]} 到 {labels[-1]} "
                     f"{'上升' if change >= 0 else '下降'} {abs(change):.1f}%")
        return text + "。"

    total = sum(values)
    top_i = max(range(len(rows)), key=lambda i: values[i])
    text = (f"共 {len(rows)} 行, {metric}最高的是 {labels[top_i]}"
            f"({_fmt(col, values[top_i])})")
    if total > 0 and len(rows) > 1:
        text += f", 占返回行合计的 {100.0 * values[top_i] / total:.1f}%"
    if len(columns) >= 3 and columns[2] == "share_pct" \
            and isinstance(rows[top_i][2], (int, float)):
        text += f", 全量占比 {rows[top_i][2]:.2f}%"
    return text + "。"
