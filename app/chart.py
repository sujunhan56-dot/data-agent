"""结果集 -> 图表规格。前端按规格用 canvas 绘制, 不引第三方库。

推断规则: 1 行 1 列数值 -> kpi; 首列为月份 -> line;
首列类别 + 数值列 -> bar; 其余 -> table。
"""
from __future__ import annotations

import re

_MONTH = re.compile(r"^\d{4}-\d{2}$")


def chart_spec(columns: list[str], rows: list[list]) -> dict:
    """把结果集推断成前端图表规格。

    只看形状不看列名语义: 1 行 1 列 -> kpi; 首列全部是 YYYY-MM 且
    第二列全数值 -> line; 首列类别 + 第二列全数值 -> bar;
    空结果、第二列含非数值/None 时退回 table, 不硬凑图表。
    多于两列时只取前两列作图 (如占比查询的 share_pct 不进图)。
    """
    if not rows or not columns:
        return {"type": "table", "labels": [], "values": []}
    if len(rows) == 1 and len(columns) == 1:
        return {"type": "kpi", "label": columns[0], "value": rows[0][0]}
    if len(columns) >= 2:
        labels = [str(r[0]) for r in rows]
        values = [r[1] if isinstance(r[1], (int, float)) else None for r in rows]
        if all(v is not None for v in values):
            ctype = "line" if all(_MONTH.match(x) for x in labels) else "bar"
            return {"type": ctype, "x": columns[0], "y": columns[1],
                    "labels": labels, "values": values}
    return {"type": "table", "labels": [], "values": []}
