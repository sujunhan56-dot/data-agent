"""结果集 -> 图表规格。前端按规格用 canvas 绘制, 不引第三方库。

推断规则: 1 行 1 列数值 -> kpi; 首列为月份 -> line;
首列类别 + 数值列 -> bar; 其余 -> table。
"""
from __future__ import annotations

import re

_MONTH = re.compile(r"^\d{4}-\d{2}$")


def chart_spec(columns: list[str], rows: list[list]) -> dict:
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
