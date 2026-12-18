"""确定性分析: 对查询结果做可复现的统计汇总, 纯标准库、无随机、无外部调用。

口径约定 (所有函数一致):
- None、非数值、NaN/inf 一律视为缺失并跳过; bool 不算数值。
- 比率类返回值 (环比/同比/份额) 都是小数形式, 0.1 表示 10%, 不做百分数换算。
- describe 的 std 是总体标准差 (描述给定数据集本身, 非抽样推断);
  分位数用线性插值 (与 numpy 默认 type-7 一致)。
- 无法计算时返回 None 而不是抛错或编造 0: 空序列、零除、方差为零等。
  仅当并行序列长度不一致 (调用方 bug) 时抛 ValueError。
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})(?:-\d{2})?$")


def _num(v) -> float | None:
    """把单个值转成有限 float; 缺失/非数值/bool/NaN/inf 返回 None。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _clean(values: Iterable) -> list[float]:
    return [f for v in values if (f := _num(v)) is not None]


def _paired(a: Sequence, b: Sequence, name_a: str, name_b: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"{name_a} 与 {name_b} 长度不一致: {len(a)} != {len(b)}")


def _quantile(sorted_vals: list[float], p: float) -> float:
    """线性插值分位数, p in [0, 1]; 调用方保证非空。"""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = p * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[int(pos)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def describe(values: Iterable) -> dict:
    """数值序列描述统计: count/mean/median/std/min/max/q1/q3。

    空序列 (或全为缺失) 时 count=0, 其余为 None; 单值时 std=0.0。
    """
    vals = sorted(_clean(values))
    if not vals:
        return {"count": 0, "mean": None, "median": None, "std": None,
                "min": None, "max": None, "q1": None, "q3": None}
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n  # 总体方差
    return {
        "count": n,
        "mean": mean,
        "median": _quantile(vals, 0.5),
        "std": math.sqrt(var),
        "min": vals[0],
        "max": vals[-1],
        "q1": _quantile(vals, 0.25),
        "q3": _quantile(vals, 0.75),
    }


def _change(cur, prev) -> float | None:
    """(cur-prev)/|prev|; 任一缺失或 prev 为 0 时 None。"""
    c, p = _num(cur), _num(prev)
    if c is None or p is None or p == 0:
        return None
    return (c - p) / abs(p)


def growth(values: Sequence) -> list[float | None]:
    """环比列表, 与输入等长对齐: 首项 None, 其余为相对上一期的变化率。

    上一期为 0/缺失或本期缺失时该项为 None (不跨期回找)。
    """
    if not values:
        return []
    return [None] + [_change(values[i], values[i - 1])
                     for i in range(1, len(values))]


def yoy(months: Sequence, values: Sequence) -> list[float | None]:
    """同比列表 (12 期), 与输入等长对齐。

    months 为 'YYYY-MM' (或 'YYYY-MM-DD') 时按月份标签找上一年同月,
    中间缺月也不会错位; 标签无法解析时退回按位置往前 12 期。
    找不到对照期、对照期为 0/缺失或本期缺失时该项为 None。
    """
    _paired(months, values, "months", "values")
    by_month: dict[tuple[int, int], object] = {}
    parsed: list[tuple[int, int] | None] = []
    for m, v in zip(months, values):
        match = _MONTH_RE.match(str(m).strip()) if m is not None else None
        key = (int(match.group(1)), int(match.group(2))) if match else None
        if key is not None and not 1 <= key[1] <= 12:
            key = None
        parsed.append(key)
        if key is not None:
            by_month[key] = v
    out: list[float | None] = []
    for i, key in enumerate(parsed):
        if key is not None:
            prev = by_month.get((key[0] - 1, key[1]))
            out.append(_change(values[i], prev) if prev is not None else None)
        elif i >= 12:
            out.append(_change(values[i], values[i - 12]))
        else:
            out.append(None)
    return out


def trend(values: Sequence) -> dict:
    """最小二乘线性回归趋势: x 为期序 (0, 1, 2, ...), 缺失期保留其位置。

    返回 slope (每期变化量) / intercept / r2 / direction
    ('up'|'down'|'flat'|'unknown') / direction_zh / n (有效点数)。
    有效点 < 2 时 slope 与 r2 为 None, direction 为 'unknown';
    序列恒定时 slope=0、r2=1.0 (拟合完美)。
    """
    points = [(i, f) for i, v in enumerate(values) if (f := _num(v)) is not None]
    n = len(points)
    if n < 2:
        return {"slope": None, "intercept": points[0][1] if points else None,
                "r2": None, "direction": "unknown", "direction_zh": "未知",
                "n": n}
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for _, y in points)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    r2 = 1.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
    if abs(slope) <= 1e-12:
        direction, direction_zh = "flat", "平稳"
    elif slope > 0:
        direction, direction_zh = "up", "上升"
    else:
        direction, direction_zh = "down", "下降"
    return {"slope": slope, "intercept": intercept, "r2": r2,
            "direction": direction, "direction_zh": direction_zh, "n": n}


def anomalies(labels: Sequence, values: Sequence,
              threshold: float = 3.5) -> list[dict]:
    """MAD 修正 z 分数异常检测: z = 0.6745 * (x - median) / MAD。

    |z| > threshold 判为异常 (Iglewicz-Hoaglin 建议阈值 3.5)。
    MAD 为 0 时 (过半数值相同) 任何偏离中位数的点都判异常,
    其 modified_z 为 None (真实值无穷大, 不利于 JSON 序列化)。
    返回按 |z| 降序 (MAD=0 的偏离点在前) 的
    [{label, value, modified_z, z_score, median, mad}], 无异常返回 []。
    """
    _paired(labels, values, "labels", "values")
    pairs = [(lab, f) for lab, v in zip(labels, values)
             if (f := _num(v)) is not None]
    if len(pairs) < 3:
        return []
    vals = sorted(v for _, v in pairs)
    median = _quantile(vals, 0.5)
    mad = _quantile(sorted(abs(v - median) for v in vals), 0.5)
    out = []
    for lab, v in pairs:
        if mad == 0:
            if v == median:
                continue
            z = None
        else:
            z = 0.6745 * (v - median) / mad
            if abs(z) <= threshold:
                continue
        out.append({"label": lab, "value": v, "modified_z": z,
                    "z_score": z, "median": median, "mad": mad})
    out.sort(key=lambda d: (d["modified_z"] is not None,
                            -abs(d["modified_z"]) if d["modified_z"] is not None else 0.0))
    return out


def correlation(xs: Sequence, ys: Sequence) -> float | None:
    """Pearson 相关系数, 成对跳过缺失; 有效对 < 2 或任一序列方差为 0 时 None。"""
    _paired(xs, ys, "xs", "ys")
    pairs = [(a, b) for x, y in zip(xs, ys)
             if (a := _num(x)) is not None and (b := _num(y)) is not None]
    if len(pairs) < 2:
        return None
    n = len(pairs)
    mean_x = sum(a for a, _ in pairs) / n
    mean_y = sum(b for _, b in pairs) / n
    sxx = sum((a - mean_x) ** 2 for a, _ in pairs)
    syy = sum((b - mean_y) ** 2 for _, b in pairs)
    if sxx == 0 or syy == 0:
        return None
    r = sum((a - mean_x) * (b - mean_y) for a, b in pairs) / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def ranking(labels: Sequence, values: Sequence) -> list[dict]:
    """类别排名与份额累计: 同标签先聚合求和, 再按值降序 (并列按标签序, 确定性)。

    每项 {rank, label, value, share, cumulative_share}, share 为占合计
    的小数份额; 合计 <= 0 时 share/cumulative_share 为 None。
    缺失值的行跳过; 标签转 str (None 标签记为 '(空)')。
    """
    _paired(labels, values, "labels", "values")
    totals: dict[str, float] = {}
    for lab, v in zip(labels, values):
        f = _num(v)
        if f is None:
            continue
        key = "(空)" if lab is None else str(lab)
        totals[key] = totals.get(key, 0.0) + f
    ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    total = sum(totals.values())
    out, cumulative = [], 0.0
    for i, (lab, v) in enumerate(ordered, start=1):
        if total > 0:
            share = v / total
            cumulative += share
        else:
            share, cumulative = None, None
        out.append({"rank": i, "label": lab, "value": v, "share": share,
                    "cumulative_share": cumulative})
    return out


def _is_month(v) -> bool:
    if not isinstance(v, str):
        return False
    m = _MONTH_RE.match(v.strip())
    return bool(m) and 1 <= int(m.group(2)) <= 12


def analyze_result(columns: Sequence[str], rows: Sequence[Sequence]) -> dict:
    """汇总一份查询结果 (columns + rows) 的确定性分析。

    返回:
    - row_count / columns
    - numeric: {数值列名: describe(...)} (列内非空值全为数值才算数值列)
    - time_series: 存在月份列 (YYYY-MM) 与数值列时为
      {month_column, value_column, months, values, trend,
       growth: [{month, value, growth}], yoy: [{month, value, yoy}],
       anomalies: [...]}, 按月份升序; 否则 None。
      顶层 trend/growth/yoy/anomalies 与 time_series 内同名项镜像
      (无月份序列时分别为 None/[]/[]/[])。
    - ranking: 首个非月份类别列对首个数值列的 ranking() 列表,
      ranking_columns 说明所用列; 无类别列时 ranking=[]、ranking_columns=None。
    - correlations: 数值列两两 Pearson, 键为 "列A__列B", 无法计算时为 None。
    """
    cols = [str(c) for c in columns]
    data = [list(r) for r in rows]
    result: dict = {
        "row_count": len(data),
        "columns": cols,
        "numeric": {},
        "time_series": None,
        "trend": None,
        "growth": [],
        "yoy": [],
        "anomalies": [],
        "ranking": [],
        "ranking_columns": None,
        "correlations": {},
    }
    if not data or not cols:
        return result

    def column(i: int) -> list:
        return [r[i] if i < len(r) else None for r in data]

    numeric_idx: list[int] = []
    for i, name in enumerate(cols):
        vals = column(i)
        non_null = [v for v in vals if v is not None]
        if non_null and all(_num(v) is not None for v in non_null):
            numeric_idx.append(i)
            result["numeric"][name] = describe(vals)

    for a_pos, i in enumerate(numeric_idx):
        for j in numeric_idx[a_pos + 1:]:
            result["correlations"][f"{cols[i]}__{cols[j]}"] = correlation(
                column(i), column(j))

    month_idx = next(
        (i for i in range(len(cols))
         if (vals := [v for v in column(i) if v is not None])
         and all(_is_month(v) for v in vals)),
        None)
    value_idx = numeric_idx[0] if numeric_idx else None

    if month_idx is not None and value_idx is not None:
        pairs = sorted(
            ((str(r[month_idx])[:7], _num(r[value_idx]) if value_idx < len(r) else None)
             for r in data if month_idx < len(r) and r[month_idx] is not None),
            key=lambda p: p[0])
        months = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        growth_list = growth(values)
        yoy_list = yoy(months, values)
        ts = {
            "month_column": cols[month_idx],
            "value_column": cols[value_idx],
            "months": months,
            "values": values,
            "trend": trend(values),
            "growth": [{"month": m, "value": v, "growth": g}
                       for m, v, g in zip(months, values, growth_list)],
            "yoy": [{"month": m, "value": v, "yoy": y}
                    for m, v, y in zip(months, values, yoy_list)],
            "anomalies": anomalies(months, values),
        }
        result["time_series"] = ts
        result["trend"] = ts["trend"]
        result["growth"] = ts["growth"]
        result["yoy"] = ts["yoy"]
        result["anomalies"] = ts["anomalies"]

    category_idx = next(
        (i for i in range(len(cols))
         if i != month_idx and i not in numeric_idx
         and any(v is not None for v in column(i))),
        None)
    if category_idx is not None and value_idx is not None:
        result["ranking"] = ranking(column(category_idx), column(value_idx))
        result["ranking_columns"] = {
            "label_column": cols[category_idx],
            "value_column": cols[value_idx],
        }
    return result
