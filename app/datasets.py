"""CSV 数据集模块: 上传解析、类型推断、列画像与分组聚合。

存储为纯 Python 内存结构 (dict + 不可变行元组), 不拼 SQL:
aggregate 的 group_by / metric 只能命中已有列名的白名单查表,
agg 只能命中白名单, 因此注入字符串只会查不到列而被拒绝,
不存在标识符插值/转义的攻击面; 列名本身含引号、分号等字符
时仍可作为普通列正常使用。

接口:
    DatasetError(ValueError)
    DatasetStore.add(name, csv_text) -> meta
    DatasetStore.list() -> [meta, ...]           (插入顺序)
    DatasetStore.get(dataset_id) -> meta+profile+preview | None
    DatasetStore.delete(dataset_id) -> bool
    DatasetStore.aggregate(id, group_by, metric, agg, limit=20)
        -> {"columns": [...], "rows": [dict, ...], "row_count": int}

meta = {"id", "name", "row_count", "column_count",
        "columns": [{"name", "type", "missing", "distinct"}, ...]}
profile = {列名: 画像}; 数值列含 count/mean/min/max/median/std
(std 为总体标准差, 与 app.analytics.describe 一致), 文本列含
count/top_values ([{"value", "count"}, ...], 至多 10 项)。
preview 为前 20 行 list[dict], 值已按推断类型转换, 空值为 None。

解析规则:
- 按 utf-8-sig 语义剥离首部 BOM; csv 模块解析, 支持中文表头、
  引号内逗号/换行; strict 模式下未闭合引号等畸形 CSV 报错。
- 表头与单元格 strip 首尾空白; 空表头命名为 column_<位置>,
  重复表头依次加 _2/_3 后缀去重; 空单元格为 None。
- 全空行跳过; 单元格少于表头时补 None, 多于表头视为畸形报错。
- 类型推断 (看全部非空值): 全为整数 -> int; 全为有限数值
  (含小数/科学计数法) -> float; 其余 (含 nan/inf/日期/布尔
  字面量) -> text; 全空列 -> text。distinct 只数非空值。

聚合规则:
- agg 白名单 count/sum/avg/min/max (大小写不敏感)。
- metric 为 None 仅 count 允许 (数行数); count 带 metric 时数
  该列非空值 (文本列亦可); 其余 agg 的 metric 必须是数值列。
- 空值组 (group_by 为 None) 作为一组保留; 组内 metric 全空时
  sum/avg/min/max 为 None, count 为 0。
- 结果按聚合值降序 (None 最后), 并列时按组键确定性排序,
  再按 limit (1..100) 截断; row_count 为返回行数。
  输出列名为 [group_by, "<agg>_<metric>"], count 无 metric 时
  第二列名为 "count"。

限制 (超限抛 DatasetError): 文本 <= 5_000_000 字符, 数据行
<= 50_000, 列 <= 50, 数据集 <= 20, 单单元格 <= 10_000 字符。
所有公开方法线程安全 (RLock; 解析/聚合在锁外对不可变快照进行)。
返回的 dict/list 均为新建副本, 调用方修改不影响存储。
"""
from __future__ import annotations

import csv
import io
import math
import re
import statistics
import threading
import uuid
from collections import Counter
from dataclasses import dataclass

__all__ = ["DatasetError", "DatasetStore"]

MAX_TEXT_CHARS = 5_000_000
MAX_ROWS = 50_000
MAX_COLUMNS = 50
MAX_DATASETS = 20
MAX_CELL_CHARS = 10_000
MAX_NAME_CHARS = 500
PREVIEW_ROWS = 20
TOP_VALUES_LIMIT = 10

_ALLOWED_AGGS = ("count", "sum", "avg", "min", "max")
_NUMERIC_TYPES = ("int", "float")

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


class DatasetError(ValueError):
    """CSV 解析、限制或聚合参数不合法时抛出。"""


@dataclass(frozen=True)
class _Dataset:
    id: str
    name: str
    columns: tuple[dict, ...]        # meta 中的列信息 (内部只读)
    rows: tuple[tuple, ...]          # 已按推断类型转换的值, 空值 None
    index: dict[str, int]            # 列名 -> 下标


def _classify(value: str) -> str:
    """单个非空单元格的候选类型: int / float / text。"""
    if _INT_RE.match(value):
        try:
            int(value)
        except ValueError:  # 超长数字串触发 int 转换位数上限
            return "text"
        return "int"
    if _FLOAT_RE.match(value):
        try:
            number = float(value)
        except ValueError:
            return "text"
        # 1e999 之类溢出为 inf, 按文本保留原样
        return "float" if math.isfinite(number) else "text"
    return "text"


def _infer_type(values: list[str | None]) -> str:
    kinds = {_classify(v) for v in values if v is not None}
    if not kinds:
        return "text"
    if kinds == {"int"}:
        return "int"
    if kinds <= {"int", "float"}:
        return "float"
    return "text"


def _convert(value: str | None, col_type: str):
    if value is None:
        return None
    if col_type == "int":
        return int(value)
    if col_type == "float":
        return float(value)
    return value


def _normalize_headers(raw: list[str]) -> list[str]:
    headers: list[str] = []
    used: set[str] = set()
    for position, cell in enumerate(raw, start=1):
        base = cell.strip() or f"column_{position}"
        candidate, suffix = base, 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        headers.append(candidate)
    return headers


def _parse_csv(csv_text: str) -> tuple[list[str], list[str],
                                       list[list[str | None]], list[tuple]]:
    """解析并完成类型推断/转换, 返回 (列名, 行元组列表)。"""
    if not isinstance(csv_text, str):
        raise DatasetError("csv_text 必须是字符串")
    if len(csv_text) > MAX_TEXT_CHARS:
        raise DatasetError(
            f"CSV 文本超过 {MAX_TEXT_CHARS} 字符上限")
    if csv_text.startswith("\ufeff"):  # utf-8-sig 的 BOM
        csv_text = csv_text[1:]
    if not csv_text.strip():
        raise DatasetError("CSV 为空")

    reader = csv.reader(io.StringIO(csv_text, newline=""), strict=True)
    try:
        records = [row for row in reader if row]
    except csv.Error as exc:
        raise DatasetError(f"CSV 格式错误: {exc}") from exc
    if not records:
        raise DatasetError("CSV 为空")

    raw_header, raw_rows = records[0], records[1:]
    if len(raw_header) > MAX_COLUMNS:
        raise DatasetError(f"列数超过 {MAX_COLUMNS} 上限")
    if len(raw_rows) > MAX_ROWS:
        raise DatasetError(f"数据行数超过 {MAX_ROWS} 上限")
    for row in records:
        for cell in row:
            if len(cell) > MAX_CELL_CHARS:
                raise DatasetError(
                    f"单元格超过 {MAX_CELL_CHARS} 字符上限")

    headers = _normalize_headers(raw_header)
    width = len(headers)
    columns_raw: list[list[str | None]] = [[] for _ in range(width)]
    for line_no, row in enumerate(raw_rows, start=2):
        if len(row) > width:
            raise DatasetError(
                f"第 {line_no} 行单元格数 ({len(row)}) 多于表头 ({width})")
        padded = row + [""] * (width - len(row))
        for idx, cell in enumerate(padded):
            value = cell.strip()
            columns_raw[idx].append(value or None)

    types = [_infer_type(values) for values in columns_raw]
    converted = [
        [_convert(v, types[idx]) for v in values]
        for idx, values in enumerate(columns_raw)
    ]
    rows = list(zip(*converted)) if width else []
    # 只有表头时 zip(*[[]...]) 为空, rows=[] 正确; width>=1 恒成立
    return headers, types, columns_raw, rows


def _meta(dataset: _Dataset) -> dict:
    return {
        "id": dataset.id,
        "name": dataset.name,
        "row_count": len(dataset.rows),
        "column_count": len(dataset.columns),
        "columns": [dict(col) for col in dataset.columns],
    }


def _profile(dataset: _Dataset) -> dict:
    profile: dict[str, dict] = {}
    for idx, col in enumerate(dataset.columns):
        values = [row[idx] for row in dataset.rows
                  if row[idx] is not None]
        entry: dict = {
            "type": col["type"],
            "count": len(values),
            "missing": col["missing"],
            "distinct": col["distinct"],
        }
        if col["type"] in _NUMERIC_TYPES:
            # 数值列必有非空值 (全空列推断为 text)
            entry.update({
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "median": statistics.median(values),
                "std": statistics.pstdev(values),
            })
        else:
            counts = Counter(values)
            top = sorted(counts.items(),
                         key=lambda item: (-item[1], item[0]))
            entry["top_values"] = [
                {"value": value, "count": count}
                for value, count in top[:TOP_VALUES_LIMIT]
            ]
        profile[col["name"]] = entry
    return profile


def _group_sort_key(item: tuple) -> tuple:
    """聚合值降序 (None 最后), 并列按组键升序的确定性排序键。"""
    group, value = item
    if isinstance(group, (int, float)):
        group_key = (0, float(group), "")
    elif group is None:
        group_key = (2, 0.0, "")
    else:
        group_key = (1, 0.0, str(group))
    return (value is None, -(value or 0), group_key)


class DatasetStore:
    """线程安全的内存 CSV 数据集存储。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._datasets: dict[str, _Dataset] = {}

    def add(self, name: str, csv_text: str) -> dict:
        if not isinstance(name, str) or not name.strip():
            raise DatasetError("数据集名称不能为空")
        name = name.strip()
        if len(name) > MAX_NAME_CHARS:
            raise DatasetError(
                f"数据集名称超过 {MAX_NAME_CHARS} 字符上限")
        headers, types, columns_raw, rows = _parse_csv(csv_text)
        columns = tuple(
            {
                "name": header,
                "type": types[idx],
                "missing": sum(1 for v in columns_raw[idx] if v is None),
                "distinct": len({row[idx] for row in rows
                                 if row[idx] is not None}),
            }
            for idx, header in enumerate(headers)
        )
        dataset = _Dataset(
            id=uuid.uuid4().hex,
            name=name,
            columns=columns,
            rows=tuple(rows),
            index={header: idx for idx, header in enumerate(headers)},
        )
        with self._lock:
            if len(self._datasets) >= MAX_DATASETS:
                raise DatasetError(
                    f"数据集数量超过 {MAX_DATASETS} 上限")
            self._datasets[dataset.id] = dataset
        return _meta(dataset)

    def list(self) -> list[dict]:
        with self._lock:
            datasets = list(self._datasets.values())
        return [_meta(dataset) for dataset in datasets]

    def _lookup(self, dataset_id) -> _Dataset | None:
        if not isinstance(dataset_id, str):
            return None
        with self._lock:
            return self._datasets.get(dataset_id)

    def get(self, dataset_id) -> dict | None:
        dataset = self._lookup(dataset_id)
        if dataset is None:
            return None
        names = [col["name"] for col in dataset.columns]
        result = _meta(dataset)
        result["profile"] = _profile(dataset)
        result["preview"] = [
            dict(zip(names, row))
            for row in dataset.rows[:PREVIEW_ROWS]
        ]
        return result

    def delete(self, dataset_id) -> bool:
        if not isinstance(dataset_id, str):
            return False
        with self._lock:
            return self._datasets.pop(dataset_id, None) is not None

    def aggregate(self, dataset_id, group_by: str,
                  metric: str | None, agg: str,
                  limit: int = 20) -> dict:
        dataset = self._lookup(dataset_id)
        if dataset is None:
            raise DatasetError("数据集不存在")
        if not isinstance(agg, str) or \
                agg.strip().lower() not in _ALLOWED_AGGS:
            raise DatasetError(
                f"agg 必须是 {'/'.join(_ALLOWED_AGGS)} 之一")
        agg = agg.strip().lower()
        if isinstance(limit, bool) or not isinstance(limit, int) \
                or not 1 <= limit <= 100:
            raise DatasetError("limit 必须是 1..100 的整数")

        # 列名白名单查表: 不存在的列 (含注入字符串) 直接拒绝
        if not isinstance(group_by, str) \
                or group_by.strip() not in dataset.index:
            raise DatasetError(f"group_by 列不存在: {group_by!r}")
        group_by = group_by.strip()
        group_idx = dataset.index[group_by]

        metric_idx: int | None = None
        if metric is None:
            if agg != "count":
                raise DatasetError(f"agg={agg} 必须指定 metric 列")
        else:
            if not isinstance(metric, str) \
                    or metric.strip() not in dataset.index:
                raise DatasetError(f"metric 列不存在: {metric!r}")
            metric = metric.strip()
            metric_idx = dataset.index[metric]
            if agg != "count" and \
                    dataset.columns[metric_idx]["type"] \
                    not in _NUMERIC_TYPES:
                raise DatasetError(f"metric 列不是数值列: {metric!r}")

        groups: dict[object, list] = {}
        for row in dataset.rows:
            bucket = groups.setdefault(row[group_idx], [])
            if metric_idx is None:
                bucket.append(1)  # count 数行数
            elif row[metric_idx] is not None:
                bucket.append(row[metric_idx])

        results: list[tuple] = []
        for group, values in groups.items():
            if agg == "count":
                value: float | int | None = len(values)
            elif not values:
                value = None
            elif agg == "sum":
                value = math.fsum(values) \
                    if any(isinstance(v, float) for v in values) \
                    else sum(values)
            elif agg == "avg":
                value = math.fsum(values) / len(values)
            elif agg == "min":
                value = min(values)
            else:  # max
                value = max(values)
            results.append((group, value))

        results.sort(key=_group_sort_key)
        value_column = "count" if metric is None else f"{agg}_{metric}"
        rows = [
            {group_by: group, value_column: value}
            for group, value in results[:limit]
        ]
        return {
            "columns": [group_by, value_column],
            "rows": rows,
            "row_count": len(rows),
        }
