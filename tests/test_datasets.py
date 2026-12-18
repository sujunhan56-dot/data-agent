import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import datasets
from app.datasets import DatasetError, DatasetStore

CHINESE_CSV = (
    "城市,销售额,数量,备注\n"
    '南宁,100.5,2,"含,逗号"\n'
    "南宁,200.5,3,\n"
    "柳州,50,1,普通\n"
    "柳州,,4,普通\n"
)


@pytest.fixture
def store():
    return DatasetStore()


@pytest.fixture
def chinese(store):
    return store.add("销售数据", CHINESE_CSV)


# ---------- add / meta / list / get ----------
def test_add_chinese_csv_meta(store, chinese):
    assert chinese["name"] == "销售数据"
    assert chinese["id"]
    assert chinese["row_count"] == 4
    assert chinese["column_count"] == 4
    cols = {c["name"]: c for c in chinese["columns"]}
    assert cols["城市"] == {"name": "城市", "type": "text",
                            "missing": 0, "distinct": 2}
    assert cols["销售额"]["type"] == "float"  # 100.5/200.5/50 混合
    assert cols["销售额"]["missing"] == 1
    assert cols["销售额"]["distinct"] == 3
    assert cols["数量"]["type"] == "int"
    assert cols["备注"]["missing"] == 1
    assert cols["备注"]["distinct"] == 2  # distinct 不数空值


def test_bom_and_quoted_comma_and_preview(store):
    meta = store.add("bom", "\ufeff城市,备注\n南宁,\"a,b\"\n")
    detail = store.get(meta["id"])
    assert [c["name"] for c in detail["columns"]] == ["城市", "备注"]
    assert detail["preview"] == [{"城市": "南宁", "备注": "a,b"}]


def test_quoted_newline_and_crlf(store):
    meta = store.add("q", 'a,b\r\n"x\ny",2\r\n')
    assert store.get(meta["id"])["preview"] == [{"a": "x\ny", "b": 2}]


def test_list_insertion_order_and_empty(store):
    assert store.list() == []
    first = store.add("一", "a\n1\n")
    second = store.add("二", "a\n2\n")
    assert [m["id"] for m in store.list()] == [first["id"], second["id"]]
    assert [m["name"] for m in store.list()] == ["一", "二"]


def test_get_unknown_and_preview_capped_at_20(store):
    assert store.get("不存在") is None
    assert store.get(None) is None
    assert store.get(["unhashable"]) is None
    csv_text = "n\n" + "\n".join(str(i) for i in range(30)) + "\n"
    meta = store.add("三十行", csv_text)
    detail = store.get(meta["id"])
    assert detail["row_count"] == 30
    assert len(detail["preview"]) == 20
    assert detail["preview"][0] == {"n": 0}
    assert detail["preview"][-1] == {"n": 19}
    # meta 字段在 get 中齐全
    for key in ("id", "name", "row_count", "column_count", "columns"):
        assert detail[key] == meta[key]


def test_returned_dicts_are_copies(store, chinese):
    chinese["columns"][0]["name"] = "篡改"
    detail = store.get(chinese["id"])
    detail["preview"][0]["城市"] = "篡改"
    detail["profile"]["城市"]["top_values"].clear()
    fresh = store.get(chinese["id"])
    assert fresh["columns"][0]["name"] == "城市"
    assert fresh["preview"][0]["城市"] == "南宁"
    assert fresh["profile"]["城市"]["top_values"]


def test_header_only_csv(store):
    meta = store.add("只有表头", "a,b\n")
    assert meta["row_count"] == 0
    assert [c["type"] for c in meta["columns"]] == ["text", "text"]
    detail = store.get(meta["id"])
    assert detail["preview"] == []
    assert detail["profile"]["a"]["count"] == 0
    assert detail["profile"]["a"]["top_values"] == []
    result = store.aggregate(meta["id"], "a", None, "count")
    assert result == {"columns": ["a", "count"], "rows": [],
                      "row_count": 0}


def test_duplicate_and_empty_headers(store):
    meta = store.add("表头", "a,,a,a_2,\n1,2,3,4,5\n")
    names = [c["name"] for c in meta["columns"]]
    assert names == ["a", "column_2", "a_2", "a_2_2", "column_5"]
    assert len(set(names)) == 5
    # 去重后的列名可用于聚合
    result = store.aggregate(meta["id"], "a_2", None, "count")
    assert result["rows"] == [{"a_2": 3, "count": 1}]


def test_blank_lines_skipped_and_short_rows_padded(store):
    meta = store.add(" ragged ", "a,b,c\n1,2\n\n3,4,5\n\n")
    assert meta["name"] == "ragged"
    assert meta["row_count"] == 2
    assert store.get(meta["id"])["preview"] == [
        {"a": 1, "b": 2, "c": None},
        {"a": 3, "b": 4, "c": 5},
    ]


def test_whitespace_stripped_and_empty_is_none(store):
    meta = store.add("ws", " a , b \n 1 ,  \n")
    assert store.get(meta["id"])["preview"] == [{"a": 1, "b": None}]


# ---------- 类型推断 ----------
@pytest.mark.parametrize("values,expected_type,expected", [
    (["1", "-2", "+3", "0"], "int", [1, -2, 3, 0]),
    (["1.5", "2", "-0.25"], "float", [1.5, 2.0, -0.25]),
    (["1e3", "2.5E-2", ".5", "1."], "float", [1000.0, 0.025, 0.5, 1.0]),
    (["1", "abc"], "text", ["1", "abc"]),
    (["nan", "1.0"], "text", ["nan", "1.0"]),
    (["inf", "1.0"], "text", ["inf", "1.0"]),
    (["1e999", "1.0"], "text", ["1e999", "1.0"]),   # 溢出 inf 按文本
    (["2026-12-18", "2026-12-19"], "text",
     ["2026-12-18", "2026-12-19"]),
    (["true", "false"], "text", ["true", "false"]),
    (["1_000", "2_000"], "text", ["1_000", "2_000"]),
    (["", ""], "text", [None, None]),               # 全空列
])
def test_type_inference(store, values, expected_type, expected):
    # 全空行会被跳过, 用第二列占位保证空值行存在
    csv_text = "v,w\n" + "\n".join(f"{v},x" for v in values) + "\n"
    meta = store.add("类型", csv_text)
    assert meta["columns"][0]["type"] == expected_type
    preview = store.get(meta["id"])["preview"]
    assert [row["v"] for row in preview] == expected


# ---------- profile ----------
def test_numeric_profile_correct(store):
    meta = store.add("数值", "x\n1\n2\n3\n4\n\n")  # 末尾空行跳过
    profile = store.get(meta["id"])["profile"]["x"]
    assert profile["type"] == "int"
    assert profile["count"] == 4
    assert profile["missing"] == 0
    assert profile["mean"] == pytest.approx(2.5)
    assert profile["min"] == 1 and profile["max"] == 4
    assert profile["median"] == pytest.approx(2.5)
    assert profile["std"] == pytest.approx(math.sqrt(1.25))  # 总体标准差


def test_numeric_profile_with_missing_and_single(store, chinese):
    profile = store.get(chinese["id"])["profile"]["销售额"]
    assert profile["count"] == 3 and profile["missing"] == 1
    assert profile["mean"] == pytest.approx((100.5 + 200.5 + 50) / 3)
    assert profile["median"] == pytest.approx(100.5)
    assert profile["min"] == 50.0 and profile["max"] == 200.5

    single = store.add("单值", "x\n7\n")
    p = store.get(single["id"])["profile"]["x"]
    assert p["std"] == 0.0 and p["median"] == 7 and p["mean"] == 7.0


def test_text_profile_top_values(store):
    rows = ["b"] * 3 + ["a"] * 3 + ["c"] + [""]
    csv_text = "t,w\n" + "\n".join(f"{v},x" for v in rows) + "\n"
    meta = store.add("文本", csv_text)
    profile = store.get(meta["id"])["profile"]["t"]
    assert profile["count"] == 7 and profile["missing"] == 1
    # 次数降序, 并列按值升序
    assert profile["top_values"] == [
        {"value": "a", "count": 3},
        {"value": "b", "count": 3},
        {"value": "c", "count": 1},
    ]


def test_top_values_capped_at_10(store):
    csv_text = "t\n" + "\n".join(f"v{i:02d}" for i in range(15)) + "\n"
    meta = store.add("多值", csv_text)
    top = store.get(meta["id"])["profile"]["t"]["top_values"]
    assert len(top) == 10
    assert top[0] == {"value": "v00", "count": 1}


# ---------- aggregate ----------
def test_aggregate_sum_avg_min_max_count(store, chinese):
    ds = chinese["id"]
    result = store.aggregate(ds, "城市", "销售额", "sum")
    assert result["columns"] == ["城市", "sum_销售额"]
    assert result["row_count"] == 2
    assert result["rows"] == [
        {"城市": "南宁", "sum_销售额": pytest.approx(301.0)},
        {"城市": "柳州", "sum_销售额": pytest.approx(50.0)},
    ]
    avg = store.aggregate(ds, "城市", "数量", "avg")
    # 并列 2.5 时按组键升序: 南宁在柳州前
    assert avg["rows"][0] == {"城市": "南宁", "avg_数量": pytest.approx(2.5)}
    assert avg["rows"][1] == {"城市": "柳州", "avg_数量": pytest.approx(2.5)}
    assert store.aggregate(ds, "城市", "数量", "min")["rows"] == [
        {"城市": "南宁", "min_数量": 2},
        {"城市": "柳州", "min_数量": 1},
    ]
    assert store.aggregate(ds, "城市", "数量", "max")["rows"] == [
        {"城市": "柳州", "max_数量": 4},
        {"城市": "南宁", "max_数量": 3},
    ]
    count = store.aggregate(ds, "城市", None, "count")
    assert count["columns"] == ["城市", "count"]
    assert {r["城市"]: r["count"] for r in count["rows"]} == {
        "南宁": 2, "柳州": 2}


def test_aggregate_int_sum_stays_int_and_agg_case_insensitive(
        store, chinese):
    result = store.aggregate(chinese["id"], "城市", "数量", " SUM ")
    values = {r["城市"]: r["sum_数量"] for r in result["rows"]}
    assert values == {"南宁": 5, "柳州": 5}
    assert all(isinstance(v, int) for v in values.values())


def test_aggregate_count_with_metric_counts_non_null(store, chinese):
    # 柳州销售额一行空值: count(销售额)=1 而非行数 2; 文本列也可 count
    result = store.aggregate(chinese["id"], "城市", "销售额", "count")
    assert {r["城市"]: r["count_销售额"] for r in result["rows"]} == {
        "南宁": 2, "柳州": 1}
    text_count = store.aggregate(chinese["id"], "城市", "备注", "count")
    assert {r["城市"]: r["count_备注"]
            for r in text_count["rows"]} == {"南宁": 1, "柳州": 2}


def test_aggregate_null_group_and_all_null_metric(store):
    meta = store.add("空组", "g,v\n,1\na,\na,\nb,5\n")
    result = store.aggregate(meta["id"], "g", "v", "sum")
    assert result["rows"] == [
        {"g": "b", "sum_v": 5},
        {"g": None, "sum_v": 1},
        {"g": "a", "sum_v": None},   # 全空组 sum 为 None, 排最后
    ]
    counted = store.aggregate(meta["id"], "g", "v", "count")
    assert {r["g"]: r["count_v"] for r in counted["rows"]} == {
        None: 1, "a": 0, "b": 1}


def test_aggregate_limit_truncates_to_largest(store):
    csv_text = "g,v\n" + "\n".join(f"g{i},{i}" for i in range(10)) + "\n"
    meta = store.add("限行", csv_text)
    result = store.aggregate(meta["id"], "g", "v", "sum", limit=3)
    assert result["row_count"] == 3
    assert [r["sum_v"] for r in result["rows"]] == [9, 8, 7]
    assert store.aggregate(meta["id"], "g", "v", "sum",
                           limit=100)["row_count"] == 10
    assert store.aggregate(meta["id"], "g", "v", "sum",
                           limit=1)["row_count"] == 1


@pytest.mark.parametrize("bad_limit", [0, 101, -1, 1.5, "20", True, None])
def test_aggregate_limit_validation(store, chinese, bad_limit):
    with pytest.raises(DatasetError):
        store.aggregate(chinese["id"], "城市", None, "count",
                        limit=bad_limit)


def test_aggregate_unknown_dataset(store):
    with pytest.raises(DatasetError):
        store.aggregate("不存在", "城市", None, "count")
    with pytest.raises(DatasetError):
        store.aggregate(None, "城市", None, "count")


@pytest.mark.parametrize("agg", ["median", "count; DROP TABLE x",
                                 "", None, 123, "sum(v)"])
def test_aggregate_agg_whitelist(store, chinese, agg):
    with pytest.raises(DatasetError):
        store.aggregate(chinese["id"], "城市", "数量", agg)


def test_aggregate_metric_required_and_numeric(store, chinese):
    with pytest.raises(DatasetError):  # sum 无 metric
        store.aggregate(chinese["id"], "城市", None, "sum")
    with pytest.raises(DatasetError):  # 文本列做 sum
        store.aggregate(chinese["id"], "城市", "备注", "sum")
    with pytest.raises(DatasetError):  # 文本列做 min 同样拒绝
        store.aggregate(chinese["id"], "城市", "城市", "min")


# ---------- 注入防护 ----------
@pytest.mark.parametrize("evil", [
    "城市; DROP TABLE datasets",
    '城市" OR "1"="1',
    "城市 UNION SELECT * FROM datasets",
    "(CASE WHEN 1 THEN 城市 END)",
    "不存在的列",
    "",
    None,
    42,
])
def test_aggregate_group_by_injection_rejected(store, chinese, evil):
    with pytest.raises(DatasetError):
        store.aggregate(chinese["id"], evil, None, "count")


@pytest.mark.parametrize("evil", [
    "数量; DELETE FROM datasets",
    "数量) FROM datasets; --",
    "不存在的列",
    42,
])
def test_aggregate_metric_injection_rejected(store, chinese, evil):
    with pytest.raises(DatasetError):
        store.aggregate(chinese["id"], "城市", evil, "sum")


def test_weird_but_real_column_name_works(store):
    # 列名本身含引号/分号是合法列, 白名单查表下照常可用且无注入面
    meta = store.add("怪列名", '"a""; DROP TABLE x",v\n甲,1\n甲,2\n')
    weird = meta["columns"][0]["name"]
    assert weird == 'a"; DROP TABLE x'
    result = store.aggregate(meta["id"], weird, "v", "sum")
    assert result["rows"] == [{weird: "甲", "sum_v": 3}]


# ---------- 删除 ----------
def test_delete(store, chinese):
    assert store.delete(chinese["id"]) is True
    assert store.get(chinese["id"]) is None
    assert store.list() == []
    assert store.delete(chinese["id"]) is False  # 重复删除
    assert store.delete("不存在") is False
    assert store.delete(None) is False
    with pytest.raises(DatasetError):  # 删除后不可聚合
        store.aggregate(chinese["id"], "城市", None, "count")


def test_delete_frees_capacity(store):
    ids = [store.add(f"d{i}", "a\n1\n")["id"] for i in range(20)]
    with pytest.raises(DatasetError):
        store.add("超额", "a\n1\n")
    assert store.delete(ids[0]) is True
    store.add("补位", "a\n1\n")  # 不再报错
    assert len(store.list()) == 20


# ---------- 限制 ----------
def test_limit_text_chars(store):
    with pytest.raises(DatasetError):
        store.add("太大", "a\n" + "x" * datasets.MAX_TEXT_CHARS)


def test_limit_rows(store):
    csv_text = "a\n" + "1\n" * (datasets.MAX_ROWS + 1)
    with pytest.raises(DatasetError):
        store.add("太多行", csv_text)
    ok = store.add("刚好", "a\n" + "1\n" * datasets.MAX_ROWS)
    assert ok["row_count"] == datasets.MAX_ROWS


def test_limit_columns(store):
    header = ",".join(f"c{i}" for i in range(datasets.MAX_COLUMNS + 1))
    with pytest.raises(DatasetError):
        store.add("太多列", header + "\n")
    header = ",".join(f"c{i}" for i in range(datasets.MAX_COLUMNS))
    assert store.add("刚好", header + "\n")["column_count"] == 50


def test_limit_cell_chars(store):
    with pytest.raises(DatasetError):
        store.add("大单元格", "a\n" + "x" * (datasets.MAX_CELL_CHARS + 1))
    with pytest.raises(DatasetError):  # 表头单元格同样受限
        store.add("大表头", "x" * (datasets.MAX_CELL_CHARS + 1) + "\n1\n")
    ok = store.add("刚好", "a\n" + "x" * datasets.MAX_CELL_CHARS + "\n")
    assert ok["row_count"] == 1


def test_limit_dataset_count(store):
    for i in range(datasets.MAX_DATASETS):
        store.add(f"d{i}", "a\n1\n")
    with pytest.raises(DatasetError):
        store.add("第二十一个", "a\n1\n")


# ---------- 空 / 畸形 CSV 与参数 ----------
@pytest.mark.parametrize("bad", ["", "   ", "\n\n\n", "\ufeff", None,
                                 123, b"a,b\n1,2\n"])
def test_empty_or_non_string_csv_rejected(store, bad):
    with pytest.raises(DatasetError):
        store.add("坏", bad)


@pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
def test_bad_name_rejected(store, bad_name):
    with pytest.raises(DatasetError):
        store.add(bad_name, "a\n1\n")


def test_malformed_unclosed_quote(store):
    with pytest.raises(DatasetError):
        store.add("畸形", 'a,b\n"未闭合,2\n')


def test_malformed_extra_cells(store):
    with pytest.raises(DatasetError):
        store.add("畸形", "a,b\n1,2,3\n")


def test_failed_add_does_not_consume_capacity(store):
    with pytest.raises(DatasetError):
        store.add("坏", "")
    assert store.list() == []


def test_dataset_error_is_value_error():
    assert issubclass(DatasetError, ValueError)


# ---------- 线程安全冒烟 ----------
def test_concurrent_adds(store):
    def add_one(i):
        return store.add(f"并发{i}", "g,v\n甲,1\n乙,2\n")["id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(add_one, range(20)))
    assert len(set(ids)) == 20
    assert len(store.list()) == 20
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda ds: store.aggregate(ds, "g", "v", "sum"), ids))
    assert all(r["row_count"] == 2 for r in results)
