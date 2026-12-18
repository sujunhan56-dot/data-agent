import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.analytics import (analyze_result, anomalies, correlation, describe,
                           growth, ranking, trend, yoy)


# ---------- describe ----------
def test_describe_basic():
    d = describe([1, 2, 3, 4])
    assert d["count"] == 4
    assert d["mean"] == pytest.approx(2.5)
    assert d["median"] == pytest.approx(2.5)
    assert d["std"] == pytest.approx(math.sqrt(1.25))  # 总体标准差
    assert d["min"] == 1 and d["max"] == 4
    assert d["q1"] == pytest.approx(1.75) and d["q3"] == pytest.approx(3.25)


def test_describe_empty_and_missing():
    empty = describe([])
    assert empty["count"] == 0
    assert all(empty[k] is None for k in
               ("mean", "median", "std", "min", "max", "q1", "q3"))
    assert describe([None, None])["count"] == 0
    # None / bool / NaN / inf / 字符串都视为缺失
    d = describe([None, True, float("nan"), float("inf"), "3", 10])
    assert d["count"] == 1 and d["mean"] == 10 and d["std"] == 0.0


def test_describe_single_and_unsorted():
    d = describe([5])
    assert d["median"] == d["q1"] == d["q3"] == 5 and d["std"] == 0.0
    assert describe([3, 1, 2])["median"] == 2


# ---------- growth / yoy ----------
def test_growth():
    assert growth([100, 110, 99]) == [None, pytest.approx(0.1),
                                       pytest.approx(-0.1)]
    assert growth([]) == [] and growth([7]) == [None]


def test_growth_zero_and_missing_prev():
    # 上期 0 或缺失、本期缺失 -> None; 负基数用绝对值
    assert growth([0, 50, None, 60]) == [None, None, None, None]
    assert growth([-100, -50]) == [None, pytest.approx(0.5)]


def test_yoy_by_month_label_with_gap():
    months = ["2010-01", "2010-03", "2011-01", "2011-03"]
    assert yoy(months, [100, 200, 150, 100]) == [
        None, None, pytest.approx(0.5), pytest.approx(-0.5)]


def test_yoy_positional_fallback_and_zero_base():
    labels = [f"p{i}" for i in range(14)]
    out = yoy(labels, [100] * 12 + [120, 0])
    assert out[:12] == [None] * 12
    assert out[12] == pytest.approx(0.2) and out[13] == pytest.approx(-1.0)
    months = ["2010-01", "2011-01"]
    assert yoy(months, [0, 100]) == [None, None]  # 对照期为 0
    with pytest.raises(ValueError):
        yoy(["2011-01"], [1, 2])


# ---------- trend ----------
def test_trend_perfect_line():
    t = trend([1, 3, 5, 7])
    assert t["slope"] == pytest.approx(2.0)
    assert t["intercept"] == pytest.approx(1.0)
    assert t["r2"] == pytest.approx(1.0)
    assert t["direction"] == "up" and t["direction_zh"] == "上升"
    assert t["n"] == 4


def test_trend_down_flat_and_noisy():
    assert trend([10, 8, 6])["direction"] == "down"
    flat = trend([5, 5, 5])
    assert flat["slope"] == 0 and flat["direction"] == "flat"
    assert flat["r2"] == 1.0
    noisy = trend([1, 2, 2, 3, 5])
    assert noisy["slope"] > 0 and 0 < noisy["r2"] < 1


def test_trend_missing_keeps_positions():
    # 缺失期保留期序: 点在 x=1 与 x=3, 斜率 (6-2)/(3-1)=2
    t = trend([None, 2, None, 6])
    assert t["slope"] == pytest.approx(2.0) and t["n"] == 2
    assert trend([])["direction"] == "unknown"
    assert trend([None, 3])["slope"] is None
    assert trend([3])["intercept"] == 3


# ---------- anomalies ----------
def test_anomalies_mad():
    labels = list("abcdefghij")
    out = anomalies(labels, [10, 11, 10, 12, 11, 10, 11, 12, 10, 100])
    assert len(out) == 1
    assert out[0]["label"] == "j" and out[0]["value"] == 100
    assert out[0]["modified_z"] > 3.5
    assert out[0]["median"] == 11 and out[0]["mad"] == 1


def test_anomalies_none_and_threshold():
    assert anomalies(list("abcde"), [10, 11, 12, 11, 10]) == []
    labels = list("abcdefghij")
    values = [10, 11, 10, 12, 11, 10, 11, 12, 10, 100]
    assert anomalies(labels, values, threshold=1000) == []
    assert anomalies(["a", "b"], [1, 1000]) == []  # 点太少不判定


def test_anomalies_zero_mad():
    out = anomalies(list("abcdef"), [5, 5, 5, 5, 5, 9])
    assert len(out) == 1 and out[0]["label"] == "f"
    assert out[0]["modified_z"] is None and out[0]["mad"] == 0
    with pytest.raises(ValueError):
        anomalies(["a"], [1, 2])


# ---------- correlation ----------
def test_correlation():
    assert correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert correlation([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert correlation([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_correlation_undefined():
    assert correlation([1, 1, 1], [1, 2, 3]) is None  # 方差为 0
    assert correlation([1], [2]) is None
    assert correlation([None, None], [1, 2]) is None
    # 成对跳过缺失
    assert correlation([1, None, 3], [2, 99, 6]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        correlation([1, 2], [1])


# ---------- ranking ----------
def test_ranking_share_and_cumulative():
    out = ranking(["UK", "FR", "UK", "DE"], [50, 30, 40, None])
    assert [r["label"] for r in out] == ["UK", "FR"]  # 同标签聚合, 缺失跳过
    assert out[0]["rank"] == 1 and out[0]["value"] == 90
    assert out[0]["share"] == pytest.approx(0.75)
    assert out[0]["cumulative_share"] == pytest.approx(0.75)
    assert out[1]["cumulative_share"] == pytest.approx(1.0)


def test_ranking_ties_deterministic_and_nonpositive_total():
    out = ranking(["b", "a", "c"], [10, 10, 5])
    assert [r["label"] for r in out] == ["a", "b", "c"]
    neg = ranking(["a", "b"], [-5, -1])
    assert neg[0]["label"] == "b"
    assert neg[0]["share"] is None and neg[0]["cumulative_share"] is None
    assert ranking([], []) == []
    assert ranking([None], [3])[0]["label"] == "(空)"


# ---------- analyze_result ----------
def test_analyze_month_series():
    out = analyze_result(
        ["month", "revenue"],
        [["2011-02", 110], ["2011-01", 100], ["2011-03", 121]])
    assert out["row_count"] == 3
    assert out["numeric"]["revenue"]["count"] == 3
    ts = out["time_series"]
    assert ts["months"] == ["2011-01", "2011-02", "2011-03"]  # 按月升序
    assert ts["trend"]["direction"] == "up"
    assert [g["growth"] for g in ts["growth"]] == [
        None, pytest.approx(0.1), pytest.approx(0.1)]
    assert all(y["yoy"] is None for y in ts["yoy"])
    assert out["trend"] is ts["trend"] and out["anomalies"] == []
    assert out["ranking"] == [] and out["ranking_columns"] is None


def test_analyze_month_series_yoy_and_anomaly():
    months = [f"2010-{m:02d}" for m in range(1, 13)] + ["2011-01"]
    values = [100] * 12 + [1000]
    out = analyze_result(["month", "revenue"],
                         [[m, v] for m, v in zip(months, values)])
    assert out["yoy"][-1]["yoy"] == pytest.approx(9.0)
    assert [a["label"] for a in out["anomalies"]] == ["2011-01"]


def test_analyze_category_ranking():
    out = analyze_result(["country", "revenue"],
                         [["United Kingdom", 90], ["France", 10]])
    assert out["time_series"] is None and out["trend"] is None
    assert out["ranking_columns"] == {"label_column": "country",
                                       "value_column": "revenue"}
    assert out["ranking"][0]["label"] == "United Kingdom"
    assert out["ranking"][0]["share"] == pytest.approx(0.9)
    assert out["ranking"][1]["cumulative_share"] == pytest.approx(1.0)


def test_analyze_multiple_numeric_and_correlation():
    out = analyze_result(["country", "revenue", "orders"],
                         [["UK", 100, 10], ["FR", 50, 5], ["DE", 20, 2]])
    assert set(out["numeric"]) == {"revenue", "orders"}
    assert out["correlations"]["revenue__orders"] == pytest.approx(1.0)


def test_analyze_empty_and_mixed_types():
    out = analyze_result(["month", "revenue"], [])
    assert out["row_count"] == 0 and out["numeric"] == {}
    assert out["time_series"] is None and out["ranking"] == []
    # 混合类型列不算数值列; 单值结果只有描述
    out = analyze_result(["note", "revenue"], [["x", 5], [7, None]])
    assert set(out["numeric"]) == {"revenue"}
    assert out["numeric"]["revenue"]["count"] == 1
    assert analyze_result([], [])["row_count"] == 0
