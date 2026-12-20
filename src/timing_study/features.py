"""升降時刻的落後特徵（notebook 03_1）。

以既有的 ``lag.add_lag_features`` 對 ``t_ramp_up``、``t_ramp_down`` 產生落後值、
移動統計與同日別平均，只併進升降時刻的學習式模型；原本的特徵矩陣與其他模型都不變。

既有的 ``lag.assert_no_leakage`` 只重算 6 個原目標的落後特徵，對這些新欄位不會真正檢查，
所以這裡另寫一個擾動檢查。
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from config import timing_study as cfg
from src.features import builder, lag


def ramp_lag_columns(frame: pl.DataFrame) -> list[str]:
    """``frame`` 中由升降時刻衍生的落後特徵欄位（不含目標本身）。"""
    return [c for c in frame.columns
            if any(c.startswith(f"{t}_") for t in cfg.RAMP_TARGETS) and c not in cfg.RAMP_TARGETS]


def ramp_lag_features(daily: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """升降時刻的落後特徵，每個目標日一列。

    Args:
        daily: 含 ``t_ramp_up``、``t_ramp_down``、``price_daytype`` 的每日表。
        horizon: 預測步長 h ∈ {1, 2, 3}；``lag < h`` 的落後值會被略過。

    Returns:
        pl.DataFrame: ``date`` 與落後特徵欄位。
    """
    out = lag.add_lag_features(daily, horizon, targets=cfg.RAMP_TARGETS)
    return out.select("date", *ramp_lag_columns(out))


def with_ramp_features(features: pl.DataFrame, daily: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """在既有特徵矩陣後面接上升降時刻的落後特徵（只給升降時刻的學習式模型用）。"""
    return features.join(ramp_lag_features(daily, horizon), on="date", how="left")


def assert_no_ramp_leakage(daily: pl.DataFrame, horizon: int, probe_date: dt.date | None = None) -> dict:
    """擾動檢查：把某天的升降時刻改成極端值，目標日早於「該日 + h」的列，落後特徵都不能變。

    目標日 D 的特徵只能用起點 D − h 以前的資料；探針日 P 只能影響 D − h ≥ P 的列。

    Args:
        daily: 每日表。
        horizon: 預測步長。
        probe_date: 被擾動的日子，None 時取資料的中間一天。

    Returns:
        dict: 探針日、檢查的欄位數與列數。

    Raises:
        ValueError: 偵測到洩漏，訊息列出變動的欄位。
    """
    probe = probe_date or daily["date"].sort()[daily.height // 2]
    before = ramp_lag_features(daily, horizon)
    perturbed = daily.with_columns(
        pl.when(pl.col("date") == probe).then(pl.col(t) + 100_000).otherwise(pl.col(t)).alias(t)
        for t in cfg.RAMP_TARGETS
    )
    after = ramp_lag_features(perturbed, horizon)
    cutoff = probe + dt.timedelta(days=horizon)
    rows_before = before.filter(pl.col("date") < cutoff).sort("date")
    rows_after = after.filter(pl.col("date") < cutoff).sort("date")
    columns = ramp_lag_columns(before)
    leaked = [c for c in columns if not rows_before[c].equals(rows_after[c])]
    if leaked:
        raise ValueError(f"升降時刻落後特徵洩漏（h={horizon}，探針 {probe}）：{leaked}")
    # 反向確認擾動確實有作用：之後的列至少有一欄改變，否則這個檢查是空的。
    later_changed = any(
        not before.filter(pl.col("date") >= cutoff)[c].equals(after.filter(pl.col("date") >= cutoff)[c])
        for c in columns
    )
    if not later_changed:
        raise ValueError(f"擾動 {probe} 後沒有任何欄位改變，檢查無效")
    return {"horizon": horizon, "probe_date": probe, "n_columns": len(columns),
            "n_rows_checked": rows_before.height}


def feature_usage(model) -> pl.DataFrame:
    """一個學習式時刻模型的特徵使用次數（分裂次數與增益），依分裂次數排序。"""
    if model.booster is None:
        return pl.DataFrame({"feature": model.feature_names, "splits": [0] * len(model.feature_names),
                             "gain": [0.0] * len(model.feature_names)})
    return pl.DataFrame({
        "feature": model.feature_names,
        "splits": model.booster.feature_importance("split").tolist(),
        "gain": model.booster.feature_importance("gain").tolist(),
    }).sort("splits", descending=True)


def learned_feature_names(features: pl.DataFrame) -> list[str]:
    """學習式模型使用的特徵：沿用 ``builder.feature_names`` 的排除規則。"""
    return builder.feature_names(features)
