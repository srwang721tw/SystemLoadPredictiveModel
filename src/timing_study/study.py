"""時刻處理研究的主流程（notebook 04_1、05_1）。

在最終回測紀錄的 168 窗上，逐窗、逐目標日計算 4 個時刻目標的機率分布成分
（條件經驗分布、近期同星期、學習式修正），再依事前決定的變體組合、決策：

- **消融**：換掉 ``t_day``／``t_night`` 的做法，量值沿用回測紀錄的模型原始輸出，
  以既有合成器重新合成曲線，由曲線推導 6 個量後以官方公式評分。
- **延伸**：``t_day``／``t_night`` 用最終模型，升降時刻依變體預測，
  以 :mod:`src.timing_study.ramp_curve` 把升降段搬到預測位置，由曲線推導 8 個量後以延伸公式評分。

日、夜尖峰的機率分布直接呼叫原模型的函式（``timing.hierarchical_pmf``、``grid_pmf``、
``pipeline._blend_learned_pmf``、``decision.bayes_decision``），最終模型因此能逐值重現回測紀錄；
升降目標的候選格點不同，用本模組「格點當參數」的版本。

只讀既有資料與回測紀錄；所有產出寫到 ``config.timing_study.STUDY_DIR``。
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from config import paths, settings
from config import timing_study as cfg
from src.evaluation import backtest, cv, metrics
from src.features import builder, calendar
from src.features.targets import TARGET_NAMES, day_peak_grid, night_peak_grid
from src.logging_setup import get_logger
from src.models import curve, decision, pipeline, timing
from src.timing_study import features as ramp_features
from src.timing_study import ramp_curve

logger = get_logger(__name__)

STEP = settings.DATA_FREQ_MIN
MAGNITUDES = ("p_day", "p_night", "ramp_up", "ramp_down")


# ---------------------------------------------------------------------------
# 升降目標的格點版本（日、夜尖峰直接用原模型的函式）
# ---------------------------------------------------------------------------

def grid_of(target: str) -> list[int]:
    """時刻目標的完整候選格點：日 37、夜 24、升降 143。"""
    return ramp_curve.ramp_grid() if target in cfg.RAMP_TARGETS else decision.candidate_grid(target)


def hierarchical_pmf_on_grid(history: pl.DataFrame, target: str, levels: tuple, group_values: tuple,
                             alpha: float, grid: list[int]) -> np.ndarray:
    """``timing.hierarchical_pmf`` 的格點參數版：由粗到細的階層收縮經驗分布。"""
    index = {minute: i for i, minute in enumerate(grid)}
    pmf = np.ones(len(grid)) / len(grid)
    for columns, values in zip(levels, group_values, strict=True):
        condition = pl.lit(True)
        for column, value in zip(columns, values, strict=True):
            condition = condition & (pl.col(column) == value)
        rows = history.filter(condition).drop_nulls(target)
        if rows.height == 0:
            continue
        counts = np.zeros(len(grid))
        for minute, count in rows[target].value_counts().iter_rows():
            position = index.get(int(minute))
            if position is not None:
                counts[position] = count
        if counts.sum() == 0:
            continue
        pmf = (counts + alpha * pmf) / (counts.sum() + alpha)
    return (pmf / pmf.sum())[None, :]


def bayes_on_grid(pmf: np.ndarray, grid: list[int]) -> int:
    """在完整格點上做貝氏決策（期望損失最小、並列取較早），沿用 ``decision.expected_loss``。"""
    losses = decision.expected_loss(pmf, grid, grid)
    return int(grid[int(np.argmin(losses[0]))])


def mode_of(pmf: np.ndarray, grid: list[int]) -> int:
    """機率最高的格點（並列取較早）：不做貝氏決策的對照。"""
    return int(grid[int(np.argmax(np.asarray(pmf).ravel()))])


def snap(minutes: float, grid: list[int]) -> int:
    """對齊到最近的格點，並列取較早（與 ``baseline._snap_to_grid`` 相同規則）。"""
    return int(min(grid, key=lambda g: (abs(g - minutes), g)))


# ---------------------------------------------------------------------------
# 情境：與回測 honest 模式相同的資料與預測器輸入
# ---------------------------------------------------------------------------

@dataclass
class Context:
    """一次研究需要的資料。

    Attributes:
        daily: 每日表（含 ``is_summer``；提交日情境另含待預測日的空列）。
        clean: 10 分鐘序列（含日別與夏月，供形狀模板）。
        attributes: 每日屬性（日別、夏月、星期、``tmax``）。
        features: ``{h: 原特徵矩陣}``，日、夜尖峰的學習式模型用。
        ramp_features: ``{h: 原特徵矩陣 + 升降時刻落後特徵}``，升降時刻的學習式模型用。
        target_weather_fn: 目標日氣象（逐起點校正的預報）。
        announcements: 颱風公告時間。
    """

    daily: pl.DataFrame
    clean: pl.DataFrame
    attributes: pl.DataFrame
    features: dict
    ramp_features: dict
    target_weather_fn: object
    announcements: dict


def build_context(extra_days: list[dt.date] | None = None) -> Context:
    """以 ``workflow.prepare_context`` 的同一組呼叫重建 honest 模式的情境（只讀，不寫任何檔案）。

    Args:
        extra_days: 尚無標籤的待預測日（提交日情境），與 ``prepare_context`` 相同。
    """
    from src import workflow
    from src.data import external
    from src.features import accuweather as accuweather_features

    daily, clean, attributes, _, calendar_df, rules = workflow.prepare_context(
        extra_days=extra_days, weather_mode="honest")
    pending = tuple(extra_days or ())
    feats = {h: builder.build_features(daily, calendar_df, rules, h, pending_weather_dates=pending)
             for h in range(1, settings.PREDICT_HORIZON_DAYS + 1)}
    ramp_feats = {h: ramp_features.with_ramp_features(frame, daily, h) for h, frame in feats.items()}
    target_weather_fn = accuweather_features.make_target_weather_fn(
        accuweather_features.build_forecast(), external._load_weather_codis(fill=False))
    return Context(daily, clean, attributes, feats, ramp_feats, target_weather_fn,
                   calendar.typhoon_announcements())


# ---------------------------------------------------------------------------
# 逐窗的時刻決策
# ---------------------------------------------------------------------------

def window_decisions(ctx: Context, origin: dt.date, target_dates: tuple[dt.date, ...]) -> list[dict]:
    """一個窗所有變體的時刻決策。

    條件分組、分箱門檻、近期分布與學習式修正的作法與
    ``pipeline.make_ensemble_timing_predictor`` 逐行相同；差別只在保留中間的機率分布，
    以組合出各個變體。

    Returns:
        list[dict]: 每個目標日一筆：``date`` 與 ``{變體}_{目標}`` 的決策時刻（分鐘）。
    """
    from src.models import baseline

    base_condition = tuple(settings.TIMING_CONDITION_COLUMNS)
    n_bins = settings.TIMING_TEMPERATURE_BINS
    use_bins = n_bins > 1 and pipeline.TEMPERATURE_COLUMN in ctx.attributes.columns
    condition = base_condition + (("tbin",) if use_bins else ())
    columns = base_condition + ((pipeline.TEMPERATURE_COLUMN,) if use_bins else ())
    levels = tuple(condition[: i + 1] for i in range(len(condition)))
    lookup = {row["date"]: row for row in ctx.attributes.select("date", *columns).iter_rows(named=True)}

    history = ctx.daily.filter(pl.col("date") <= origin)
    enriched = history
    for column in columns:
        if column not in enriched.columns:
            enriched = enriched.join(ctx.attributes.select("date", column), on="date", how="left")
    override = ctx.target_weather_fn(origin, target_dates) if ctx.target_weather_fn else None
    edges: list[float] = []
    if use_bins:
        observed = enriched[pipeline.TEMPERATURE_COLUMN].drop_nulls().to_numpy()
        edges = list(np.quantile(observed, [k / n_bins for k in range(1, n_bins)]))
        enriched = enriched.with_columns(
            pl.col(pipeline.TEMPERATURE_COLUMN).cut(edges, labels=[str(i) for i in range(n_bins)])
            .cast(pl.Utf8).alias("tbin"))

    medians = baseline.baseline1_same_weekday_median(history, target_dates)
    rows = []
    for index, target_date in enumerate(sorted(target_dates)):
        row = lookup[target_date]
        values = tuple(row[c] for c in base_condition)
        if use_bins:
            temperature = (row[pipeline.TEMPERATURE_COLUMN] if override is None
                           else override.filter(pl.col("date") == target_date)[pipeline.TEMPERATURE_COLUMN].item())
            if temperature is None:
                raise ValueError(f"{target_date} 缺氣溫，無法決定分箱")
            values = values + (str(int(np.searchsorted(edges, temperature, side="right"))),)
        group_values = tuple(values[: i + 1] for i in range(len(condition)))
        recent = (enriched.filter((pl.col("date") <= origin)
                                  & (pl.col("date").dt.weekday() == target_date.isoweekday()))
                  .sort("date").tail(cfg.RAMP_NAIVE_WEEKS))
        out = {"date": target_date}

        # 日、夜尖峰：原模型的函式，A4 必須與回測紀錄逐值相同。
        for target in ("t_day", "t_night"):
            grid = grid_of(target)
            empirical, classes = timing.hierarchical_pmf(
                enriched, target, levels, group_values, settings.TIMING_SHRINKAGE_ALPHA[target])
            weight = settings.TIMING_ENSEMBLE_WEIGHTS.get(target, 1.0)
            with_recent = empirical
            if weight < 1.0:
                naive, _ = timing.grid_pmf([int(v) for v in recent[target].drop_nulls().to_list()], target,
                                           prior_weight=settings.TIMING_NAIVE_PRIOR_WEIGHT)
                with_recent = timing.mix_pmf(empirical, naive, weight)
            full = with_recent
            if settings.TIMING_LEARNED_MIX > 0:
                full = pipeline._blend_learned_pmf(
                    with_recent, classes, target, ctx.features, origin, target_date,
                    settings.TIMING_LEARNED_MIX, override, ctx.announcements)
            out[f"A0_{target}"] = int(medians[target][index])
            out[f"A1_{target}"] = mode_of(empirical, classes)
            out[f"A2_{target}"] = int(decision.bayes_decision(empirical, classes, target)[0])
            out[f"A3_{target}"] = int(decision.bayes_decision(with_recent, classes, target)[0])
            out[f"A4_{target}"] = int(decision.bayes_decision(full, classes, target)[0])
            out[f"A5_{target}"] = mode_of(full, classes)

        # 升降時刻：格點參數版；不混近期分布，學習式模型另加升降時刻的落後特徵。
        for target in cfg.RAMP_TARGETS:
            grid = grid_of(target)
            empirical = hierarchical_pmf_on_grid(enriched, target, levels, group_values,
                                                 cfg.RAMP_SHRINKAGE_ALPHA, grid)
            full = pipeline._blend_learned_pmf(
                empirical, grid, target, ctx.ramp_features, origin, target_date,
                cfg.RAMP_LEARNED_MIX, override, ctx.announcements)
            out[f"R1_{target}"] = snap(float(recent[target].drop_nulls().median()), grid)
            out[f"R2_{target}"] = mode_of(empirical, grid)
            out[f"R3_{target}"] = bayes_on_grid(empirical, grid)
            out[f"R4_{target}"] = bayes_on_grid(full, grid)
        rows.append(out)
    return rows


# ---------------------------------------------------------------------------
# 合成與評分
# ---------------------------------------------------------------------------

def time_loss(predicted: int | float, actual: int | float) -> float:
    """單一時刻的損失 ``(|預測 − 實際| / 10) ** 1.2``，與官方 ``s_peak_time`` 的每一項相同。"""
    return (abs(float(predicted) - float(actual)) / STEP) ** settings.TIME_ERROR_EXPONENT


def extended_breakdown(truth: pl.DataFrame, pred: pl.DataFrame) -> dict:
    """延伸指標：``s_peak_time`` 改為 4 個時刻損失的平均，其餘項與權重和官方相同。

    Args:
        truth: 實際值，含 6 個量與 ``t_ramp_up``、``t_ramp_down``。
        pred: 預測值，欄位與列序同 ``truth``。

    Returns:
        dict: 官方 5 子項（``s_peak_time`` 換成 4 個時刻的版本）與 ``total_score``。
    """
    official = metrics.score_breakdown(truth.select(TARGET_NAMES), pred.select(TARGET_NAMES))
    losses = [time_loss(p, a) for name in cfg.TIME_TARGETS
              for p, a in zip(pred[name].to_list(), truth[name].to_list(), strict=True)]
    peak_time = float(np.mean(losses))
    total = official.total_score + settings.W_PEAK_TIME * (peak_time - official.s_peak_time)
    return {**official.as_dict(), "s_peak_time": peak_time, "total_score": total}


def derived(values: np.ndarray) -> dict:
    """由 144 點曲線推導 8 個量（官方 6 個 + 升降時刻）。"""
    got = curve.verify_day(values)
    up, down = ramp_curve.ramp_times(values)
    return {**{n: float(got[n]) for n in TARGET_NAMES}, "t_ramp_up": up, "t_ramp_down": down}


def _day_stamps(day: dt.date) -> pl.Series:
    return pl.datetime_range(dt.datetime.combine(day, dt.time(0)), dt.datetime.combine(day, dt.time(23, 50)),
                             "10m", eager=True)


def run(label: str = "main", reference_label: str = cfg.REFERENCE_RUN_LABEL,
        limit: int | None = None) -> Path:
    """在基準回測紀錄的所有窗上跑完消融與延伸，寫出紀錄。

    Args:
        label: 紀錄名稱。
        reference_label: 基準回測紀錄（量值、曲線與最終模型的時刻取自它）。
        limit: 只跑前幾窗（測試用）；None 表示全部。

    Returns:
        Path: 紀錄目錄 ``STUDY_DIR/<時間>_<label>``。

    Raises:
        ValueError: 最終模型（A4）的時刻或曲線與基準紀錄不一致——新流程沒有對上原流程，不往下跑。
    """
    started = time.perf_counter()
    reference = backtest.find_run(reference_label)
    raw = pl.read_csv(reference / "raw_targets.csv", try_parse_dates=True).sort("origin", "date")
    record_curves = pl.read_csv(reference / "curves.csv", try_parse_dates=True).sort("origin", "ts")
    ctx = build_context()
    truth_all = ctx.daily.select("date", *TARGET_NAMES, *cfg.RAMP_TARGETS)
    lookup = {r["date"]: (r["price_daytype"], r["is_summer"])
              for r in ctx.attributes.select("date", "price_daytype", "is_summer").iter_rows(named=True)}

    origins = raw["origin"].unique().sort().to_list()[:limit]
    decisions, realised, scores, repairs, curve_parts = [], [], [], [], []
    for number, origin in enumerate(origins, start=1):
        dates = tuple(origin + dt.timedelta(days=h) for h in range(1, settings.PREDICT_HORIZON_DAYS + 1))
        window = window_decisions(ctx, origin, dates)
        decisions += [{"origin": origin, **row} for row in window]
        history = ctx.daily.filter(pl.col("date") <= origin)
        clean_hist = ctx.clean.filter(pl.col("date") <= origin)
        shapes: dict = {}
        per_variant: dict[str, list[dict]] = {}

        for row in window:
            day = row["date"]
            price_daytype, is_summer = lookup[day]
            if (price_daytype, is_summer) not in shapes:
                shapes[(price_daytype, is_summer)] = curve.shape_template(clean_hist, price_daytype, is_summer)
            shape = shapes[(price_daytype, is_summer)]
            model = raw.filter((pl.col("origin") == origin) & (pl.col("date") == day)).row(0, named=True)

            # 消融：只換日、夜尖峰時刻，既有合成器重新合成。
            base_curve = None
            for variant in cfg.ABLATION_VARIANTS:
                wanted = curve.DayTargets(model["p_day"], row[f"{variant}_t_day"], model["p_night"],
                                          row[f"{variant}_t_night"], model["ramp_up"], model["ramp_down"])
                values, _, notes = curve.synthesize_from_targets(wanted, history, price_daytype, is_summer,
                                                                 shape=shape)
                got = derived(values)
                per_variant.setdefault(variant, []).append({"date": day, **got})
                if any(n.startswith("ramp") for n in notes):
                    repairs.append({"origin": origin, "date": day, "variant": variant, "note": "；".join(notes)})
                if variant == cfg.ABLATION_REFERENCE:
                    base_curve = values

            # 延伸：最終模型的曲線，升降段搬到各變體預測的位置。
            per_variant.setdefault("R0", []).append({"date": day, **derived(base_curve)})
            for variant in [v for v in cfg.RAMP_VARIANTS if v != cfg.RAMP_REFERENCE]:
                moved = ramp_curve.relocate(base_curve, row[f"{variant}_t_ramp_up"], row[f"{variant}_t_ramp_down"])
                per_variant.setdefault(variant, []).append({"date": day, **derived(moved.curve)})
                if moved.repaired:
                    repairs.append({"origin": origin, "date": day, "variant": variant, "note": moved.note})
                curve_parts.append(pl.DataFrame({"origin": [origin] * len(moved.curve), "variant": variant,
                                                 "ts": _day_stamps(day), "predicted": moved.curve}))
            curve_parts.append(pl.DataFrame({"origin": [origin] * len(base_curve), "variant": "R0",
                                             "ts": _day_stamps(day), "predicted": base_curve}))

        truth = truth_all.filter(pl.col("date").is_in(list(dates))).sort("date")
        for variant, rows in per_variant.items():
            pred = pl.DataFrame(rows).sort("date")
            realised += [{"origin": origin, "variant": variant, **r} for r in rows]
            metric = "official" if variant in cfg.ABLATION_VARIANTS else "extended"
            result = (metrics.score_breakdown(truth.select(TARGET_NAMES), pred.select(TARGET_NAMES)).as_dict()
                      if metric == "official" else extended_breakdown(truth, pred))
            scores.append({"origin": origin, "variant": variant, "metric": metric, **result})
        if number % 10 == 0 or number == len(origins):
            logger.warning("時刻研究：%d / %d 窗（%.0f 秒）", number, len(origins), time.perf_counter() - started)

    decisions_df = pl.DataFrame(decisions)
    realised_df = pl.DataFrame(realised)
    curves_df = pl.concat(curve_parts)
    check = reproduction_check(decisions_df, curves_df, raw, record_curves, origins)
    if not check["ok"]:
        raise ValueError(f"最終模型（A4）沒有逐值重現基準紀錄：{check}")

    folder = cfg.STUDY_DIR / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{label}"
    folder.mkdir(parents=True)
    decisions_df.write_csv(folder / "decisions.csv")
    realised_df.write_csv(folder / "realised.csv")
    pl.DataFrame(scores).write_csv(folder / "scores.csv")
    curves_df.filter(pl.col("variant") != "R0").write_csv(folder / "curves_extended.csv")
    pl.DataFrame(repairs, schema={"origin": pl.Date, "date": pl.Date, "variant": pl.Utf8, "note": pl.Utf8}
                 ).write_csv(folder / "repairs.csv")
    summary = {
        "label": label, "reference_run": reference.name, "n_windows": len(origins),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "data_fingerprint": backtest._data_fingerprint(),
        "settings": {"RAMP_SHRINKAGE_ALPHA": cfg.RAMP_SHRINKAGE_ALPHA, "RAMP_LEARNED_MIX": cfg.RAMP_LEARNED_MIX,
                     "RAMP_NAIVE_WEEKS": cfg.RAMP_NAIVE_WEEKS, "RELOCATION_MARGIN_MW": cfg.RELOCATION_MARGIN_MW,
                     "TIMING_LEARNED_MIX": settings.TIMING_LEARNED_MIX, "RANDOM_SEED": settings.RANDOM_SEED},
        "ablation_variants": cfg.ABLATION_VARIANTS, "ramp_variants": cfg.RAMP_VARIANTS,
        "reproduction_check": check, "n_repairs": len(repairs),
    }
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
                                         encoding="utf-8")
    logger.warning("時刻研究完成：%d 窗，%d 筆修補 → %s", len(origins), len(repairs), folder.name)
    return folder


def reproduction_check(decisions: pl.DataFrame, curves_df: pl.DataFrame, raw: pl.DataFrame,
                       record_curves: pl.DataFrame, origins: list[dt.date]) -> dict:
    """A4 的時刻與重新合成的曲線，必須與基準紀錄逐值相同。"""
    model = raw.filter(pl.col("origin").is_in(origins)).sort("origin", "date")
    ours = decisions.sort("origin", "date")
    time_mismatch = int(((ours["A4_t_day"] != model["t_day"]) | (ours["A4_t_night"] != model["t_night"])).sum())
    record = record_curves.filter(pl.col("origin").is_in(origins)).sort("origin", "ts")
    rebuilt = curves_df.filter(pl.col("variant") == "R0").sort("origin", "ts")
    curve_gap = float((rebuilt["predicted"] - record["predicted"]).abs().max()) if record.height == rebuilt.height else None
    return {"ok": time_mismatch == 0 and curve_gap is not None and curve_gap == 0.0,
            "n_days": ours.height, "time_mismatches": time_mismatch, "max_curve_gap_mw": curve_gap}


# ---------------------------------------------------------------------------
# 讀取與比較
# ---------------------------------------------------------------------------

def find_study(label: str = "main") -> Path:
    """最新一份研究紀錄。"""
    found = sorted(f for f in cfg.STUDY_DIR.glob(f"*_{label}") if (f / "summary.json").exists())
    if not found:
        raise FileNotFoundError(f"找不到時刻研究紀錄 {label}：先執行 notebook 04_1")
    return found[-1]


def comparison_table(scores: pl.DataFrame, variants: dict[str, str], reference: str) -> pl.DataFrame:
    """每個變體與參考在同樣窗上的配對比較：全體與同季節的差值、標準誤倍數（差值為正代表變差）。"""
    from src.evaluation import compare as compare_module

    season = backtest.subsets([backtest._fold(o) for o in scores["origin"].unique().to_list()])["同季節"]
    ref = scores.filter(pl.col("variant") == reference).select("origin", "total_score").sort("origin")
    rows = []
    for variant, name in variants.items():
        cand = scores.filter(pl.col("variant") == variant).select("origin", "total_score").sort("origin")
        row = {"變體": variant, "做法": name, "total_score": float(cand["total_score"].mean()),
               "同季節": float(cand.filter(pl.col("origin").is_in(season))["total_score"].mean())}
        if variant != reference:
            whole = compare_module.paired_compare(cand, ref, variant, reference, reference)
            part = compare_module.paired_compare(cand.filter(pl.col("origin").is_in(season)),
                                                 ref.filter(pl.col("origin").is_in(season)),
                                                 variant, reference, reference)
            row |= {"差值": whole.mean_diff, "標準誤倍數": whole.n_stderr,
                    "同季節差值": part.mean_diff, "同季節標準誤倍數": part.n_stderr}
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


# ---------------------------------------------------------------------------
# 比賽三天（10/1–10/3）
# ---------------------------------------------------------------------------

def submission_extension(submission_file: Path, actual_file: Path | None = None) -> dict:
    """以提交檔為基礎，預測三天的升降時刻並搬移升降段；有實際值時一併評分。

    提交檔只讀；延伸版曲線由呼叫端決定寫到哪裡（不寫 ``output/submission``）。

    Args:
        submission_file: 提交檔（``Date_Time,Load_MW``）。
        actual_file: 實際值檔，格式同提交檔；None 時不評分。

    Returns:
        dict: ``days``、``origin``、``decisions``（各變體的時刻）、``base``／``extended``（144 點曲線）、
            ``relocations``，有實際值時另含 ``actual`` 曲線。
    """
    import organizer_score

    submitted = organizer_score.read_curves(submission_file)
    days = sorted(submitted)
    origin = days[0] - dt.timedelta(days=1)
    ctx = build_context(extra_days=days)
    window = window_decisions(ctx, origin, tuple(days))
    base = {day: np.asarray(submitted[day], dtype=float) for day in days}
    for row in window:
        got = curve.verify_day(base[row["date"]])
        if (got["t_day"], got["t_night"]) != (row["A4_t_day"], row["A4_t_night"]):
            raise ValueError(f"{row['date']} 最終模型的時刻與提交檔不一致：{got} vs {row}")
    relocations = {row["date"]: ramp_curve.relocate(base[row["date"]], row["R4_t_ramp_up"], row["R4_t_ramp_down"])
                   for row in window}
    out = {"days": days, "origin": origin, "decisions": pl.DataFrame(window), "base": base,
           "extended": {d: r.curve for d, r in relocations.items()}, "relocations": relocations}
    if actual_file is not None:
        actual = organizer_score.read_curves(actual_file)
        out["actual"] = {day: np.asarray(actual[day], dtype=float) for day in days}
    return out


def daily_scores(truth_curves: dict, pred_curves: dict, extended: bool) -> pl.DataFrame:
    """逐日與三天合計的分數；``extended`` 為 True 時用延伸指標。"""
    days = sorted(pred_curves)
    truth = pl.DataFrame([{"date": d, **derived(truth_curves[d])} for d in days])
    pred = pl.DataFrame([{"date": d, **derived(pred_curves[d])} for d in days])

    def score(t: pl.DataFrame, p: pl.DataFrame) -> dict:
        if extended:
            return extended_breakdown(t, p)
        return metrics.score_breakdown(t.select(TARGET_NAMES), p.select(TARGET_NAMES)).as_dict()

    rows = [{"日期": str(d), **score(truth.slice(i, 1), pred.slice(i, 1))} for i, d in enumerate(days)]
    rows.append({"日期": "三天", **score(truth, pred)})
    return pl.DataFrame(rows)


def difference_table(truth_curves: dict, base_curves: dict, extended_curves: dict) -> pl.DataFrame:
    """3 天 × 8 個量的差異表：實際、提交檔（V2）、延伸版，差值 = 預測 − 實際。"""
    rows = []
    for day in sorted(base_curves):
        truth, base, ext = derived(truth_curves[day]), derived(base_curves[day]), derived(extended_curves[day])
        for name in (*TARGET_NAMES, *cfg.RAMP_TARGETS):
            rows.append({"日期": str(day), "量": name, "實際": truth[name], "V2": base[name], "延伸版": ext[name],
                         "V2 差值": base[name] - truth[name], "延伸版差值": ext[name] - truth[name]})
    return pl.DataFrame(rows)


def curve_frame(days: list[dt.date], predicted: dict, actual: dict | None, origin: dt.date) -> pl.DataFrame:
    """轉成 ``plots.plot_window`` 用的 ``origin, ts, predicted, actual`` 表。"""
    return pl.concat([
        pl.DataFrame({"origin": [origin] * 144, "ts": _day_stamps(day), "predicted": predicted[day],
                      "actual": actual[day] if actual else pl.Series([None] * 144, dtype=pl.Float64)})
        for day in days
    ])


def write_submission_like(path: Path, curves_by_day: dict) -> Path:
    """以提交檔的欄位（``Date_Time,Load_MW``）寫出曲線，路徑由呼叫端指定。

    負載保留 6 位小數（提交檔是 2 位）：搬移後的極值只比其他點高 ``RELOCATION_MARGIN_MW``，
    四捨五入到 2 位可能抹掉這個餘裕。這份檔案只供研究評分，不是提交檔。
    """
    if path.resolve().parent == paths.SUBMISSION_DIR.resolve():
        raise ValueError("延伸版曲線不可寫入 output/submission")
    rows = [{"Date_Time": f"{day.year}/{day.month}/{day.day} {m // 60:02d}:{m % 60:02d}",
             "Load_MW": round(float(v), 6)}
            for day in sorted(curves_by_day) for m, v in zip(range(0, 1440, STEP), curves_by_day[day], strict=True)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)
    return path


def format_difference_table(table: pl.DataFrame) -> pl.DataFrame:
    """把 :func:`difference_table` 轉成 README 4.5 節的呈現方式。

    負載與升降量附百分比；時刻以 HH:MM 表示，差值以格數表示（1 格 = 10 分鐘）。
    升降時刻是區段的**結束**時刻，與 ``targets.parquet`` 的定義相同。
    """
    from src.features.targets import format_hhmm

    def value(name: str, v: float) -> str:
        return format_hhmm(int(v)) if name.startswith("t_") else f"{v:,.0f} MW"

    def gap(name: str, diff: float, actual: float) -> str:
        if name.startswith("t_"):
            return f"{int(diff) // STEP:+d} 格"
        return f"{diff:+,.0f} MW（{diff / actual * 100:+.2f}%）"

    rows = []
    for r in table.iter_rows(named=True):
        rows.append({"日期": r["日期"], "量": r["量"], "實際": value(r["量"], r["實際"]),
                     "V2": value(r["量"], r["V2"]), "V2 差值": gap(r["量"], r["V2 差值"], r["實際"]),
                     "延伸版": value(r["量"], r["延伸版"]), "延伸版差值": gap(r["量"], r["延伸版差值"], r["實際"])})
    return pl.DataFrame(rows)
