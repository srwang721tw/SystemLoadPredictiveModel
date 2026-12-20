"""時刻處理研究（``src/timing_study``）：格點、延伸評分、升降段搬移、落後特徵的防洩漏。"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from config import settings
from config import timing_study as cfg
from src.features.targets import TARGET_NAMES, to_minutes
from src.models import curve, decision, timing
from src.timing_study import features as ramp_features
from src.timing_study import ramp_curve, study


def synthetic_curve(t_day: str = "14:00", t_night: str = "18:30") -> np.ndarray:
    """以既有合成器做一條已實現 6 個量的曲線（不用形狀模板）。"""
    targets = curve.DayTargets(38000.0, to_minutes(t_day), 35000.0, to_minutes(t_night), 1200.0, 800.0)
    return curve.synthesize_day_checked(targets, 30000.0, 26000.0, 29000.0)


class TestGrid:
    def test_ramp_grid_is_143_interval_ends(self) -> None:
        grid = ramp_curve.ramp_grid()
        assert len(grid) == settings.POINTS_PER_DAY - 1
        assert grid[0] == 10 and grid[-1] == 1430

    def test_step_index_matches_interval_end(self) -> None:
        assert ramp_curve.step_of(10) == 0
        assert ramp_curve.step_of(490) == 48       # 08:00→08:10 是第 48 段

    def test_peak_targets_use_original_grid(self) -> None:
        assert study.grid_of("t_day") == decision.candidate_grid("t_day")
        assert study.grid_of("t_night") == decision.candidate_grid("t_night")

    def test_ramp_times_take_interval_end_and_earliest_tie(self) -> None:
        values = np.zeros(144)
        values[49:] = 5.0          # 08:00→08:10 上升 5
        values[100:] = 10.0        # 16:30→16:40 也上升 5，並列取較早
        assert ramp_curve.ramp_times(values)[0] == 490


class TestGridVersionsMatchOriginal:
    """升降目標用的格點參數版，在日、夜尖峰的格點上必須與原函式完全相同。"""

    def test_hierarchical_pmf(self) -> None:
        rng = np.random.default_rng(0)
        grid = decision.candidate_grid("t_day")
        history = pl.DataFrame({
            "date": [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(60)],
            "group": rng.choice(["a", "b"], 60).tolist(),
            "t_day": rng.choice(grid, 60).tolist(),
        })
        levels, values = (("group",),), (("a",),)
        original, _ = timing.hierarchical_pmf(history, "t_day", levels, values, 5.0)
        ours = study.hierarchical_pmf_on_grid(history, "t_day", levels, values, 5.0, grid)
        np.testing.assert_allclose(ours, original, rtol=0, atol=1e-15)

    def test_bayes_decision(self) -> None:
        grid = decision.candidate_grid("t_night")
        pmf = np.random.default_rng(1).dirichlet(np.ones(len(grid)))[None, :]
        assert study.bayes_on_grid(pmf, grid) == int(decision.bayes_decision(pmf, grid, "t_night")[0])


class TestExtendedScore:
    def _frames(self, ramp_up_shift: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
        truth = pl.DataFrame({"p_day": [38000.0], "t_day": [840], "p_night": [35000.0], "t_night": [1030],
                              "ramp_up": [1200.0], "ramp_down": [800.0], "t_ramp_up": [490],
                              "t_ramp_down": [730]})
        pred = truth.with_columns(pl.col("t_ramp_up") + ramp_up_shift)
        return truth, pred

    def test_perfect_prediction_scores_zero(self) -> None:
        truth, pred = self._frames()
        assert study.extended_breakdown(truth, pred)["total_score"] == pytest.approx(0.0)

    def test_peak_time_is_mean_of_four_time_losses(self) -> None:
        truth, pred = self._frames(ramp_up_shift=20)        # 只有 t_ramp_up 差 2 格
        result = study.extended_breakdown(truth, pred)
        expected = 2 ** settings.TIME_ERROR_EXPONENT / 4
        assert result["s_peak_time"] == pytest.approx(expected)
        assert result["total_score"] == pytest.approx(settings.W_PEAK_TIME * expected)

    def test_other_terms_match_official(self) -> None:
        truth, pred = self._frames()
        pred = pred.with_columns(pl.col("p_day") * 0.98)
        from src.evaluation import metrics

        official = metrics.score_breakdown(truth.select(TARGET_NAMES), pred.select(TARGET_NAMES))
        result = study.extended_breakdown(truth, pred)
        for name in ("s_peak_mw", "s_ramp_up", "s_ramp_down", "s_under_penalty"):
            assert result[name] == pytest.approx(getattr(official, name))


class TestRelocation:
    @pytest.mark.parametrize(("up", "down"), [(490, 730), (790, 1430), (420, 1020)])
    def test_six_targets_unchanged_and_ramps_moved(self, up: int, down: int) -> None:
        base = synthetic_curve()
        moved = ramp_curve.relocate(base, up, down)
        assert not moved.repaired
        before, after = curve.verify_day(base), curve.verify_day(moved.curve)
        assert after["t_day"] == before["t_day"] and after["t_night"] == before["t_night"]
        for name in ("p_day", "p_night", "ramp_up", "ramp_down"):
            assert after[name] == pytest.approx(before[name], abs=cfg.RELOCATION_TOLERANCE_MW)
        assert ramp_curve.ramp_times(moved.curve) == (up, down)

    def test_infeasible_position_is_repaired_to_a_nearby_feasible_one(self) -> None:
        base = synthetic_curve()
        # 下降段結束在日尖峰那一格：前一點必須高於 p_day，又在日窗口內，不可行。
        moved = ramp_curve.relocate(base, 490, to_minutes("14:00"))
        assert moved.repaired and moved.note
        assert moved.t_ramp_down != to_minutes("14:00")
        assert ramp_curve.ramp_times(moved.curve) == (moved.t_ramp_up, moved.t_ramp_down)
        assert curve.verify_day(moved.curve)["t_day"] == to_minutes("14:00")


class TestRampFeatures:
    @staticmethod
    def daily(n: int = 900) -> pl.DataFrame:
        rng = np.random.default_rng(2)
        dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
        return pl.DataFrame({
            "date": dates,
            "price_daytype": ["平日" if d.weekday() < 5 else "週日及離峰日" for d in dates],
            "t_ramp_up": rng.choice([490, 790, 500], n).tolist(),
            "t_ramp_down": rng.choice([720, 730, 1020], n).tolist(),
        })

    @pytest.mark.parametrize("horizon", [1, 2, 3])
    def test_no_leakage(self, horizon: int) -> None:
        result = ramp_features.assert_no_ramp_leakage(self.daily(), horizon)
        assert result["n_columns"] > 0

    def test_lag1_only_for_horizon_one(self) -> None:
        names_h1 = ramp_features.ramp_lag_columns(ramp_features.ramp_lag_features(self.daily(), 1))
        names_h2 = ramp_features.ramp_lag_columns(ramp_features.ramp_lag_features(self.daily(), 2))
        assert "t_ramp_up_lag1" in names_h1 and "t_ramp_up_lag1" not in names_h2

    def test_targets_themselves_are_not_features(self) -> None:
        names = ramp_features.ramp_lag_columns(ramp_features.ramp_lag_features(self.daily(), 1))
        assert not set(cfg.RAMP_TARGETS) & set(names)
