"""把曲線的最大上升、最大下降搬到指定的 10 分鐘區段（notebook 04_1）。

現行合成器（``src/models/curve.py``）把升降段固定放在清晨與 21:00 之後，因為官方評分只看
升降的**大小**。這裡從一條已實現 6 個量的曲線出發，用線性規劃找一條**最接近原曲線**
（L1 距離）的新曲線，同時滿足：

| 約束 | 內容 |
|---|---|
| 日尖峰 | ``L[t_day] = p_day``，日窗口內其他點 ≤ ``p_day − m`` |
| 夜尖峰 | ``L[t_night] = p_night``，夜窗口內其他點 ≤ ``p_night − m`` |
| 最大上升 | 第 u 段 ``L[u+1] − L[u] = ramp_up``，其他段 ≤ ``ramp_up − m`` |
| 最大下降 | 第 v 段 ``L[v] − L[v+1] = ramp_down``，其他段 ≤ ``ramp_down − m`` |

``m`` 是 ``RELOCATION_MARGIN_MW``，讓極值嚴格唯一。6 個量完全不變，所以官方分數也不變；
只有升降的發生時刻移到指定位置。

指定位置不可行時（例如下降段緊貼在日尖峰之前），依「時刻損失最小」的順序改試其他區段，
並記錄修補。評分一律由最後的曲線推導，修補的代價會如實反映。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from config import settings
from config import timing_study as cfg
from src.features.targets import day_peak_grid, night_peak_grid

POINTS = settings.POINTS_PER_DAY
STEP = settings.DATA_FREQ_MIN


def ramp_grid() -> list[int]:
    """升降時刻的候選格點：143 個區段的結束時刻 00:10、00:20、…、23:50。"""
    return [STEP * (k + 1) for k in range(POINTS - 1)]


def step_of(minute: int) -> int:
    """區段結束時刻（分鐘）→ 區段序號 k（第 k 點到第 k+1 點）。"""
    return int(minute) // STEP - 1


def ramp_times(curve: np.ndarray) -> tuple[int, int]:
    """由曲線推導最大上升、最大下降的發生時刻（區段結束，並列取最早）。"""
    diff = np.diff(curve)
    return (int(np.argmax(diff)) + 1) * STEP, (int(np.argmin(diff)) + 1) * STEP


@dataclass(frozen=True, slots=True)
class Relocation:
    """一次搬移的結果。

    Attributes:
        curve: 144 點曲線。
        t_ramp_up: 實現的最大上升時刻（分鐘）。
        t_ramp_down: 實現的最大下降時刻（分鐘）。
        repaired: 是否因不可行而改到其他區段。
        note: 修補說明；未修補時為空字串。
    """

    curve: np.ndarray
    t_ramp_up: int
    t_ramp_down: int
    repaired: bool
    note: str


def _solve(base: np.ndarray, peaks: dict, up_step: int, down_step: int, margin: float) -> np.ndarray | None:
    """以 L1 距離最小的線性規劃求新曲線；不可行時回傳 None。"""
    n = POINTS
    rows, cols, vals, b_ub = [], [], [], []
    eq_rows, eq_cols, eq_vals, b_eq = [], [], [], []

    def ub(entries: list[tuple[int, float]], bound: float) -> None:
        r = len(b_ub)
        for c, v in entries:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        b_ub.append(bound)

    def eq(entries: list[tuple[int, float]], value: float) -> None:
        r = len(b_eq)
        for c, v in entries:
            eq_rows.append(r)
            eq_cols.append(c)
            eq_vals.append(v)
        b_eq.append(value)

    # 變數：L[0..n-1] 與絕對誤差 e[0..n-1]；最小化 Σ e，e ≥ |L − base|。
    for i in range(n):
        ub([(i, 1.0), (n + i, -1.0)], base[i])
        ub([(i, -1.0), (n + i, -1.0)], -base[i])

    for grid, index, value in ((day_peak_grid(), peaks["day_index"], peaks["p_day"]),
                               (night_peak_grid(), peaks["night_index"], peaks["p_night"])):
        for minute in grid:
            j = minute // STEP
            if j == index:
                eq([(j, 1.0)], value)
            else:
                ub([(j, 1.0)], value - margin)

    for k in range(n - 1):
        if k == up_step:
            eq([(k + 1, 1.0), (k, -1.0)], peaks["ramp_up"])
        else:
            ub([(k + 1, 1.0), (k, -1.0)], peaks["ramp_up"] - margin)
        if k == down_step:
            eq([(k, 1.0), (k + 1, -1.0)], peaks["ramp_down"])
        else:
            ub([(k, 1.0), (k + 1, -1.0)], peaks["ramp_down"] - margin)

    cost = np.concatenate([np.zeros(n), np.ones(n)])
    a_ub = coo_matrix((vals, (rows, cols)), shape=(len(b_ub), 2 * n))
    a_eq = coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(len(b_eq), 2 * n))
    result = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=[(None, None)] * n + [(0, None)] * n, method="highs")
    if result.status != 0:
        return None
    return np.asarray(result.x[:n])


def _realises(curve: np.ndarray, peaks: dict, up_minute: int, down_minute: int) -> bool:
    """往返檢查：由曲線推導的 8 個量是否與意圖一致。"""
    from src.models import curve as curve_module

    got = curve_module.verify_day(curve)
    if got["t_day"] != peaks["day_index"] * STEP or got["t_night"] != peaks["night_index"] * STEP:
        return False
    for name in ("p_day", "p_night", "ramp_up", "ramp_down"):
        if abs(got[name] - peaks[name]) > cfg.RELOCATION_TOLERANCE_MW:
            return False
    return ramp_times(curve) == (up_minute, down_minute)


def _candidates(wanted_up: int, wanted_down: int) -> list[tuple[int, int]]:
    """依「兩個時刻損失之和」由小到大排列的候選區段組合（分鐘）。"""
    grid = np.asarray(ramp_grid())
    loss_up = (np.abs(grid - wanted_up) / STEP) ** settings.TIME_ERROR_EXPONENT
    loss_down = (np.abs(grid - wanted_down) / STEP) ** settings.TIME_ERROR_EXPONENT
    order_up = np.argsort(loss_up, kind="stable")[:12]
    order_down = np.argsort(loss_down, kind="stable")[:12]
    pairs = [(int(grid[i]), int(grid[j]), loss_up[i] + loss_down[j]) for i in order_up for j in order_down]
    pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    return [(u, d) for u, d, _ in pairs if u != d]


def relocate(base: np.ndarray, wanted_up: int, wanted_down: int) -> Relocation:
    """把 ``base`` 的最大上升、最大下降搬到指定時刻，6 個量保持不變。

    Args:
        base: 已實現 6 個量的 144 點曲線（例如現行合成器的輸出或提交檔）。
        wanted_up: 指定的最大上升時刻（區段結束，分鐘）。
        wanted_down: 指定的最大下降時刻（區段結束，分鐘）。

    Returns:
        Relocation: 新曲線與實現的升降時刻。指定位置不可行時改用時刻損失最小的可行組合；
            都不可行時退回原曲線（``repaired`` 為 True 並註明）。
    """
    from src.models import curve as curve_module

    base = np.asarray(base, dtype=float)
    got = curve_module.verify_day(base)
    peaks = {"day_index": int(got["t_day"]) // STEP, "night_index": int(got["t_night"]) // STEP,
             "p_day": got["p_day"], "p_night": got["p_night"],
             "ramp_up": got["ramp_up"], "ramp_down": got["ramp_down"]}

    for up, down in _candidates(wanted_up, wanted_down):
        solved = _solve(base, peaks, step_of(up), step_of(down), cfg.RELOCATION_MARGIN_MW)
        if solved is not None and _realises(solved, peaks, up, down):
            repaired = (up, down) != (wanted_up, wanted_down)
            note = f"指定 {wanted_up}/{wanted_down} 不可行，改為 {up}/{down}" if repaired else ""
            return Relocation(solved, up, down, repaired, note)
    up, down = ramp_times(base)
    return Relocation(base.copy(), up, down, True, f"指定 {wanted_up}/{wanted_down} 附近都不可行，維持原曲線")
