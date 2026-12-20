"""時刻處理研究（notebook 03_1、04_1、05_1）的常數。

這是在原模型之外的獨立分析，不影響 ``run_submission.py`` 與既有的回測。
它回答兩個問題：

1. **官方指標下的消融**：把時刻處理換成較簡單的做法，官方 total_score 會差多少。
2. **延伸指標**：同一套時刻處理用在最大上升、最大下降的發生時刻（``t_ramp_up``、
   ``t_ramp_down``）上效果如何。延伸指標的 ``s_peak_time`` 是 4 個時刻損失的平均，
   其餘項與權重和官方相同。它是自訂指標，分數不能和官方 total_score 直接比較。

所有變體與參數都在執行前決定，看到結果後不追加、不微調。
"""

from __future__ import annotations

from typing import Final

from config import paths

STUDY_DIR: Final = paths.OUTPUT_DIR / "timing_study"
"""研究紀錄的目錄；每次執行寫到 ``<時間>_<label>/``，不寫入 ``output/backtest``。"""

REFERENCE_RUN_LABEL: Final[str] = "notebook_04"
"""作為基準的回測紀錄（168 窗，最終設定）。量值取自它的 ``raw_targets.csv``，
最終模型的時刻與曲線必須與它逐值相同。"""

RAMP_TARGETS: Final[tuple[str, ...]] = ("t_ramp_up", "t_ramp_down")
"""延伸的兩個時刻目標：當日最大上升、最大下降所在 10 分鐘區段的**結束**時刻（當日分鐘數）。

定義與 ``src/features/targets.py::compute_targets`` 相同：差分時刻取區段結束，並列取最早。
"""

TIME_TARGETS: Final[tuple[str, ...]] = ("t_day", "t_night", *RAMP_TARGETS)

RAMP_SHRINKAGE_ALPHA: Final[float] = 5.0
"""升降時刻條件經驗分布的階層收縮強度。沿用 ``t_night`` 的值（分布集中的目標），不另調。"""

RAMP_LEARNED_MIX: Final[float] = 0.7
"""升降時刻的學習式修正權重。沿用最終模型 ``TIMING_LEARNED_MIX``，不另調。"""

RAMP_NAIVE_WEEKS: Final[int] = 4
"""同星期中位數基線回溯的週數，與 ``baseline.baseline1_same_weekday_median`` 相同。"""

RELOCATION_MARGIN_MW: Final[float] = 0.01
"""升降段搬移時的嚴格不等式餘裕（MW）。

尖峰以外的點至少比尖峰低這麼多，升降段以外的差分至少比最大升降小這麼多，
確保由曲線推導時極值唯一。遠小於量測精度，對評分沒有可觀測的影響。"""

RELOCATION_TOLERANCE_MW: Final[float] = 1e-3
"""搬移後往返驗證的量值容許誤差，與 ``curve.synthesize_day_checked`` 相同；時刻要求完全相同。"""

ABLATION_VARIANTS: Final[dict[str, str]] = {
    "A0": "同星期中位數",
    "A1": "條件經驗分布＋眾數",
    "A2": "條件經驗分布＋貝氏決策",
    "A3": "A2＋近期同星期（t_night）",
    "A4": "A3＋學習式修正（最終模型）",
    "A5": "A4 的機率分布＋眾數",
}
"""官方指標下的消融：只換 ``t_day``／``t_night`` 的做法，量值與合成器不變。A4 是參考。"""

ABLATION_REFERENCE: Final[str] = "A4"

RAMP_VARIANTS: Final[dict[str, str]] = {
    "R0": "現行合成曲線（不預測升降時刻）",
    "R1": "同星期中位數",
    "R2": "條件經驗分布＋眾數",
    "R3": "條件經驗分布＋貝氏決策",
    "R4": "R3＋學習式修正",
}
"""延伸指標下升降時刻的做法；``t_day``／``t_night`` 一律用 A4。R4 是本研究提出的做法。"""

RAMP_REFERENCE: Final[str] = "R0"
