"""
In-bot software agents built on top of the signal engine.

  * analytics — shared, pure aggregation over closed trades (live or backtest).
  * tracker   — continuous edge / calibration / drift analytics on live trades.
  * reporter  — turns analytics into dashboard JSON + Telegram summaries.
  * optimizer — backtest-driven tuning RECOMMENDATIONS for human approval
                (never auto-applies — see the Optimizer's module docstring).
"""
