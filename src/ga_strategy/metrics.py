from __future__ import annotations

import numpy as np
import pandas as pd


def apply_costs(gross: pd.Series, buy_cost: float, sell_cost: float) -> pd.Series:
    return (1 - buy_cost) * (1 + gross) * (1 - sell_cost) - 1


def cumulative_return(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def annualized_return(r: pd.Series, periods_per_year: int) -> float:
    n = len(r)
    if n == 0:
        return float("nan")
    return float((1 + cumulative_return(r)) ** (periods_per_year / n) - 1)


def annualized_vol(r: pd.Series, periods_per_year: int) -> float:
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(r: pd.Series, periods_per_year: int, rf_annual: float = 0.0) -> float:
    rf = (1 + rf_annual) ** (1 / periods_per_year) - 1
    ex = r - rf
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    eq = np.concatenate([[1.0], (1 + r).cumprod().values])
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min())


def calmar(r: pd.Series, periods_per_year: int) -> float:
    mdd = max_drawdown(r)
    return float(annualized_return(r, periods_per_year) / abs(mdd)) if mdd < 0 else float("nan")


def turnover(weights: pd.DataFrame) -> float:
    w = weights.fillna(0.0)
    d = w - w.shift(1).fillna(0.0)
    buys, sells = d.clip(lower=0).sum(axis=1), (-d).clip(lower=0).sum(axis=1)
    return float(np.maximum(buys, sells).mean())


def summary(r: pd.Series, periods_per_year: int, *, benchmark: pd.Series | None = None,
            n_trades: int | None = None, turnover_per_rebal: float | None = None,
            rf_annual: float = 0.0, min_periods_for_annualized: int = 52) -> dict:
    short = len(r) < min_periods_for_annualized
    out = {
        "Periods": len(r),
        "Cumulative return": cumulative_return(r),
        "Annualized return": float("nan") if short else annualized_return(r, periods_per_year),
        "Annualized volatility": annualized_vol(r, periods_per_year),
        "Sharpe": sharpe(r, periods_per_year, rf_annual),
        "MDD": max_drawdown(r),
        "Calmar": float("nan") if short else calmar(r, periods_per_year),
        "Win rate": float((r > 0).mean()),
    }
    if benchmark is not None:
        b = benchmark.reset_index(drop=True)
        out["Benchmark cumulative"] = cumulative_return(b)
        out["Periods beating benchmark"] = int((r.reset_index(drop=True) > b).sum())
    if n_trades is not None:
        out["Trades"] = n_trades
    if turnover_per_rebal is not None:
        out["Turnover per rebalance"] = turnover_per_rebal
    return out


_SIGNED_PCT = {"Cumulative return", "Cumulative return (gross)", "Annualized return", "MDD", "Benchmark cumulative", "Return (Excel definition: P&L / required cash)"}
_PCT = _SIGNED_PCT | {"Annualized volatility", "Win rate", "Turnover per rebalance"}


def _fmt(key: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if key in _PCT:
        return f"{v:+.2%}" if key in _SIGNED_PCT else f"{v:.2%}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def to_markdown(cols: dict[str, dict]) -> str:
    keys: list[str] = []
    for d in cols.values():
        for k in d:
            if k not in keys:
                keys.append(k)
    head = "| Metric | " + " | ".join(cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    rows = ["| " + k + " | " + " | ".join(_fmt(k, d.get(k)) for d in cols.values()) + " |" for k in keys]
    return "\n".join([head, sep, *rows])
