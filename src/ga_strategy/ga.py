from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]
    pos = mf.where(tp > tp.shift(1), 0.0).rolling(n).sum()
    neg = mf.where(tp < tp.shift(1), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> tuple[pd.Series, pd.Series]:
    m = close.rolling(n).mean()
    s = close.rolling(n).std(ddof=0)
    up, lo = m + k * s, m - k * s
    return (up - lo) / m, (close - lo) / (up - lo)


@dataclass
class Params:
    mfi_lo: float
    mfi_hi: float
    bbw_lo: float
    pctb_lo: float
    first_buy: int
    after_buy: int
    first_sell: int
    after_sell: int
    K: int
    N: int
    bbw_hi: float = 1.0
    init_cash: float = 0.0


BOUNDS = {
    "mfi_lo": (20, 90), "mfi_hi": (20, 90), "bbw_lo": (0.01, 0.2), "pctb_lo": (-0.2, 0.8),
    "first_buy": (1, 20), "after_buy": (0, 10), "first_sell": (1, 20), "after_sell": (1, 10),
    "K": (1, 5), "N": (1, 4),
}
INT_KEYS = {"first_buy", "after_buy", "first_sell", "after_sell", "K", "N"}

EXCEL_SOLUTION = Params(
    mfi_lo=32.35968852991223, mfi_hi=50.066213253916345,
    bbw_lo=0.11663104606635452, pctb_lo=0.21639738083649301,
    first_buy=1, after_buy=0, first_sell=1, after_sell=1, K=2, N=3)


def _signal(mfi_v, bbw_v, pctb_v, p: Params) -> np.ndarray:
    s = ((mfi_v <= p.mfi_hi).astype(int) + (mfi_v >= p.mfi_lo).astype(int)
         + ((bbw_v >= p.bbw_lo) & (bbw_v <= p.bbw_hi)).astype(int) + (pctb_v >= p.pctb_lo).astype(int))
    return (s >= p.N).astype(int)


def _decide(P: np.ndarray, p: Params) -> np.ndarray:
    R = np.zeros(len(P))
    q, prevP, pos, prevR = 0, 0, 0.0, 0.0
    for t in range(len(P)):
        q = q + 1 if P[t] == prevP else 1
        if q >= p.K:
            r = (p.first_buy if pos == 0 else p.after_buy) if P[t] > 0 else -min(p.after_sell if prevR < 0 else p.first_sell, pos)
        else:
            r = 0
        pos += r
        R[t] = r
        prevP, prevR = P[t], r
    return R


def _account(R, px, close, init_cash: float, cost: float, keep_rows: bool):
    n = len(R)
    rows = np.zeros((n, 5)) if keep_rows else None
    pos = v = y = loan = prevX = 0.0
    cash = init_cash
    for t in range(n):
        r = R[t]
        pos += r
        ab = r * px[t] * (1 + cost) if r > 0 else 0.0
        ac = max(ab - cash, 0.0)
        cash = cash + ac - ab + prevX
        x = -r * px[t] * (1 - cost) if r < 0 else 0.0
        v += ab; y += x; loan += ac
        if keep_rows:
            rows[t] = (r, pos, v, y, loan)
        prevX = x
    if not keep_rows:
        pnl = pos * close[-1] + y - v
        return pnl / loan if loan else 0.0
    return rows


def _prepare(df: pd.DataFrame, p: Params, execution: str):
    close = df["price"].to_numpy(float)
    P = _signal(df["mfi"].to_numpy(float), df["bb_width"].to_numpy(float), df["bb_pctb"].to_numpy(float), p)
    R = _decide(P, p)
    if execution == "same_close":
        return P, R, close, close
    if execution == "next_open":
        R_exec = np.r_[0.0, R[:-1]]
        return P, R_exec, df["open"].to_numpy(float), close
    raise ValueError(execution)


def simulate(df: pd.DataFrame, p: Params, *, execution: str = "same_close", cost: float = 0.0) -> pd.DataFrame:
    P, R, px, close = _prepare(df, p, execution)
    rows = _account(R, px, close, p.init_cash, cost, keep_rows=True)
    R, S, V, Y, AD = rows.T
    AE = S * close + Y - V
    AF = np.divide(AE, AD, out=np.zeros(len(close)), where=AD != 0)
    return pd.DataFrame({"date": df["date"].to_numpy(), "price": close, "signal": P, "trade": R,
                         "position": S, "pnl": AE, "needed_cash": AD, "return_rate": AF})


def evaluate(df: pd.DataFrame, p: Params, *, execution: str = "same_close", cost: float = 0.0) -> dict:
    res = simulate(df, p, execution=execution, cost=cost)
    capital = res["needed_cash"].iloc[-1]
    equity = capital + res["pnl"] if capital > 0 else pd.Series(np.ones(len(res)))
    return {
        "return_rate": float(res["return_rate"].iloc[-1]),
        "pnl": float(res["pnl"].iloc[-1]),
        "needed_cash": float(capital),
        "n_buys": int((res["trade"] > 0).sum()),
        "n_sells": int((res["trade"] < 0).sum()),
        "max_position": float(res["position"].max()),
        "daily_returns": equity.pct_change().fillna(0.0),
        "result": res,
    }


def _decode(x: np.ndarray) -> Params:
    d = {}
    for (k, (lo, hi)), v in zip(BOUNDS.items(), x):
        v = float(np.clip(v, lo, hi))
        d[k] = int(round(v)) if k in INT_KEYS else v
    return Params(**d)


def optimize(df: pd.DataFrame, *, execution: str = "same_close", cost: float = 0.0,
             pop: int = 60, gens: int = 80, elite: int = 4, mut_rate: float = 0.2,
             seed: int = 0) -> tuple[Params, float, list[float]]:
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in BOUNDS.values()], float)
    hi = np.array([b[1] for b in BOUNDS.values()], float)
    close = df["price"].to_numpy(float)
    ind = (df["mfi"].to_numpy(float), df["bb_width"].to_numpy(float), df["bb_pctb"].to_numpy(float))
    opens = df["open"].to_numpy(float) if execution == "next_open" else close

    def fit(x):
        p = _decode(x)
        R = _decide(_signal(*ind, p), p)
        if execution == "next_open":
            R = np.r_[0.0, R[:-1]]
        return _account(R, opens, close, p.init_cash, cost, keep_rows=False)

    X = rng.uniform(lo, hi, size=(pop, len(lo)))
    f = np.array([fit(x) for x in X])
    history = []
    for _ in range(gens):
        order = np.argsort(-f)
        X, f = X[order], f[order]
        history.append(float(f[0]))
        children = [X[i].copy() for i in range(elite)]
        while len(children) < pop:
            a, b = (X[min(rng.integers(0, pop, 3))] for _ in range(2))
            child = np.where(rng.random(len(lo)) < 0.5, a, b)
            m = rng.random(len(lo)) < mut_rate
            children.append(np.clip(child + m * rng.normal(0, 0.1 * (hi - lo)), lo, hi))
        X = np.array(children)
        f = np.array([fit(x) for x in X])
    best = int(np.argmax(f))
    history.append(float(f[best]))
    return _decode(X[best]), float(f[best]), history


def params_table(ps: dict[str, Params]) -> pd.DataFrame:
    return pd.DataFrame({k: {kk: vv for kk, vv in asdict(v).items() if kk in BOUNDS} for k, v in ps.items()})
