import numpy as np
import pandas as pd
import pytest

from ga_strategy.ga import Params, simulate

P = Params(mfi_lo=0, mfi_hi=100, bbw_lo=0.0, pctb_lo=0.5,
           first_buy=1, after_buy=0, first_sell=1, after_sell=1, K=1, N=4)


def _df():
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=5),
        "price": [100.0, 102.0, 104.0, 103.0, 101.0],
        "open":  [ 99.0, 101.0, 103.0, 105.0, 102.0],
        "mfi": [50.0] * 5, "bb_width": [0.1] * 5,
        "bb_pctb": [0.9, 0.9, 0.1, 0.1, 0.1],
    })


def test_same_close_uses_signal_day_close():
    r = simulate(_df(), P, execution="same_close")
    assert list(r["trade"]) == [1, 0, -1, 0, 0]
    assert r["pnl"].iloc[-1] == pytest.approx(104 - 100)


def test_next_open_shifts_one_day():
    r = simulate(_df(), P, execution="next_open")
    assert list(r["trade"]) == [0, 1, 0, -1, 0]
    assert r["pnl"].iloc[-1] == pytest.approx(105 - 101)


def test_cost_reduces_pnl_by_round_trip():
    base = simulate(_df(), P, execution="same_close", cost=0.0)["pnl"].iloc[-1]
    c = 0.001
    with_cost = simulate(_df(), P, execution="same_close", cost=c)["pnl"].iloc[-1]
    assert with_cost == pytest.approx(base - c * (100 + 104))
