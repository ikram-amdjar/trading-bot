import pandas as pd

from bot.backtest import run_backtest


def test_position_plate_ne_change_pas_le_capital(prices):
    pos = pd.Series(0.0, index=prices.index)
    res = run_backtest(prices, pos, initial_capital=1000, fee=0.001)
    assert (res["equity"] == 1000).all()
    assert res["metrics"]["n_trades"] == 0


def test_pas_de_look_ahead(prices):
    """Une position décidée le dernier jour ne peut pas avoir d'effet : elle serait prise le lendemain."""
    pos = pd.Series(0.0, index=prices.index)
    pos.iloc[-1] = 1.0
    res = run_backtest(prices, pos, initial_capital=1000, fee=0.001)
    assert res["equity"].iloc[-1] == 1000


def test_les_frais_reduisent_le_capital(prices):
    pos = pd.Series(1.0, index=prices.index)
    sans_frais = run_backtest(prices, pos, fee=0.0)["equity"].iloc[-1]
    avec_frais = run_backtest(prices, pos, fee=0.01)["equity"].iloc[-1]
    assert avec_frais < sans_frais


def test_un_trade_long_est_comptabilise(prices):
    pos = pd.Series(0.0, index=prices.index)
    pos.iloc[10:20] = 1.0
    res = run_backtest(prices, pos, fee=0.0)
    assert len(res["trades"]) == 1
    assert res["trades"].iloc[0]["sens"] == "LONG"
    # sans frais, le pnl du trade = rendement du capital sur la période de détention
    assert abs(res["trades"].iloc[0]["pnl_pct"] - (res["equity"].iloc[-1] / 1000 - 1)) < 1e-9
