"""Moteur de backtest unique, utilisé par les trois stratégies.

Règle anti look-ahead : une position décidée à la clôture du jour t
est prise à l'OUVERTURE du jour t+1. Les frais sont payés à chaque changement
de position (proportionnels au montant échangé).
"""

import pandas as pd

from bot.metrics import compute_metrics


def run_backtest(test_df, positions, initial_capital=1000.0, fee=0.001):
    """Simule une stratégie à partir d'une série de positions (+1 long, 0 cash, -1 short).

    test_df   : DataFrame OHLC de la période de test
    positions : position décidée à la clôture de chaque jour
    """
    close = test_df["close"]
    open_ = test_df["open"].fillna(close)
    s = positions.reindex(test_df.index).fillna(0.0)

    p = s.shift(1).fillna(0.0)          # position tenue pendant la journée t
    p_before = p.shift(1).fillna(0.0)   # position tenue la veille
    overnight = (open_ / close.shift(1) - 1).fillna(0.0)   # clôture t-1 -> ouverture t
    intraday = close / open_ - 1                           # ouverture t -> clôture t
    turnover = (p - p_before).abs()

    strat_ret = p_before * overnight + p * intraday - fee * turnover
    # Garde-fou : sans levier, on ne peut pas perdre plus que 100 % du capital
    strat_ret = strat_ret.clip(lower=-1.0)
    equity = initial_capital * (1 + strat_ret).cumprod()

    bench_ret = close.pct_change().fillna(0.0)
    bench_equity = initial_capital * (1 + bench_ret).cumprod()

    trades = _extract_trades(p, equity, open_, close, initial_capital)

    return {
        "equity": equity,
        "bench_equity": bench_equity,
        "position": p,
        "trades": trades,
        "metrics": compute_metrics(equity, strat_ret, trades, p, initial_capital),
        "bench_metrics": compute_metrics(
            bench_equity, bench_ret, trades.iloc[0:0], pd.Series(1.0, index=close.index),
            initial_capital,
        ),
    }


def _extract_trades(p, equity, open_, close, initial_capital):
    """Liste des trades. pnl_pct est calculé sur la courbe de capital (frais inclus)."""
    equity_before = equity.shift(1).fillna(initial_capital)
    dates = p.index
    rows = []
    prev, entry_i = 0.0, None

    for i in range(len(p)):
        cur = p.iloc[i]
        if cur == prev:
            continue
        if prev != 0:  # fermeture du trade en cours à l'ouverture du jour i
            rows.append(_trade_row(prev, entry_i, i, dates, open_, open_, equity, equity_before))
        if cur != 0:
            entry_i = i
        prev = cur

    if prev != 0:  # trade encore ouvert à la fin : valorisé à la dernière clôture
        last = len(p) - 1
        rows.append(_trade_row(prev, entry_i, last, dates, open_, close, equity, equity_before))

    cols = ["sens", "entree", "sortie", "prix_entree", "prix_sortie", "pnl_pct"]
    return pd.DataFrame(rows, columns=cols)


def _trade_row(side, entry_i, exit_i, dates, entry_prices, exit_prices, equity, equity_before):
    return {
        "sens": "LONG" if side > 0 else "SHORT",
        "entree": dates[entry_i],
        "sortie": dates[exit_i],
        "prix_entree": float(entry_prices.iloc[entry_i]),
        "prix_sortie": float(exit_prices.iloc[exit_i]),
        "pnl_pct": float(equity.iloc[exit_i] / equity_before.iloc[entry_i] - 1),
    }
