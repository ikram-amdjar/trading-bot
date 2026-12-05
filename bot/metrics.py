"""Métriques de performance."""

import numpy as np

TRADING_DAYS = 252


def compute_metrics(equity, returns, trades, position, initial_capital):
    """Calcule les métriques à partir de la courbe de capital et des rendements."""
    total_return = equity.iloc[-1] / initial_capital - 1
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    std = returns.std()
    has_std = bool(std) and not np.isnan(std)
    sharpe = returns.mean() / std * np.sqrt(TRADING_DAYS) if has_std else 0.0
    drawdown = equity / equity.cummax() - 1
    win_rate = float((trades["pnl_pct"] > 0).mean()) if len(trades) > 0 else 0.0

    return {
        "rendement_total": float(total_return),
        "rendement_annuel": float((1 + total_return) ** (1 / years) - 1),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "volatilite": float(std * np.sqrt(TRADING_DAYS)) if has_std else 0.0,
        "n_trades": int(len(trades)),
        "win_rate": win_rate,
        "exposition": float((position != 0).mean()),
    }
