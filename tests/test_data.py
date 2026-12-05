import pandas as pd

from bot.backtest import run_backtest
from bot.data import remove_invalid_prices


def _wti_avril_2020():
    """Reproduit le cas du WTI : 18,27 $ -> -37,63 $ -> 10,01 $."""
    idx = pd.bdate_range("2020-04-15", periods=6)
    close = [20.0, 19.0, 18.27, -37.63, 10.01, 13.0]
    open_ = [20.5, 19.5, 18.5, 17.73, 20.0, 11.0]
    return pd.DataFrame({"open": open_, "high": [max(o, c) + 1 for o, c in zip(open_, close)],
                         "low": [min(o, c) - 1 for o, c in zip(open_, close)],
                         "close": close, "volume": 1e5}, index=idx)


def test_les_prix_negatifs_sont_retires():
    df, removed = remove_invalid_prices(_wti_avril_2020())
    assert len(removed) == 1 and removed[0] == pd.Timestamp("2020-04-20")
    assert (df[["open", "high", "low", "close"]] > 0).all().all()


def test_drawdown_jamais_sous_moins_100_pct_apres_nettoyage_ou_non():
    brut = _wti_avril_2020()
    propre, _ = remove_invalid_prices(brut)
    for df in (brut, propre):                      # même sur données brutes, le garde-fou tient
        pos = pd.Series(1.0, index=df.index)
        eq = run_backtest(df, pos, 1000, 0.0)["equity"]
        assert (eq >= 0).all()
        assert (eq / eq.cummax() - 1).min() >= -1.0
