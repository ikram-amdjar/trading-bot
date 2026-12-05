"""Téléchargement des données de marché (Yahoo Finance)."""

import pandas as pd
import yfinance as yf


def remove_invalid_prices(df):
    """Retire les jours où un prix OHLC est <= 0.

    Exemple : le WTI (CL=F) a clôturé à -37,63 $ le 20/04/2020. Un rendement en % n'a pas de sens
    avec un prix négatif (-306 % ce jour-là, puis un signe inversé le lendemain). Retourne
    (DataFrame nettoyé, dates retirées).
    """
    valid = (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    return df[valid], df.index[~valid]


def load_data(symbol, start, end, interval="1d"):
    """Retourne un DataFrame OHLCV indexé par date (colonnes en minuscules).

    interval="1d" : une bougie par jour (timeframe journalier).
    """
    raw = yf.download(
        symbol, start=start, end=end, interval=interval, auto_adjust=True, progress=False
    )
    if raw.empty:
        raise ValueError(f"Aucune donnée trouvée pour {symbol}.")

    # yfinance renvoie parfois des colonnes à deux niveaux (Price, Ticker)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df.dropna(subset=["close"])
    df["open"] = df["open"].fillna(df["close"])

    df, removed = remove_invalid_prices(df)
    df.attrs["removed_days"] = [d.strftime("%Y-%m-%d") for d in removed]
    return df
