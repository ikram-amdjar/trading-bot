"""Indicateurs techniques (RSI, EMA, MACD) et features. Tout est causal : seul le passé est utilisé."""

import numpy as np

# Features utilisées par le Random Forest et l'agent RL
FEATURE_COLUMNS = [
    "ret_1", "ret_5", "ret_10", "vol_10",
    "dist_ema_long", "ema_ratio", "macd_diff", "rsi",
]


def compute_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    return rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def compute_macd(close, fast=12, slow=26, signal=9):
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    return macd, macd.ewm(span=signal, adjust=False).mean()


def build_features(df, ema_short=20, ema_long=50, rsi_period=14):
    """Ajoute les indicateurs et les features au DataFrame OHLCV."""
    out = df.copy()
    close = out["close"]

    out["ema_short"] = close.ewm(span=ema_short, min_periods=ema_short, adjust=False).mean()
    out["ema_long"] = close.ewm(span=ema_long, min_periods=ema_long, adjust=False).mean()
    out["rsi"] = compute_rsi(close, rsi_period)
    macd, macd_signal = compute_macd(close)

    # Features "ML" : tout est relatif (pas de prix brut) pour rester stationnaire
    out["ret_1"] = close.pct_change(1)
    out["ret_5"] = close.pct_change(5)
    out["ret_10"] = close.pct_change(10)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["dist_ema_long"] = close / out["ema_long"] - 1
    out["ema_ratio"] = out["ema_short"] / out["ema_long"] - 1
    out["macd_diff"] = (macd - macd_signal) / close

    return out.replace([np.inf, -np.inf], np.nan)
