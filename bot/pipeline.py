"""Enchaîne : features -> split train/test -> stratégie -> backtest."""

from datetime import date

from bot.backtest import run_backtest
from bot.indicators import build_features
from bot.strategies import (
    ema_positions, rf_positions, rsi_ema_positions, rsi_positions, split_train_test,
)

APPROACHES = ["RSI", "EMA", "RSI + EMA", "Random Forest", "RL (PPO)"]
TECHNICAL = ["RSI", "EMA", "RSI + EMA"]
ML = ["Random Forest", "RL (PPO)"]

DEFAULT_CFG = {
    "symbol": "BZ=F",
    "start": date(2018, 1, 1),
    "end": date(2023, 12, 31),
    "train_years": 5,
    "capital": 1000.0,
    "fee": 0.001,
    "rsi_period": 14,
    "rsi_buy": 30,
    "rsi_sell": 70,
    "ema_short": 20,
    "ema_long": 50,
    "rf_threshold": 0.55,
    "rl_timesteps": 20000,
}


def prepare(df, cfg):
    """Calcule les features sur tout l'historique puis sépare entraînement / test."""
    feat = build_features(df, cfg["ema_short"], cfg["ema_long"], cfg["rsi_period"])
    return split_train_test(feat, cfg["start"], cfg["end"])


def run_approach(name, train, test, cfg):
    """Lance une approche et son backtest. Renvoie le résultat du backtest + `test` + `extra`."""
    extra = {}
    if name == "RSI":
        positions = rsi_positions(test, cfg["rsi_buy"], cfg["rsi_sell"])
    elif name == "EMA":
        positions = ema_positions(test)
    elif name == "RSI + EMA":
        positions = rsi_ema_positions(test, cfg["rsi_sell"])
    elif name == "Random Forest":
        extra = rf_positions(train, test, threshold=cfg["rf_threshold"])
        positions = extra["positions"]
    elif name == "RL (PPO)":
        from bot.rl import rl_positions
        extra = rl_positions(train, test, fee=cfg["fee"], timesteps=cfg["rl_timesteps"])
        positions = extra["positions"]
    else:
        raise ValueError(f"Approche inconnue : {name}")

    result = run_backtest(test, positions, cfg["capital"], cfg["fee"])
    result["test"] = test
    result["extra"] = extra
    return result
