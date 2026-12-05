"""Stratégies. Chacune produit une position par jour : 1 = long, 0 = cash (long-only).

Les modèles (Random Forest, RL) sont entraînés UNIQUEMENT sur les données antérieures
à la date de début du backtest, puis appliqués à la période de test.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from bot.indicators import FEATURE_COLUMNS


def split_train_test(feat, start, end):
    """Entraînement : avant `start`. Test : entre `start` et `end`."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return feat[feat.index < start], feat[(feat.index >= start) & (feat.index <= end)]


# ------------------------------------------------------------------ Stratégies techniques
def rsi_positions(feat, rsi_buy=30, rsi_sell=70):
    """RSI (retour à la moyenne) : achète en survente (RSI < seuil), vend en surachat."""
    holding, values = 0.0, []
    for rsi in feat["rsi"]:
        if pd.isna(rsi):
            holding = 0.0
        elif holding == 0.0 and rsi < rsi_buy:
            holding = 1.0
        elif holding == 1.0 and rsi > rsi_sell:
            holding = 0.0
        values.append(holding)
    return pd.Series(values, index=feat.index)


def ema_positions(feat):
    """EMA (suivi de tendance) : long tant que l'EMA courte est au-dessus de l'EMA longue."""
    return (feat["ema_short"] > feat["ema_long"]).astype(float)


def rsi_ema_positions(feat, rsi_sell=70):
    """RSI + EMA : long si la tendance est haussière (EMA) ET le marché n'est pas en surachat (RSI)."""
    trend_up = feat["ema_short"] > feat["ema_long"]
    not_overbought = feat["rsi"] < rsi_sell
    return (trend_up & not_overbought).astype(float)


# ------------------------------------------------------------------ Random Forest
def rf_positions(train, test, threshold=0.55, n_estimators=200, max_depth=5, seed=42):
    """Random Forest : prédit si le cours monte le lendemain ; long si probabilité > seuil."""
    # La cible est calculée à l'intérieur de `train` : aucun prix du test n'est utilisé
    next_ret = train["close"].shift(-1) / train["close"] - 1
    data = train[FEATURE_COLUMNS].copy()
    data["y"] = (next_ret > 0).astype(int)
    data = data[next_ret.notna()].dropna()
    if len(data) < 100:
        raise ValueError("Pas assez de données d'entraînement (augmente les années d'entraînement).")

    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5,
        random_state=seed, n_jobs=-1,
    )
    model.fit(data[FEATURE_COLUMNS], data["y"])

    x_test = test[FEATURE_COLUMNS]
    valid = x_test.notna().all(axis=1)
    proba = pd.Series(0.5, index=test.index)
    if valid.any():
        proba[valid] = model.predict_proba(x_test[valid])[:, 1]

    positions = (proba > threshold).astype(float)

    # Qualité de prédiction sur le test (information seulement, non utilisée pour trader)
    evaluated = valid.iloc[:-1]                     # jours où les features existent et où le lendemain est connu
    actual_up = (test["close"].shift(-1) > test["close"]).iloc[:-1][evaluated]
    pred_up = (proba > 0.5).iloc[:-1][evaluated]

    # Matrice de confusion : lignes = réalité, colonnes = prédiction (baisse, hausse)
    confusion = pd.DataFrame(
        np.array([
            [(~actual_up & ~pred_up).sum(), (~actual_up & pred_up).sum()],
            [(actual_up & ~pred_up).sum(), (actual_up & pred_up).sum()],
        ]),
        index=["Réel : baisse", "Réel : hausse"],
        columns=["Prédit : baisse", "Prédit : hausse"],
    )
    importance = pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}
    ).sort_values("importance")

    return {
        "positions": positions,
        "accuracy": float((actual_up == pred_up).mean()),
        "baseline": float(max(actual_up.mean(), 1 - actual_up.mean())),
        "confusion": confusion,
        "importance": importance,
    }
