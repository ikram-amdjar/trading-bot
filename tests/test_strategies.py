import pandas as pd

from bot.indicators import build_features
from bot.strategies import (
    ema_positions, rf_positions, rsi_ema_positions, rsi_positions, split_train_test,
)


def test_split_sans_chevauchement(prices):
    feat = build_features(prices)
    train, test = split_train_test(feat, "2022-06-01", "2023-06-01")
    assert train.index.max() < pd.Timestamp("2022-06-01") <= test.index.min()


def test_rsi_achete_en_survente_et_vend_en_surachat():
    feat = pd.DataFrame({"rsi": [50, 25, 40, 60, 75, 60, 20, 50]})
    pos = rsi_positions(feat, rsi_buy=30, rsi_sell=70).tolist()
    assert pos == [0, 1, 1, 1, 0, 0, 1, 1]


def test_ema_long_si_tendance_haussiere():
    feat = pd.DataFrame({"ema_short": [1, 3, 3], "ema_long": [2, 2, 4]})
    assert ema_positions(feat).tolist() == [0, 1, 0]


def test_rsi_ema_exige_les_deux_conditions():
    feat = pd.DataFrame({
        "ema_short": [3, 3, 1, 3], "ema_long": [2, 2, 2, 2], "rsi": [50, 80, 50, 69],
    })
    assert rsi_ema_positions(feat, rsi_sell=70).tolist() == [1, 0, 0, 1]


def test_positions_techniques_sont_0_ou_1(prices):
    feat = build_features(prices)
    for pos in (rsi_positions(feat), ema_positions(feat), rsi_ema_positions(feat)):
        assert set(pos.unique()) <= {0.0, 1.0}


def test_rf_utilise_seulement_le_train(prices):
    """Modifier les prix du test ne doit pas changer le modèle (donc les importances)."""
    feat = build_features(prices)
    train, test = split_train_test(feat, "2022-06-01", "2023-06-01")
    a = rf_positions(train, test)

    prices2 = prices.copy()
    prices2.loc[prices2.index >= "2022-06-01", "close"] *= 3
    train2, test2 = split_train_test(build_features(prices2), "2022-06-01", "2023-06-01")
    b = rf_positions(train2, test2)

    assert (a["importance"].set_index("feature")["importance"]
            == b["importance"].set_index("feature")["importance"]).all()


def test_matrice_de_confusion_coherente_avec_la_precision(prices):
    feat = build_features(prices)
    train, test = split_train_test(feat, "2022-06-01", "2023-06-01")
    out = rf_positions(train, test)
    cm = out["confusion"].values
    assert cm.shape == (2, 2) and cm.sum() > 100
    assert abs((cm[0, 0] + cm[1, 1]) / cm.sum() - out["accuracy"]) < 1e-12
