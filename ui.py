"""Éléments partagés par les pages : paramètres (barre latérale) et calculs mis en cache."""

import pandas as pd
import streamlit as st

from bot.data import load_data
from bot.pipeline import DEFAULT_CFG, prepare, run_approach


def get_cfg():
    return st.session_state.get("cfg", DEFAULT_CFG)


def cfg_key(cfg):
    """Version hashable de la config (clé du cache)."""
    return tuple(sorted(cfg.items()))


def sidebar_settings():
    """Dessine les paramètres globaux et renvoie la configuration."""
    cfg = dict(DEFAULT_CFG)
    with st.sidebar:
        st.markdown("### ⚙️ Paramètres")
        with st.expander("Marché et simulation", expanded=True):
            st.text_input("Actif", "BZ=F — Pétrole Brent", disabled=True)
            st.text_input("Timeframe", "1D (journalier)", disabled=True)
            cfg["start"] = st.date_input("Début du backtest", DEFAULT_CFG["start"])
            cfg["end"] = st.date_input("Fin du backtest", DEFAULT_CFG["end"])
            cfg["capital"] = st.number_input("Capital initial ($)", 100.0, value=1000.0, step=100.0)
            cfg["fee"] = st.number_input("Frais par ordre (%)", 0.0, 1.0, 0.1, step=0.05) / 100
        with st.expander("Paramètres RSI / EMA"):
            cfg["rsi_period"] = st.slider("Période RSI", 5, 30, 14)
            cfg["rsi_buy"] = st.slider("RSI : seuil d'achat (survente)", 10, 50, 30)
            cfg["rsi_sell"] = st.slider("RSI : seuil de vente (surachat)", 50, 90, 70)
            cfg["ema_short"] = st.slider("EMA courte", 5, 50, 20)
            cfg["ema_long"] = st.slider("EMA longue", 20, 200, 50)
        with st.expander("Paramètres ML"):
            cfg["train_years"] = st.slider("Années d'entraînement avant le début", 2, 10, 5)
            cfg["rf_threshold"] = st.slider("Random Forest : seuil de confiance", 0.50, 0.65, 0.55, 0.01)
            cfg["rl_timesteps"] = st.slider("RL : pas d'entraînement", 5000, 50000, 20000, 5000)

    st.session_state["cfg"] = cfg
    return cfg


def validate_cfg(cfg):
    """Retourne un message d'erreur si la configuration est incohérente, sinon None."""
    if cfg["start"] >= cfg["end"]:
        return "La date de début doit être antérieure à la date de fin."
    if cfg["ema_short"] >= cfg["ema_long"]:
        return "L'EMA courte doit être inférieure à l'EMA longue."
    if cfg["rsi_buy"] >= cfg["rsi_sell"]:
        return "Le seuil d'achat RSI doit être inférieur au seuil de vente."
    return None


@st.cache_data(show_spinner="Téléchargement des données (1D)...")
def get_prices(symbol, start, end, train_years):
    """Prix journaliers : de (début - années d'entraînement) jusqu'à la fin du backtest."""
    data_start = pd.Timestamp(start) - pd.DateOffset(years=train_years)
    data_end = pd.Timestamp(end) + pd.Timedelta(days=1)  # la fin est exclue par Yahoo
    return load_data(symbol, data_start, data_end)


def show_data_notice(result):
    """Prévient l'utilisateur si des jours ont été retirés (prix négatif ou nul)."""
    removed = result.get("removed_days", [])
    if removed:
        st.warning(
            "Données nettoyées : jour(s) retiré(s) car prix négatif ou nul : " + ", ".join(removed)
            + ". Les rendements en % n'ont pas de sens avec un prix négatif "
            "(ex. WTI à -37,63 $ le 20/04/2020)."
        )


@st.cache_data(show_spinner=False)
def cached_approach(name, key):
    """Lance une approche (mise en cache : un modèle déjà entraîné n'est pas recalculé)."""
    cfg = dict(key)
    df = get_prices(cfg["symbol"], cfg["start"], cfg["end"], cfg["train_years"])
    train, test = prepare(df, cfg)
    if len(test) < 30:
        raise ValueError("Pas assez de données sur la période de test.")
    result = run_approach(name, train, test, cfg)
    result["removed_days"] = df.attrs.get("removed_days", [])
    return result
