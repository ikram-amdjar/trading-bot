"""Page d'accueil : présentation du projet."""

import streamlit as st

from ui import get_cfg

cfg = get_cfg()

st.title("🛢️ Oil Trading Bot")
st.caption("Système de backtesting algorithmique sur le pétrole")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Actif", cfg["symbol"])
c2.metric("Période de backtest", f"{cfg['start'].year} – {cfg['end'].year}")
c3.metric("Timeframe", "1D")
c4.metric("Capital initial", f"{cfg['capital']:,.0f} $")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("À propos")
    st.markdown("""
Ce projet simule des stratégies de trading sur le marché du pétrole (**Brent**, `BZ=F`)
et les compare sur une même période, avec les mêmes frais, au simple fait de **détenir l'actif**
(*Buy & Hold*).

**Approches testées**
- **RSI** : achète quand le marché est survendu, vend quand il est suracheté
- **EMA** : suit la tendance avec deux moyennes mobiles exponentielles
- **RSI + EMA** : tendance haussière confirmée par un RSI non suracheté
- **Random Forest** : modèle de ML qui prédit si le cours monte le lendemain
- **RL (PPO)** : agent qui apprend par essais/erreurs quand être investi
- **NLP** : sentiment des news pétrole (signal du jour)
""")

with right:
    st.subheader("Navigation")
    st.page_link("views/strategies.py", label="Stratégies : RSI, EMA, RSI + EMA", icon="📈")
    st.page_link("views/ml.py", label="ML : Random Forest et RL", icon="🤖")
    st.page_link("views/nlp.py", label="NLP : sentiment des news", icon="📰")
    st.page_link("views/backtest.py", label="Backtest : sélection des approches", icon="🧪")

st.divider()
st.subheader("Méthode")
a, b, c, d = st.columns(4)
a.markdown("**1. Données**  \nPrix journaliers Yahoo Finance")
b.markdown("**2. Indicateurs**  \nRSI, EMA, MACD, rendements")
c.markdown("**3. Signaux**  \nRègles, ML ou RL → long / cash")
d.markdown("**4. Backtest**  \nFrais, capital, métriques")

st.info(
    "**Sans fuite de données** : les modèles ML sont entraînés uniquement sur les années *avant* "
    "le début du backtest. Un signal calculé à la clôture du jour *t* est exécuté à l'ouverture du jour *t+1*."
)
st.caption("Projet académique de trading algorithmique. Un backtest ne garantit pas la performance future.")
