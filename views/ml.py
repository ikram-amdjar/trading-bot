"""Machine Learning : Random Forest (supervisé) et RL (par renforcement)."""

import streamlit as st

from bot.charts import COLORS, confusion_chart, equity_chart, metrics_table
from bot.pipeline import ML
import plotly.graph_objects as go
from ui import cached_approach, cfg_key, get_cfg, show_data_notice

cfg = get_cfg()
st.title("🤖 Machine Learning")

left, right = st.columns(2)
with left:
    st.markdown("""
**Random Forest (apprentissage supervisé)**  
Le modèle apprend, sur le passé, à prédire si le cours **monte demain** à partir des indicateurs
(rendements, volatilité, RSI, écart aux EMA, MACD). On est long si la probabilité de hausse dépasse le seuil.
""")
with right:
    st.markdown("""
**RL / PPO (apprentissage par renforcement)**  
Un agent choisit chaque jour entre **cash** et **long**. Il est récompensé par le rendement obtenu
(moins les frais) et apprend, par essais et erreurs, une politique de trading.
""")
st.markdown("""
| Modèle | Indicateurs d'évaluation |
|---|---|
| Random Forest (RF) | Matrice de confusion, précision, importance des features |
| Reinforcement Learning (RL) | Rendement total, Sharpe Ratio, Max Drawdown |
""")
st.caption(f"Entraînement sur les {cfg['train_years']} années avant {cfg['start']}, test sur {cfg['start']} → {cfg['end']}.")

if st.button("Entraîner et comparer", type="primary"):
    results = {}
    for name in ML:
        try:
            with st.spinner(f"{name} : entraînement en cours..."):
                results[name] = cached_approach(name, cfg_key(cfg))
        except ModuleNotFoundError:
            st.warning(f"{name} : installe stable-baselines3 (pip install -r requirements.txt).")
        except Exception as exc:
            st.warning(f"{name} : {exc}")
    st.session_state["ml_results"] = results

results = st.session_state.get("ml_results")
if not results:
    st.info("Clique sur « Entraîner et comparer » pour lancer les deux modèles.")
    st.stop()

first = next(iter(results.values()))
show_data_notice(first)

st.subheader("Comparaison")
st.plotly_chart(equity_chart({n: r["equity"] for n, r in results.items()}, first["bench_equity"]))
metrics = {n: r["metrics"] for n, r in results.items()}
metrics["Buy & Hold"] = first["bench_metrics"]
st.dataframe(metrics_table(metrics))

if "Random Forest" in results:
    extra = results["Random Forest"]["extra"]
    st.subheader("Random Forest : qualité de la prédiction")
    c1, c2 = st.columns(2)
    c1.metric("Précision sur la période de test", f"{extra['accuracy']:.1%}")
    c2.metric("Référence : toujours prédire la classe majoritaire", f"{extra['baseline']:.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Matrice de confusion** (jours de la période de test)")
        st.plotly_chart(confusion_chart(extra["confusion"]))
        st.caption("Diagonale = bonnes prédictions. Hors diagonale = erreurs. Prédiction = hausse si "
                   "probabilité > 50 % (le seuil de trading, lui, est plus strict).")
    with right:
        imp = extra["importance"]
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                               marker_color=COLORS["Random Forest"]))
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          height=320, margin=dict(l=10, r=10, t=30, b=10), title="Importance des features")
        st.plotly_chart(fig)
    st.caption("Prédire la direction du lendemain est très difficile : une précision proche de 50 % est normale. "
               "Si elle ne dépasse pas la référence, le modèle n'apporte pas d'information.")

if "RL (PPO)" in results:
    st.subheader("RL : performance de l'agent")
    m = results["RL (PPO)"]["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rendement total", f"{m['rendement_total']:+.1%}")
    c2.metric("Sharpe Ratio", f"{m['sharpe']:.2f}")
    c3.metric("Max Drawdown", f"{m['max_drawdown']:.1%}")
    d1, d2, d3 = st.columns(3)
    d1.metric("Trades", m["n_trades"])
    d2.metric("Exposition (jours investis)", f"{m['exposition']:.0%}")
    d3.metric("Win rate", f"{m['win_rate']:.0%}")
    st.caption("Le RL n'a pas de « bonne réponse » à comparer (pas de matrice de confusion) : on le juge sur sa "
               "performance. Il est instable : le résultat change selon la graine et le nombre de pas d'entraînement.")
