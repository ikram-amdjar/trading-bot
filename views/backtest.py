"""Backtest : sélection des approches et comparaison."""

import streamlit as st

from bot.charts import drawdown_chart, equity_chart, metrics_table, signal_chart
from bot.pipeline import APPROACHES
from ui import cached_approach, cfg_key, get_cfg, show_data_notice

cfg = get_cfg()
st.title("🧪 Backtest")
st.markdown(f"Teste les approches de ton choix sur **{cfg['symbol']}**, du **{cfg['start']}** au **{cfg['end']}** "
            f"(données journalières), avec un capital de {cfg['capital']:,.0f} $ et {cfg['fee']:.2%} de frais par ordre.")

st.subheader("Sélection des approches")
chosen = st.multiselect("Approches à tester", APPROACHES, default=APPROACHES)
st.caption("Le NLP n'apparaît pas ici : il n'existe pas d'historique de news 2018-2023 (voir la page NLP).")

if st.button("Lancer le backtest", type="primary"):
    if not chosen:
        st.error("Choisis au moins une approche.")
    else:
        results = {}
        for name in chosen:
            try:
                with st.spinner(f"{name} : calcul en cours..."):
                    results[name] = cached_approach(name, cfg_key(cfg))
            except ModuleNotFoundError:
                st.warning(f"{name} : installe stable-baselines3 (pip install -r requirements.txt).")
            except Exception as exc:
                st.warning(f"{name} : {exc}")
        st.session_state["bt_results"] = results

results = st.session_state.get("bt_results")
if not results:
    st.info("Sélectionne les approches puis clique sur « Lancer le backtest ».")
    st.stop()

first = next(iter(results.values()))
show_data_notice(first)
curves = {n: r["equity"] for n, r in results.items()}

st.subheader("Résultats")
st.plotly_chart(equity_chart(curves, first["bench_equity"]))
metrics = {n: r["metrics"] for n, r in results.items()}
metrics["Buy & Hold"] = first["bench_metrics"]
st.dataframe(metrics_table(metrics))
st.plotly_chart(drawdown_chart(curves))

st.subheader("Détail d'une approche")
name = st.selectbox("Approche", list(results))
res = results[name]
st.plotly_chart(signal_chart(res, cfg, show_rsi=name in ("RSI", "RSI + EMA"),
                             show_ema=name in ("EMA", "RSI + EMA"), height=520))
if not res["trades"].empty:
    shown = res["trades"].copy()
    shown["pnl_pct"] = shown["pnl_pct"].map("{:+.2%}".format)
    with st.expander(f"Trades ({len(shown)})"):
        st.dataframe(shown, hide_index=True)
