"""Stratégies techniques : RSI, EMA, RSI + EMA."""

import streamlit as st

from bot.charts import drawdown_chart, equity_chart, metrics_table, signal_chart
from bot.pipeline import TECHNICAL
from ui import cached_approach, cfg_key, get_cfg, show_data_notice

cfg = get_cfg()
st.title("📈 Stratégies techniques")
st.markdown("Trois stratégies basées sur des indicateurs, testées sur le pétrole en données journalières.")

try:
    results = {name: cached_approach(name, cfg_key(cfg)) for name in TECHNICAL}
except Exception as exc:
    st.error(f"Impossible de lancer les stratégies : {exc}")
    st.stop()

first = results["RSI"]
show_data_notice(first)
DESCRIPTIONS = {
    "RSI": (f"**Retour à la moyenne.** Le RSI mesure la vitesse des variations de prix (0 à 100). "
            f"On **achète** quand RSI < {cfg['rsi_buy']} (survente) et on **vend** quand RSI > {cfg['rsi_sell']} (surachat)."),
    "EMA": (f"**Suivi de tendance.** On est **long** tant que l'EMA {cfg['ema_short']} jours est au-dessus "
            f"de l'EMA {cfg['ema_long']} jours (tendance haussière), sinon on reste en cash."),
    "RSI + EMA": (f"**Combinaison.** On est **long** seulement si la tendance est haussière (EMA courte > EMA longue) "
                  f"**et** que le marché n'est pas suracheté (RSI < {cfg['rsi_sell']}). L'EMA donne la direction, le RSI évite d'acheter trop haut."),
}
FLAGS = {"RSI": (True, False), "EMA": (False, True), "RSI + EMA": (True, True)}

tabs = st.tabs(["RSI", "EMA", "RSI + EMA", "Comparaison"])

for tab, name in zip(tabs[:3], TECHNICAL):
    with tab:
        res = results[name]
        m = res["metrics"]
        st.markdown(DESCRIPTIONS[name])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Capital final", f"{res['equity'].iloc[-1]:,.0f} $")
        c2.metric("Rendement", f"{m['rendement_total']:+.1%}")
        c3.metric("Sharpe", f"{m['sharpe']:.2f}")
        c4.metric("Drawdown max", f"{m['max_drawdown']:.1%}")

        show_rsi, show_ema = FLAGS[name]
        st.subheader("Indicateurs et signaux" if name == "RSI + EMA" else
                     "RSI et signaux" if show_rsi else "EMA et signaux")
        st.plotly_chart(signal_chart(res, cfg, show_rsi=show_rsi, show_ema=show_ema))

        st.subheader("Capital vs Buy & Hold")
        st.plotly_chart(equity_chart({name: res["equity"]}, res["bench_equity"], height=320))

        with st.expander(f"Trades ({m['n_trades']})"):
            if res["trades"].empty:
                st.write("Aucun trade sur la période.")
            else:
                shown = res["trades"].copy()
                shown["pnl_pct"] = shown["pnl_pct"].map("{:+.2%}".format)
                st.dataframe(shown, hide_index=True)

with tabs[3]:
    st.subheader("Comparaison des 3 stratégies")
    st.plotly_chart(equity_chart({n: r["equity"] for n, r in results.items()}, first["bench_equity"]))
    metrics = {n: r["metrics"] for n, r in results.items()}
    metrics["Buy & Hold"] = first["bench_metrics"]
    st.dataframe(metrics_table(metrics))
    st.subheader("Drawdown")
    st.plotly_chart(drawdown_chart({n: r["equity"] for n, r in results.items()}))
    best = max(results, key=lambda n: results[n]["metrics"]["sharpe"])
    st.caption(f"Meilleur Sharpe sur la période : **{best}**. Compare toujours avec le Buy & Hold : "
               "une stratégie qui ne le bat pas (ou ne réduit pas le risque) n'apporte rien.")
