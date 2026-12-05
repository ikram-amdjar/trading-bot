"""NLP : sentiment des news pétrole."""

import plotly.graph_objects as go
import streamlit as st

from bot.nlp import load_news, to_signal

st.title("📰 NLP : sentiment des news")
st.markdown(
    "Cette page analyse le sentiment des **news pétrole récentes** (flux RSS) avec TextBlob. "
    "Score moyen au-dessus du seuil d'achat → **BUY**, sous le seuil de vente → **SELL**, sinon **HOLD**."
)
st.info(
    "Les flux RSS ne donnent que les news récentes : il n'existe pas d'historique de news 2018-2023 "
    "dans cette source. Ce signal n'est donc **pas backtesté** : c'est un signal « du jour »."
)

c1, c2 = st.columns(2)
buy_threshold = c1.slider("Seuil BUY", 0.01, 0.50, 0.10, 0.01)
sell_threshold = c2.slider("Seuil SELL", -0.50, -0.01, -0.10, 0.01)

if st.button("Charger les news et analyser", type="primary"):
    with st.spinner("Récupération des flux RSS et analyse du sentiment..."):
        st.session_state["nlp"] = load_news()

if "nlp" not in st.session_state:
    st.info("Clique sur le bouton pour charger les news.")
    st.stop()

news, errors = st.session_state["nlp"]
for err in errors:
    st.warning(f"Flux indisponible : {err}")
if news.empty:
    st.error("Aucun article pétrole récupéré (flux indisponibles ou réseau bloqué). Aucune donnée n'est inventée.")
    st.stop()

score = float(news["polarity"].mean())
signal = to_signal(score, buy_threshold, sell_threshold)

m1, m2, m3 = st.columns(3)
m1.metric("Score moyen", f"{score:+.3f}")
m2.metric("Signal", signal)
m3.metric("Articles analysés", len(news))

gauge = go.Figure(go.Indicator(
    mode="gauge+number", value=score, number={"valueformat": ".3f"},
    title={"text": "Sentiment pétrole"},
    gauge={
        "axis": {"range": [-1, 1]}, "bar": {"color": "#e6e6e6"},
        "steps": [
            {"range": [-1, sell_threshold], "color": "#c0392b"},
            {"range": [sell_threshold, buy_threshold], "color": "#3a4252"},
            {"range": [buy_threshold, 1], "color": "#27ae60"},
        ],
    },
))
gauge.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=300,
                    margin=dict(l=20, r=20, t=60, b=10))
st.plotly_chart(gauge)

st.subheader("Articles analysés")
table = news[["published", "source", "title", "polarity"]].copy()
table["published"] = table["published"].dt.strftime("%Y-%m-%d %H:%M")
table["Sentiment"] = table["polarity"].apply(
    lambda v: "🟢 Positif" if v > buy_threshold else "🔴 Négatif" if v < sell_threshold else "⚪ Neutre")
table["polarity"] = table["polarity"].round(3)
table.columns = ["Date", "Source", "Titre", "Score", "Sentiment"]
st.dataframe(table, hide_index=True)

hist = go.Figure(go.Histogram(x=news["polarity"], nbinsx=20, marker_color="#4aa3ff"))
hist.add_vline(x=score, line_color="#e6e6e6", annotation_text=f"Moyenne {score:+.2f}")
hist.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   height=320, margin=dict(l=10, r=10, t=30, b=10), title="Distribution des scores",
                   xaxis_title="Score de sentiment", yaxis_title="Articles")
st.plotly_chart(hist)
st.caption("TextBlob est un lexique généraliste (anglais) : il ne comprend pas le vocabulaire financier. "
           "Un modèle comme FinBERT serait plus adapté, mais plus lourd.")
