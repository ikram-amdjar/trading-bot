"""Point d'entrée : navigation + paramètres globaux.  Lancer avec :  streamlit run app.py"""

import streamlit as st

from ui import sidebar_settings, validate_cfg

st.set_page_config(page_title="Oil Trading Bot", page_icon="🛢️", layout="wide")

navigation = st.navigation([
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/strategies.py", title="Stratégies", icon="📈"),
    st.Page("views/ml.py", title="ML", icon="🤖"),
    st.Page("views/nlp.py", title="NLP", icon="📰"),
    st.Page("views/backtest.py", title="Backtest", icon="🧪"),
])

cfg = sidebar_settings()
error = validate_cfg(cfg)
if error:
    st.error(error)
    st.stop()

navigation.run()
