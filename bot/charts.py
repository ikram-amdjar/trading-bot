"""Graphiques Plotly en thème sombre."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {
    "RSI": "#f5a623", "EMA": "#4aa3ff", "RSI + EMA": "#2ecc71",
    "Random Forest": "#b980ff", "RL (PPO)": "#ff5c8a", "Buy & Hold": "#9aa0a6",
}


def _style(fig, height=420):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def equity_chart(curves, bench=None, height=420):
    """Évolution du capital de plusieurs approches (+ Buy & Hold en pointillés)."""
    fig = go.Figure()
    for name, equity in curves.items():
        fig.add_scatter(x=equity.index, y=equity, name=name,
                        line=dict(color=COLORS.get(name), width=2))
    if bench is not None:
        fig.add_scatter(x=bench.index, y=bench, name="Buy & Hold",
                        line=dict(color=COLORS["Buy & Hold"], dash="dash", width=1.5))
    fig.update_yaxes(title_text="Capital ($)")
    return _style(fig, height)


def drawdown_chart(curves, height=300):
    fig = go.Figure()
    for name, equity in curves.items():
        dd = equity / equity.cummax() - 1
        fig.add_scatter(x=dd.index, y=dd, name=name, line=dict(color=COLORS.get(name), width=1.5))
    fig.update_yaxes(tickformat=".0%", title_text="Drawdown")
    return _style(fig, height)


def signal_chart(result, cfg, show_rsi=False, show_ema=False, height=560):
    """Prix + signaux d'achat/vente, avec EMA et/ou RSI selon la stratégie."""
    test, trades = result["test"], result["trades"]
    two_rows = show_rsi
    fig = make_subplots(
        rows=2 if two_rows else 1, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.65, 0.35] if two_rows else [1.0],
    )
    fig.add_scatter(x=test.index, y=test["close"], name="Prix", row=1, col=1,
                    line=dict(color="#e6e6e6", width=1.3))
    if show_ema:
        fig.add_scatter(x=test.index, y=test["ema_short"], name=f"EMA {cfg['ema_short']}",
                        row=1, col=1, line=dict(color="#4aa3ff", width=1.5))
        fig.add_scatter(x=test.index, y=test["ema_long"], name=f"EMA {cfg['ema_long']}",
                        row=1, col=1, line=dict(color="#f5a623", width=1.5))
    fig.add_scatter(x=trades["entree"], y=trades["prix_entree"], mode="markers", name="Achat",
                    row=1, col=1, marker=dict(color="#2ecc71", symbol="triangle-up", size=11))
    fig.add_scatter(x=trades["sortie"], y=trades["prix_sortie"], mode="markers", name="Vente",
                    row=1, col=1, marker=dict(color="#ff4d4d", symbol="triangle-down", size=11))
    if show_rsi:
        fig.add_scatter(x=test.index, y=test["rsi"], name="RSI", row=2, col=1,
                        line=dict(color="#f5a623", width=1.5))
        fig.add_hline(y=cfg["rsi_sell"], line_dash="dash", line_color="#ff4d4d", row=2, col=1)
        fig.add_hline(y=cfg["rsi_buy"], line_dash="dash", line_color="#2ecc71", row=2, col=1)
        fig.update_yaxes(range=[0, 100], title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="Prix ($)", row=1, col=1)
    return _style(fig, height)


def confusion_chart(confusion, height=320):
    """Matrice de confusion (nombre de jours) en heatmap."""
    fig = go.Figure(go.Heatmap(
        z=confusion.values, x=list(confusion.columns), y=list(confusion.index),
        text=confusion.values, texttemplate="%{text}", textfont=dict(size=20),
        colorscale="Blues", showscale=False,
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def metrics_table(metrics_by_name):
    """Tableau de métriques formaté (une ligne par approche)."""
    df = pd.DataFrame(metrics_by_name).T
    table = pd.DataFrame({
        "Rendement": df["rendement_total"].map("{:+.1%}".format),
        "Rendement annuel": df["rendement_annuel"].map("{:+.1%}".format),
        "Sharpe": df["sharpe"].map("{:.2f}".format),
        "Drawdown max": df["max_drawdown"].map("{:.1%}".format),
        "Volatilité": df["volatilite"].map("{:.1%}".format),
        "Trades": df["n_trades"].astype(int).astype(str),
        "Win rate": df["win_rate"].map("{:.0%}".format),
        "Exposition": df["exposition"].map("{:.0%}".format),
    })
    if "Buy & Hold" in table.index:
        table.loc["Buy & Hold", ["Trades", "Win rate"]] = "—"
    return table
