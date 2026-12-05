# 🛢️ Oil Trading Bot

Application **Streamlit** (thème sombre) de **backtesting de stratégies de trading sur le pétrole Brent**.
Elle compare cinq approches (RSI, EMA, RSI + EMA, Random Forest, Reinforcement Learning) sur la même
période, avec les mêmes frais, au simple fait de **détenir l'actif** (*Buy & Hold*).

> **Période de backtest** : 2018-01-01 → 2023-12-31 · **Timeframe** : journalier (1D) · **Actif** : Brent (`BZ=F`)

<!-- Ajoute ici une capture d'écran : ![Aperçu](docs/screenshot.png) -->

## Fonctionnalités

| Page | Contenu |
|------|---------|
| **Home** | Présentation du projet, de l'actif, de la période et de la méthode |
| **Stratégies** | RSI, EMA et RSI + EMA : indicateurs, signaux d'achat/vente, courbe de capital, puis comparaison des 3 avec un tableau de métriques |
| **ML** | Random Forest et RL (PPO) comparés. RF : matrice de confusion, précision, importance des features. RL : rendement total, Sharpe, drawdown max |
| **NLP** | Sentiment des news pétrole (flux RSS + TextBlob) : signal BUY / SELL / HOLD du jour |
| **Backtest** | Sélection des approches, comparaison, drawdown, détail et liste des trades |

Les paramètres (période, capital, frais, seuils RSI/EMA, réglages ML) se règlent dans la barre latérale.

## Les approches

| Approche | Principe |
|----------|----------|
| **RSI** | Retour à la moyenne : achète quand RSI < 30 (survente), vend quand RSI > 70 (surachat) |
| **EMA** | Suivi de tendance : long tant que l'EMA 20 jours est au-dessus de l'EMA 50 jours |
| **RSI + EMA** | Long si la tendance est haussière (EMA) **et** que le marché n'est pas suracheté (RSI) |
| **Random Forest** | Classifieur qui prédit si le cours monte le lendemain ; long si la probabilité dépasse un seuil (55 % par défaut) |
| **RL (PPO)** | Agent qui choisit chaque jour entre cash et long ; récompense = rendement du lendemain moins les frais |
| **NLP** | Score de sentiment moyen des news récentes. Signal « du jour », non backtesté |

## Méthodologie

- **Pas de fuite de données** : le Random Forest et le RL sont entraînés uniquement sur les années
  *avant* le début du backtest (5 ans par défaut), puis testés sur 2018–2023. Un test automatique vérifie
  que modifier les prix de la période de test ne change pas le modèle.
- **Pas de look-ahead** : un signal calculé à la clôture du jour *t* est exécuté à l'**ouverture du jour *t+1***.
- **Un seul moteur de backtest** pour toutes les approches : mêmes règles, mêmes frais (0,1 % par ordre
  par défaut), comparaison équitable. Les stratégies sont **long-only** (investi ou cash).
- **Features relatives** (rendements, écarts aux EMA, MACD normalisé, RSI) plutôt que des prix bruts,
  pour rester stationnaires.
- **Métriques** : rendement total et annuel, Sharpe, drawdown max, volatilité, nombre de trades,
  win rate, exposition, et comparaison systématique au Buy & Hold.

### Pourquoi le Brent et pas le WTI ?

Le WTI (`CL=F`) a clôturé à **−37,63 $ le 20/04/2020**. Avec un prix négatif, les rendements en pourcentage
n'ont plus de sens (−306 % ce jour-là, signe inversé le lendemain), ce qui fausse la courbe du capital
(drawdown de −172,8 %). Le projet utilise donc le Brent, qui reste positif. Par sécurité, `load_data` retire
tout jour où un prix est ≤ 0 (avec un avertissement dans l'application) et le backtest plafonne la perte
journalière à −100 %.

## Installation

Prérequis : Python 3.10 ou plus.

```bash
git clone <url-du-depot>
cd trading-bot

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
streamlit run app.py
```

> Le RL utilise `stable-baselines3` (donc PyTorch), plus lourd à installer. S'il est absent,
> l'application fonctionne quand même : la page affiche un avertissement pour le RL et les autres
> approches restent disponibles.

## Tests

```bash
python -m pytest
```

16 tests : moteur de backtest (anti look-ahead, frais), stratégies, absence de fuite de données du
Random Forest, matrice de confusion, environnement RL, NLP et nettoyage des prix négatifs.

## Structure

```
app.py                  point d'entrée : navigation + paramètres globaux
ui.py                   paramètres partagés, téléchargement et calculs mis en cache
views/                  les 5 pages (home, strategies, ml, nlp, backtest)
bot/
  data.py               données Yahoo Finance (1D) + nettoyage des prix <= 0
  indicators.py         RSI, EMA, MACD, features
  strategies.py         RSI, EMA, RSI + EMA, Random Forest
  rl.py                 environnement Gymnasium + agent PPO
  nlp.py                flux RSS + sentiment TextBlob
  backtest.py           moteur de backtest unique
  metrics.py            rendement, Sharpe, drawdown, win rate
  charts.py             graphiques Plotly (thème sombre)
  pipeline.py           features -> split train/test -> stratégie -> backtest
tests/                  tests unitaires
.streamlit/config.toml  thème sombre
```

## Technologies

Python · Pandas · NumPy · scikit-learn · Gymnasium · Stable-Baselines3 (PPO) · TextBlob · feedparser ·
yfinance · Plotly · Streamlit · pytest

## Déploiement

Vercel ne convient pas (pas de serveur Python persistant ni de WebSocket). Le plus simple est
**Streamlit Community Cloud** : pousser le dépôt sur GitHub, créer une app sur share.streamlit.io et
indiquer `app.py` comme fichier principal.

## Limites

- Un backtest ne garantit pas la performance future.
- Prédire la direction du lendemain est très difficile : une précision proche de 50 % est normale.
  Compare toujours au Buy & Hold et à la référence « classe majoritaire ».
- Le RL est instable : le résultat varie selon la graine et le nombre de pas d'entraînement.
- Le NLP n'est pas backtesté : les flux RSS ne contiennent que les news récentes, pas d'historique 2018–2023.
  TextBlob est un lexique généraliste en anglais, peu adapté au vocabulaire financier.
- Le modèle est entraîné une seule fois avant 2018 et n'est pas ré-entraîné pendant le test.

## Pistes d'amélioration

- Ré-entraînement périodique des modèles (*walk-forward*).
- Sentiment financier avec FinBERT et historique de news daté pour backtester le NLP.
- Vente à découvert, taille de position selon le risque, stop-loss.

## Auteure

Ikram AMDJAR
