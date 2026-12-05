"""NLP : sentiment des news pétrole (flux RSS + TextBlob).

Limite importante : un flux RSS ne contient que les news RÉCENTES. On ne peut donc pas
backtester ce signal sur 2018-2023 (pas d'historique de news) : il sert de signal « du jour ».
"""

import re
from datetime import datetime, timezone

import feedparser
import pandas as pd
from textblob import TextBlob

RSS_FEEDS = {
    "Yahoo Finance": "https://finance.yahoo.com/rss/headline?s=BZ%3DF&region=US&lang=en-US",
    "Investing.com": "https://www.investing.com/rss/news_25.rss",
    "OilPrice.com": "https://oilprice.com/rss/main",
}

OIL_KEYWORDS = ["oil", "crude", "petroleum", "opec", "brent", "wti", "barrel",
                "gasoline", "fuel", "refinery", "energy"]


def _clean(text):
    """Retire les balises HTML d'un résumé RSS."""
    return re.sub(r"<[^>]+>", " ", text or "").strip()


def _entry_date(entry):
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    return datetime(*parsed[:6], tzinfo=timezone.utc) if parsed else None


def parse_feed(source, content_or_url):
    """Lit un flux RSS (URL ou texte XML) et garde les articles liés au pétrole."""
    rows = []
    for entry in feedparser.parse(content_or_url).entries:
        title = _clean(getattr(entry, "title", ""))
        summary = _clean(getattr(entry, "summary", ""))
        published = _entry_date(entry)
        text = f"{title} {summary}".lower()
        if published is None or not any(k in text for k in OIL_KEYWORDS):
            continue
        rows.append({"published": published, "source": source, "title": title, "summary": summary})
    return rows


def score_text(text):
    """Polarité TextBlob : -1 (très négatif) à +1 (très positif)."""
    sentiment = TextBlob(text).sentiment
    return float(sentiment.polarity), float(sentiment.subjectivity)


def load_news(feeds=None):
    """Télécharge et analyse les news. Retourne (DataFrame, liste d'erreurs). Aucune donnée inventée."""
    rows, errors = [], []
    for source, url in (feeds or RSS_FEEDS).items():
        try:
            rows += parse_feed(source, url)
        except Exception as exc:
            errors.append(f"{source} : {exc}")

    if not rows:
        return pd.DataFrame(), errors

    df = pd.DataFrame(rows).drop_duplicates(subset="title")
    scores = df.apply(lambda r: score_text(f"{r['title']}. {r['summary']}"), axis=1)
    df["polarity"] = [s[0] for s in scores]
    df["subjectivity"] = [s[1] for s in scores]
    return df.sort_values("published", ascending=False).reset_index(drop=True), errors


def to_signal(score, buy_threshold=0.10, sell_threshold=-0.10):
    """Score moyen > seuil achat -> BUY ; < seuil vente -> SELL ; sinon HOLD."""
    if score > buy_threshold:
        return "BUY"
    if score < sell_threshold:
        return "SELL"
    return "HOLD"
