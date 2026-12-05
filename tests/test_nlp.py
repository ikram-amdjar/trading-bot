from bot.nlp import parse_feed, score_text, to_signal

RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Oil prices surge as OPEC cuts output</title><description>&lt;b&gt;Crude&lt;/b&gt; rallies</description>
<pubDate>Wed, 02 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Football results</title><description>Match report</description>
<pubDate>Wed, 02 Dec 2026 11:00:00 GMT</pubDate></item>
<item><title>Crude without a date</title><description>x</description></item>
</channel></rss>"""


def test_parse_feed_garde_seulement_le_petrole_date():
    rows = parse_feed("test", RSS)
    assert len(rows) == 1
    assert rows[0]["title"].startswith("Oil prices")
    assert "<b>" not in rows[0]["summary"]


def test_score_et_signal():
    polarity, _ = score_text("Great news, oil prices are excellent and strong")
    assert polarity > 0
    assert to_signal(0.2) == "BUY"
    assert to_signal(-0.2) == "SELL"
    assert to_signal(0.0) == "HOLD"
