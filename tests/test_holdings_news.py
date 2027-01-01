#!/usr/bin/env python3
"""Offline test for halal_bot.research.holdings_news: SEC 8-K + headline
parsing, the 24h window, anchor-ETF skipping, missing-SEC-identity and
per-ticker-failure handling. Uses httpx.MockTransport -- no real network.
Response shapes match real EDGAR submissions JSON (items like "2.02,9.01")
and Yahoo's headline RSS.

Run: python tests/test_holdings_news.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import halal_bot.research.holdings_news as hn

NOW = datetime(2026, 10, 31, 12, 0, tzinfo=timezone.utc)

TICKERS_JSON = {
    "0": {"cik_str": 277948, "ticker": "CSX", "title": "CSX CORP"},
    "1": {"cik_str": 31462, "ticker": "ECL", "title": "ECOLAB INC."},
}


def _submissions(rows):
    cols = ("form", "acceptanceDateTime", "items")
    return {"filings": {"recent": {c: [r[i] for r in rows] for i, c in enumerate(cols)}}}


SUBMISSIONS = {
    277948: _submissions([
        ("8-K", "2026-10-31T01:30:00.000Z", "2.02,9.01"),   # inside 24h window: earnings
        ("8-K", "2026-10-29T20:00:00.000Z", "5.02"),         # too old
        ("4", "2026-10-31T09:00:00.000Z", ""),               # not an 8-K
    ]),
    31462: _submissions([("8-K/A", "2026-10-30T18:00:00.000Z", "5.02,9.01")]),
}


def _rss(entries):
    items = "".join(
        f"<item><title>{t}</title><pubDate>{d}</pubDate><description>{''.join(blurb)}</description></item>"
        for t, d, *blurb in entries
    )
    return f"<?xml version='1.0'?><rss><channel>{items}</channel></rss>"


RSS = {
    "CSX": _rss([
        ("CSX hits new high", "Sat, 31 Oct 2026 08:00:00 +0000"),
        ("Railroad bets on (AI) scheduling", "Sat, 31 Oct 2026 07:30:00 +0000", "What (CSX) plans"),
        ("Stocks rally as bond yields ease", "Sat, 31 Oct 2026 09:00:00 +0000"),  # in window, not about CSX
        ("Old CSX story", "Mon, 26 Oct 2026 08:00:00 +0000"),
    ]),
    "ECL": _rss([
        ("Ecolab beats on margins", "Sat, 31 Oct 2026 07:00:00 +0000"),          # no ticker; matches SEC name "ECOLAB"
        ("Restaurant industry honors leaders", "Sat, 31 Oct 2026 06:00:00 +0000"),  # in window, not about ECL
        ("Is Carpenter (CRS) outpacing its peers?", "Sat, 31 Oct 2026 05:00:00 +0000",
         "How Carpenter and Ecolab (ECL) have performed"),                        # another company's story
    ]),
}


def make_client(fail_ecl_sec=False, fail_csx_rss=False):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "company_tickers" in url:
            assert request.headers["User-Agent"] == "Test User test@example.com"
            return httpx.Response(200, json=TICKERS_JSON)
        if "data.sec.gov/submissions" in url:
            assert request.headers["User-Agent"] == "Test User test@example.com"
            cik = int(url.rsplit("CIK", 1)[1].split(".")[0])
            if fail_ecl_sec and cik == 31462:
                return httpx.Response(500)
            return httpx.Response(200, json=SUBMISSIONS[cik])
        if "feeds.finance.yahoo.com" in url:
            ticker = url.split("s=")[1].split("&")[0]
            if fail_csx_rss and ticker == "CSX":
                return httpx.Response(429)
            return httpx.Response(200, text=RSS[ticker])
        raise AssertionError(f"unexpected request: {url}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def with_user_agent(value):
    hn.CONFIG = replace(hn.CONFIG, sec=replace(hn.CONFIG.sec, user_agent=value))


def test_happy_path():
    with_user_agent("Test User test@example.com")
    text = hn.holdings_news_text(["CSX", "ECL", "SPUS", "HLAL"], now=NOW, http=make_client())
    assert text.startswith("📰 NEWS ON YOUR HOLDINGS (last 24h)"), text
    assert "📄 8-K · earnings results · Oct 31 01:30 UTC" in text, text
    assert "executive/director change (amendment)" in text, text   # ECL 8-K/A, 9.01 dropped
    assert "CSX hits new high" in text, text
    assert "(AI) scheduling" in text, "an abbreviation in brackets is not another company"
    assert "Old CSX story" not in text, text                         # outside the window
    assert "Stocks rally" not in text and "Restaurant industry" not in text, text  # unrelated -> dropped
    assert "Ecolab beats on margins" in text, text                   # kept via company name from SEC
    assert "Carpenter" not in text, text                             # headline names a different stock
    assert "executive/director change ·" not in text.split("CSX")[1].split("ECL")[0], text  # old CSX 8-K excluded
    assert "SPUS" not in text and "HLAL" not in text, text           # anchor ETFs skipped
    print("PASS: 8-Ks + headlines inside 24h, old items/other forms/anchor ETFs excluded")


def test_relevance_and_name_helpers():
    assert hn.short_name("ECOLAB INC.") == "ECOLAB"
    assert hn.short_name("BANK OF AMERICA CORP /DE/") == "BANK OF AMERICA"
    assert hn.short_name("COCA COLA CO") == "COCA COLA"
    assert hn.is_about("Ecolab (ECL) Q3 Earnings Showcase", "ECL")
    assert hn.is_about("Schneider to shift rail business from CSX", "CSX")        # bare 3+ letter ticker
    assert hn.is_about("What Mastercard (MA) Said on Its Q3 Call", "MA")
    assert not hn.is_about("Massachusetts MA primary results", "MA")              # bare 2-letter ticker is ambiguous
    assert not hn.is_about("Restaurant Industry Celebrates Leaders", "ECL", "ECOLAB")
    assert hn.is_about("Coca-Cola earnings top estimates", "KO", "COCA COLA")     # hyphen/space tolerant
    print("PASS: name shortening and headline relevance rules")


def test_no_news_is_one_line():
    with_user_agent("Test User test@example.com")
    quiet = datetime(2026, 12, 1, tzinfo=timezone.utc)  # everything is older than 24h
    text = hn.holdings_news_text(["CSX", "ECL"], now=quiet, http=make_client())
    assert text == "📰 NEWS ON YOUR HOLDINGS (last 24h)\nNothing new on CSX, ECL.", text
    print("PASS: nothing new collapses to a single line")


def test_only_anchor_etfs_returns_none():
    assert hn.holdings_news_text(["SPUS", "HLAL"], now=NOW, http=make_client()) is None
    print("PASS: holding only anchor ETFs -> nothing to check")


def test_missing_sec_identity_skips_8ks_but_keeps_headlines():
    with_user_agent("")
    text = hn.holdings_news_text(["CSX"], now=NOW, http=make_client())
    assert "8-K check off" in text and "SEC_USER_AGENT" in text, text
    assert "CSX hits new high" in text and "📄" not in text, text
    print("PASS: no SEC_USER_AGENT -> 8-K check skipped with a note, headlines still shown")


def test_one_failure_does_not_lose_the_rest():
    with_user_agent("Test User test@example.com")
    text = hn.holdings_news_text(["CSX", "ECL"], now=NOW, http=make_client(fail_ecl_sec=True, fail_csx_rss=True))
    assert "8-K · earnings results" in text, text                    # CSX 8-K survives CSX RSS failure
    assert "ECL: SEC check failed" in text and "CSX: headlines unavailable" in text, text
    print("PASS: a failed ticker/source is noted, everything else still reported")


if __name__ == "__main__":
    test_happy_path()
    test_relevance_and_name_helpers()
    test_no_news_is_one_line()
    test_only_anchor_etfs_returns_none()
    test_missing_sec_identity_skips_8ks_but_keeps_headlines()
    test_one_failure_does_not_lose_the_rest()
