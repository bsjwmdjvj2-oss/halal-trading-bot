"""Fresh news on the stocks the account actually holds -- SEC 8-K filings
(earnings, deals, executive changes) plus Yahoo Finance headlines -- for the
/holdings_news command.

Anchor ETFs are skipped (no 8-Ks, headlines are noise). Everything is
best-effort: a failed source or ticker is dropped (and noted), never raised,
so one failing source can't lose the rest.

SEC requires every request to identify the caller (https://www.sec.gov/os/
webmaster-faq#developers): set SEC_USER_AGENT="Your Name you@example.com" in
.env. Without it the 8-K check is skipped and the section says so; headlines
still run. Yahoo's RSS feed is unofficial and can lag or rate-limit.

The window is the last 24h, so no "already seen" state is needed.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from halal_bot.config import CONFIG
from halal_bot.logging_utils import log_event

LOOKBACK_HOURS = 24
MAX_HEADLINES_PER_TICKER = 3
# Common bracketed abbreviations that are not another company's ticker.
NOT_TICKERS = {"AI", "CEO", "CFO", "EPS", "ETF", "FDA", "GDP", "IPO", "SEC", "EU", "UK", "US"}

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
GENERIC_UA = "Mozilla/5.0 (compatible; halal_bot)"

# 8-K item codes worth naming; 9.01 (exhibits) is boilerplate and omitted.
SEC_ITEM_LABELS = {
    "1.01": "material agreement",
    "1.02": "agreement terminated",
    "1.03": "bankruptcy",
    "2.01": "acquisition/disposal completed",
    "2.02": "earnings results",
    "2.03": "new debt obligation",
    "2.05": "restructuring costs",
    "2.06": "impairment",
    "3.01": "listing/delisting notice",
    "4.01": "auditor change",
    "4.02": "financials non-reliance (restatement)",
    "5.01": "change in control",
    "5.02": "executive/director change",
    "5.07": "shareholder vote results",
    "7.01": "Reg FD disclosure",
    "8.01": "other events",
}


@dataclass(frozen=True)
class NewsItem:
    ticker: str
    kind: str  # "8-K" | "headline"
    when: datetime  # UTC
    text: str


def _parse_sec_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _describe_8k(form: str, items: str) -> str:
    codes = [c.strip() for c in items.split(",") if c.strip() and c.strip() != "9.01"]
    labels = [SEC_ITEM_LABELS.get(c, f"item {c}") for c in codes]
    suffix = " (amendment)" if form.endswith("/A") else ""
    return ", ".join(labels) + suffix if labels else f"filing{suffix}"


_NAME_SUFFIXES = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc",
                  "holdings", "holding", "group", "llc", "lp", "nv", "sa", "ag", "the"}


def short_name(sec_title: str) -> str:
    """"ECOLAB INC." -> "ECOLAB", "BANK OF AMERICA CORP /DE/" -> "BANK OF AMERICA"."""
    words = re.sub(r"/[^/]*/", " ", sec_title)
    words = re.sub(r"[^A-Za-z0-9&' -]", " ", words).split()
    while words and words[-1].lower() in _NAME_SUFFIXES:
        words.pop()
    while words and words[0].lower() == "the":
        words.pop(0)
    return " ".join(words)


def is_about(text: str, ticker: str, name: str = "") -> bool:
    """Yahoo's feed mixes in loosely tagged market stories, so keep only
    items that actually name the stock: "(ECL)", "$ECL", "NYSE: ECL", the
    bare ticker (3+ letters, case-sensitive -- "MA" alone is too ambiguous),
    or the company name."""
    t = re.escape(ticker)
    patterns = [rf"\({t}\)", rf"\${t}\b", rf"\b(?:NYSE|NASDAQ|Nasdaq)\s*:\s*{t}\b"]
    if re.search("|".join(patterns), text):
        return True
    if len(ticker) >= 3 and re.search(rf"\b{t}\b", text):
        return True
    if len(name) >= 3:
        name_rx = re.escape(name).replace("\\ ", "[\\s-]")  # "Coca Cola" also matches "Coca-Cola"
        return bool(re.search(rf"\b{name_rx}\b", text, re.I))
    return False


def fetch_sec_8ks(tickers: list[str], http, user_agent: str,
                  since: datetime) -> tuple[list[NewsItem], list[str], dict[str, str]]:
    notes: list[str] = []
    headers = {"User-Agent": user_agent}
    try:
        resp = http.get(SEC_TICKERS_URL, headers=headers)
        resp.raise_for_status()
        rows = {row["ticker"].upper(): row for row in resp.json().values()}
    except Exception as e:
        log_event("holdings_news_sec_failed", f"ticker map: {e}")
        return [], ["SEC lookup failed"], {}

    items: list[NewsItem] = []
    names: dict[str, str] = {}
    for ticker in tickers:
        row = rows.get(ticker.upper())
        if row is None:
            notes.append(f"{ticker}: no SEC listing found")
            continue
        names[ticker] = short_name(row.get("title", ""))
        try:
            resp = http.get(SEC_SUBMISSIONS_URL.format(cik=int(row["cik_str"])), headers=headers)
            resp.raise_for_status()
            recent = resp.json()["filings"]["recent"]
            for form, accepted, codes in zip(recent["form"], recent["acceptanceDateTime"], recent["items"]):
                when = _parse_sec_time(accepted)
                if form.startswith("8-K") and when >= since:
                    items.append(NewsItem(ticker, "8-K", when, _describe_8k(form, codes)))
        except Exception as e:
            log_event("holdings_news_sec_failed", f"{ticker}: {e}")
            notes.append(f"{ticker}: SEC check failed")
    return items, notes, names


def fetch_headlines(tickers: list[str], http, since: datetime,
                    names: dict[str, str] | None = None) -> tuple[list[NewsItem], list[str]]:
    items: list[NewsItem] = []
    notes: list[str] = []
    for ticker in tickers:
        try:
            resp = http.get(YAHOO_RSS_URL.format(ticker=ticker), headers={"User-Agent": GENERIC_UA})
            resp.raise_for_status()
            found = []
            for node in ET.fromstring(resp.text).findall("./channel/item"):
                when = parsedate_to_datetime(node.findtext("pubDate")).astimezone(timezone.utc)
                title = (node.findtext("title") or "").strip()
                body = f"{title} {node.findtext('description') or ''}"
                name = (names or {}).get(ticker, "")
                # "Carpenter (CRS) vs its peers" mentions us only in the blurb: that's their story.
                other_company = set(re.findall(r"\(([A-Z]{2,5})\)", title)) - {ticker} - NOT_TICKERS
                if other_company and not is_about(title, ticker, name):
                    continue
                if title and when >= since and is_about(body, ticker, name):
                    found.append(NewsItem(ticker, "headline", when, title))
            items.extend(sorted(found, key=lambda i: i.when, reverse=True)[:MAX_HEADLINES_PER_TICKER])
        except Exception as e:
            log_event("holdings_news_headlines_failed", f"{ticker}: {e}")
            notes.append(f"{ticker}: headlines unavailable")
    return items, notes


def format_section(items: list[NewsItem], tickers: list[str], notes: list[str]) -> str:
    lines = [f"📰 NEWS ON YOUR HOLDINGS (last {LOOKBACK_HOURS}h)"]
    if not items:
        lines.append(f"Nothing new on {', '.join(tickers)}.")
    else:
        for ticker in tickers:
            mine = sorted((i for i in items if i.ticker == ticker), key=lambda i: i.when, reverse=True)
            if not mine:
                continue
            lines.append(ticker)
            for item in mine:
                stamp = item.when.strftime("%b %-d %H:%M UTC")
                if item.kind == "8-K":
                    lines.append(f"  📄 8-K · {item.text} · {stamp}")
                else:
                    lines.append(f"  🗞️ {item.text} · {item.when.strftime('%b %-d')}")
    lines += [f"ℹ️ {n}" for n in notes]
    return "\n".join(lines)


def holdings_news_text(tickers: list[str], now: datetime | None = None, http=None) -> str | None:
    """The formatted section for these tickers, or None if there's nothing to
    check. `http` is injectable (an httpx.Client) for tests."""
    tickers = sorted(set(tickers) - set(CONFIG.portfolio.anchor_etf_tickers))
    if not tickers:
        return None
    since = (now or datetime.now(timezone.utc)) - timedelta(hours=LOOKBACK_HOURS)

    import httpx

    client = http or httpx.Client(timeout=15.0, follow_redirects=True)
    items: list[NewsItem] = []
    notes: list[str] = []
    names: dict[str, str] = {}
    try:
        user_agent = CONFIG.sec.user_agent
        if user_agent:
            sec_items, sec_notes, names = fetch_sec_8ks(tickers, client, user_agent, since)
            items += sec_items
            notes += sec_notes
        else:
            notes.append("8-K check off: add SEC_USER_AGENT to .env (your name and email)")
        head_items, head_notes = fetch_headlines(tickers, client, since, names)
        items += head_items
        notes += head_notes
    finally:
        if http is None:
            client.close()
    return format_section(items, tickers, notes)
