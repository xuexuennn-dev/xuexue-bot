"""Free, multi-source live research aggregator for forecasting questions.

Gathers real-time signal with zero required paid search APIs:
1. Prediction market consensus (Polymarket, Manifold Markets, Kalshi)
2. Direct fetching of resolution-source URLs cited in question criteria
3. Live news headlines (Google News RSS)
4. Optional LLM online search / AskNews enrichment if configured
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Iterable

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

STOPWORDS = {
    "will", "what", "when", "where", "which", "who", "whom", "whose", "how",
    "many", "much", "does", "do", "did", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "the", "a", "an", "and", "or",
    "but", "if", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "as", "into", "about", "after", "before", "during", "between", "under",
    "over", "than", "that", "this", "these", "those", "there", "their", "its",
    "any", "all", "more", "most", "least", "less", "reach", "exceed", "total",
    "number", "percentage", "rate", "average", "year", "month", "week", "day",
    "date", "time", "end", "start", "first", "last", "next", "new", "make",
    "become", "remain", "happen", "occur", "between", "through", "until",
}

URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"']+")


@dataclass
class MarketMatch:
    platform: str
    title: str
    probability: str
    volume: str
    url: str
    overlap: float


def extract_keywords(text: str, max_terms: int = 7) -> list[str]:
    """Extract salient search terms from a forecasting question title."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]{1,}", text)
    seen: set[str] = set()
    kept: list[str] = []
    for raw in tokens:
        low = raw.lower().strip(".")
        if len(low) < 2 or low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        kept.append(raw.strip("."))
        if len(kept) >= max_terms:
            break
    return kept


def keyword_overlap(query_terms: Iterable[str], candidate: str) -> float:
    qset = {t.lower() for t in query_terms if len(t) >= 3}
    if not qset:
        return 0.0
    c_low = candidate.lower()
    hits = sum(1 for t in qset if t in c_low)
    return hits / len(qset)


def extract_urls(*texts: str, limit: int = 3) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in URL_PATTERN.findall(text):
            cleaned = match.rstrip(".,;:!?")
            if "metaculus.com" in cleaned.lower():
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)
                if len(found) >= limit:
                    return found
    return found


async def fetch_polymarket(client: httpx.AsyncClient, query: str, terms: list[str]) -> list[MarketMatch]:
    """Query Polymarket public Gamma API for related open markets."""
    matches: list[MarketMatch] = []
    try:
        # Public search endpoint on Gamma API
        resp = await client.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": query, "limit_per_type": 5},
            timeout=10.0,
        )
        if resp.status_code != 200:
            return matches
        data = resp.json()
        events = data.get("events") or []
        for ev in events[:5]:
            ev_title = ev.get("title") or ""
            ev_slug = ev.get("slug") or ""
            for m in (ev.get("markets") or [])[:3]:
                q_title = m.get("question") or ev_title
                ov = keyword_overlap(terms, f"{ev_title} {q_title}")
                if ov < 0.25:
                    continue
                prices = m.get("outcomePrices")
                outcomes = m.get("outcomes")
                prob_str = "N/A"
                try:
                    p_list = json.loads(prices) if isinstance(prices, str) else (prices or [])
                    o_list = json.loads(outcomes) if isinstance(outcomes, str) else (outcomes or [])
                    if p_list and o_list:
                        pairs = [f"{o}: {float(p)*100:.1f}%" for o, p in zip(o_list[:4], p_list[:4])]
                        prob_str = ", ".join(pairs)
                except Exception:
                    pass
                vol = m.get("volumeNum") or m.get("volume") or 0
                try:
                    vol_str = f"${float(vol):,.0f}"
                except Exception:
                    vol_str = str(vol)
                matches.append(
                    MarketMatch(
                        platform="Polymarket",
                        title=q_title,
                        probability=prob_str,
                        volume=vol_str,
                        url=f"https://polymarket.com/event/{ev_slug}" if ev_slug else "https://polymarket.com",
                        overlap=ov,
                    )
                )
    except Exception as exc:
        logger.debug("Polymarket lookup skipped: %s", exc)
    return sorted(matches, key=lambda x: x.overlap, reverse=True)[:4]


async def fetch_manifold(client: httpx.AsyncClient, query: str, terms: list[str]) -> list[MarketMatch]:
    """Query Manifold Markets public API for matching questions."""
    matches: list[MarketMatch] = []
    try:
        resp = await client.get(
            "https://api.manifold.markets/v0/search-markets",
            params={"term": query, "limit": 6, "sort": "liquidity", "filter": "open"},
            timeout=10.0,
        )
        if resp.status_code != 200:
            return matches
        for m in resp.json()[:6]:
            title = m.get("question") or ""
            ov = keyword_overlap(terms, title)
            if ov < 0.25:
                continue
            prob = m.get("probability")
            prob_str = f"Yes: {prob*100:.1f}%" if isinstance(prob, (int, float)) else (m.get("outcomeType") or "N/A")
            vol = m.get("volume") or 0
            matches.append(
                MarketMatch(
                    platform="Manifold",
                    title=title,
                    probability=prob_str,
                    volume=f"M${float(vol):,.0f}",
                    url=m.get("url") or "https://manifold.markets",
                    overlap=ov,
                )
            )
    except Exception as exc:
        logger.debug("Manifold lookup skipped: %s", exc)
    return sorted(matches, key=lambda x: x.overlap, reverse=True)[:3]


async def fetch_kalshi(client: httpx.AsyncClient, terms: list[str]) -> list[MarketMatch]:
    """Query Kalshi public trade API v2 for active matching events."""
    matches: list[MarketMatch] = []
    try:
        events = []
        cursor = ""
        for _ in range(3):
            params = {"status": "open", "with_nested_markets": "true", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            resp = await client.get(
                "https://api.elections.kalshi.com/trade-api/v2/events",
                params=params,
                timeout=10.0,
            )
            if resp.status_code != 200:
                break
            body = resp.json()
            batch = body.get("events") or []
            if not batch:
                break
            events.extend(batch)
            cursor = body.get("cursor") or ""
            if not cursor:
                break

        for ev in events:
            title = ev.get("title") or ""
            ov = keyword_overlap(terms, title)
            if ov < 0.3:
                continue
            for m in (ev.get("markets") or [])[:2]:
                try:
                    yes_bid = float(m["yes_bid_dollars"]) if m.get("yes_bid_dollars") is not None else None
                    yes_ask = float(m["yes_ask_dollars"]) if m.get("yes_ask_dollars") is not None else None
                    last_p = float(m["last_price_dollars"]) if m.get("last_price_dollars") is not None else None
                except (TypeError, ValueError):
                    yes_bid = yes_ask = last_p = None
                if yes_bid is not None and yes_ask is not None and (yes_bid + yes_ask) > 0:
                    mid = ((yes_bid + yes_ask) / 2.0) * 100.0
                    prob_str = f"Yes ~{mid:.1f}%"
                elif last_p is not None and last_p > 0:
                    prob_str = f"Last {last_p*100:.1f}%"
                else:
                    prob_str = "N/A"
                vol = m.get("volume_fp") or m.get("volume") or "0"
                ticker = m.get("ticker") or ev.get("event_ticker") or ""
                matches.append(
                    MarketMatch(
                        platform="Kalshi",
                        title=m.get("title") or f"{title} — {m.get('yes_sub_title') or ticker}",
                        probability=prob_str,
                        volume=f"{vol} contracts",
                        url=f"https://kalshi.com/markets/{ticker.lower()}" if ticker else "https://kalshi.com",
                        overlap=ov,
                    )
                )
    except Exception as exc:
        logger.debug("Kalshi lookup skipped: %s", exc)
    return sorted(matches, key=lambda x: x.overlap, reverse=True)[:3]


async def fetch_google_news_rss(client: httpx.AsyncClient, query: str, max_items: int = 8) -> list[dict[str, str]]:
    """Fetch recent news headlines via Google News RSS (free, no key required)."""
    items: list[dict[str, str]] = []
    try:
        url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
        )
        resp = await client.get(url, timeout=10.0, follow_redirects=True)
        if resp.status_code != 200:
            return items
        root = ET.fromstring(resp.text)
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source = (source_el.text or "").strip() if source_el is not None else ""
            if title:
                items.append({"title": title, "date": pub_date, "source": source})
    except Exception as exc:
        logger.debug("Google News RSS lookup skipped: %s", exc)
    return items


async def fetch_url_snippet(client: httpx.AsyncClient, url: str, max_chars: int = 1800) -> str:
    """Fetch clean readable text from a resolution-source URL."""
    try:
        resp = await client.get(url, timeout=10.0, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        ctype = resp.headers.get("content-type", "").lower()
        if "json" in ctype:
            return resp.text[:max_chars]
        if "html" not in ctype and "text" not in ctype:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
        return text[:max_chars]
    except Exception as exc:
        logger.debug("URL fetch skipped for %s: %s", url, exc)
        return ""


async def gather_free_research(
    question_text: str,
    background_info: str = "",
    resolution_criteria: str = "",
    fine_print: str = "",
    enable_markets: bool = True,
    enable_news: bool = True,
    enable_urls: bool = True,
) -> str:
    """Run all enabled free research sources in parallel and return a structured briefing."""
    terms = extract_keywords(question_text, max_terms=6)
    query = " ".join(terms) if terms else question_text[:80]
    urls = extract_urls(resolution_criteria, fine_print, background_info, limit=2) if enable_urls else []

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; xuexue-bot/0.1; +https://www.metaculus.com/futureeval/)"
    }
    async with httpx.AsyncClient(headers=headers) as client:
        tasks: dict[str, asyncio.Task] = {}
        if enable_markets:
            tasks["polymarket"] = asyncio.create_task(fetch_polymarket(client, query, terms))
            tasks["manifold"] = asyncio.create_task(fetch_manifold(client, query, terms))
            tasks["kalshi"] = asyncio.create_task(fetch_kalshi(client, terms))
        if enable_news:
            tasks["news"] = asyncio.create_task(fetch_google_news_rss(client, query, max_items=8))
        for idx, u in enumerate(urls):
            tasks[f"url_{idx}"] = asyncio.create_task(fetch_url_snippet(client, u))

        results = {}
        for k, t in tasks.items():
            try:
                results[k] = await t
            except Exception as exc:
                logger.debug("Research task %s failed: %s", k, exc)
                results[k] = []

    sections: list[str] = [f"### Search Query Used\n`{query}`"]

    market_hits: list[MarketMatch] = []
    for k in ("polymarket", "manifold", "kalshi"):
        market_hits.extend(results.get(k, []))
    if market_hits:
        lines = ["### Live Prediction Market Consensus (Anchor Reference)"]
        for m in sorted(market_hits, key=lambda x: x.overlap, reverse=True)[:6]:
            lines.append(
                f"- **[{m.platform}]** {m.title} | Odds: **{m.probability}** | Vol: {m.volume} ({m.url})"
            )
        sections.append("\n".join(lines))
    else:
        sections.append("### Live Prediction Market Consensus\n- No closely matching open markets found.")

    news_items = results.get("news", [])
    if news_items:
        lines = ["### Recent News Headlines (Google News RSS)"]
        for item in news_items[:8]:
            lines.append(f"- [{item['date']}] {item['title']}")
        sections.append("\n".join(lines))
    else:
        sections.append("### Recent News Headlines\n- No recent RSS headlines returned.")

    url_blocks = []
    for idx, u in enumerate(urls):
        snippet = results.get(f"url_{idx}", "")
        if snippet:
            url_blocks.append(f"**Source ({u}):**\n{snippet}")
    if url_blocks:
        sections.append("### Resolution Source Extracts\n" + "\n\n".join(url_blocks))

    return "\n\n".join(sections)
