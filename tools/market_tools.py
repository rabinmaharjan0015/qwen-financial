"""Live internet financial tools for Qwen3 with robust error handling and current-info search."""

from __future__ import annotations

import ast
import json
import re
import ssl
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import unescape
from typing import Any


def get_current_date_str() -> str:
    """Return current UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _get_ssl_context() -> ssl.SSLContext:
    """Return an SSL context using certifi CA bundle on macOS/Linux when available."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _bing_news_rss_fallback(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Fetch current news headlines from Bing News RSS using Python stdlib only."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://www.bing.com/news/search?q={encoded}&format=rss"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=10, context=_get_ssl_context()) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    items: list[dict[str, Any]] = []
    for item in root.findall("./channel/item")[:max_results]:
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        desc = _strip_html(item.findtext("description") or "")
        pub_date = item.findtext("pubDate") or ""
        items.append(
            {
                "title": title,
                "snippet": desc or f"Published: {pub_date}",
                "url": link,
                "published": pub_date,
            }
        )
    return items


def _yahoo_finance_search_fallback(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Fetch financial quotes and news from Yahoo Finance public search JSON endpoint."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={encoded}&quotesCount=3&newsCount={max_results}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
    )
    with urllib.request.urlopen(req, timeout=10, context=_get_ssl_context()) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    items: list[dict[str, Any]] = []
    for q in (data.get("quotes") or [])[:2]:
        sym = q.get("symbol")
        name = q.get("shortname") or q.get("longname") or sym
        exch = q.get("exchDisp") or q.get("exchange") or ""
        if sym:
            items.append(
                {
                    "title": f"{name} ({sym}) — {exch}",
                    "snippet": f"Type: {q.get('quoteType', 'Equity')} | Sector: {q.get('sector', 'N/A')}",
                    "url": f"https://finance.yahoo.com/quote/{urllib.parse.quote(sym)}",
                }
            )
    for n in (data.get("news") or [])[:max_results]:
        items.append(
            {
                "title": n.get("title") or "",
                "snippet": f"Publisher: {n.get('publisher', 'Yahoo Finance')}",
                "url": n.get("link") or "",
            }
        )
    return items[:max_results]


def _google_news_rss_fallback(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Fetch current news headlines from Google News RSS using Python stdlib only."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10, context=_get_ssl_context()) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    items: list[dict[str, Any]] = []
    for item in root.findall("./channel/item")[:max_results]:
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        pub_date = item.findtext("pubDate") or ""
        source_el = item.find("source")
        source_name = source_el.text if source_el is not None else "Google News"
        items.append(
            {
                "title": title,
                "snippet": f"Published: {pub_date} | Source: {source_name}",
                "url": link,
                "published": pub_date,
            }
        )
    return items


def search_financial_web(
    query: str,
    category: str = "general",
    max_results: int = 5,
    timelimit: str = "w",
) -> dict[str, Any]:
    """Search the live internet for current financial info, news, stocks, NEPSE, or real estate.

    Args:
        query: Search query string.
        category: Market category (general, nepse, wall street, real estate, crypto).
        max_results: Maximum number of results to return.
        timelimit: Recency filter for DuckDuckGo ('d'=day, 'w'=week, 'm'=month, 'y'=year, ''=any).
    """
    if not query or not query.strip():
        return {"error": "Search query cannot be empty."}

    enriched_query = f"{query} {category}".strip() if category != "general" else query.strip()
    errors: list[str] = []

    # 1. Primary: DuckDuckGo live web search
    ddgs_cls = None
    try:
        from ddgs import DDGS

        ddgs_cls = DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS

            ddgs_cls = DDGS
        except ImportError:
            errors.append("ddgs package not installed")

    if ddgs_cls is not None:
        try:
            with ddgs_cls() as ddgs:
                tl = timelimit if timelimit in {"d", "w", "m", "y"} else None
                results = list(ddgs.text(enriched_query, max_results=max_results, timelimit=tl))
                if not results and tl:
                    results = list(ddgs.text(enriched_query, max_results=max_results))
                if not results and hasattr(ddgs, "news"):
                    results = list(ddgs.news(enriched_query, max_results=max_results))
                if results:
                    return {
                        "source": "duckduckgo_web_search",
                        "as_of_date": get_current_date_str(),
                        "query": enriched_query,
                        "results": [
                            {
                                "title": r.get("title"),
                                "snippet": r.get("body") or r.get("excerpt") or "",
                                "url": (r.get("href") or r.get("url") or "")
                                if str(r.get("href") or r.get("url") or "").startswith(("http://", "https://"))
                                else "",
                            }
                            for r in results
                        ],
                    }
        except Exception as exc:
            errors.append(f"duckduckgo: {exc}")

    # 2. Fallback: Bing News RSS (stdlib, no API key required)
    try:
        bing_results = _bing_news_rss_fallback(enriched_query, max_results=max_results)
        if bing_results:
            return {
                "source": "bing_news_rss",
                "as_of_date": get_current_date_str(),
                "query": enriched_query,
                "fallback_reason": "; ".join(errors) if errors else "No DuckDuckGo results",
                "results": bing_results,
            }
    except Exception as exc:
        errors.append(f"bing_news_rss: {exc}")

    # 3. Fallback: Google News RSS (stdlib, no API key required)
    try:
        rss_results = _google_news_rss_fallback(enriched_query, max_results=max_results)
        if rss_results:
            return {
                "source": "google_news_rss_fallback",
                "as_of_date": get_current_date_str(),
                "query": enriched_query,
                "fallback_reason": "; ".join(errors) if errors else "No DuckDuckGo results",
                "results": rss_results,
            }
    except Exception as exc:
        errors.append(f"google_news_rss: {exc}")

    # 4. Fallback: Yahoo Finance public search JSON
    try:
        yf_results = _yahoo_finance_search_fallback(enriched_query, max_results=max_results)
        if yf_results:
            return {
                "source": "yahoo_finance_search",
                "as_of_date": get_current_date_str(),
                "query": enriched_query,
                "fallback_reason": "; ".join(errors) if errors else "No web search results",
                "results": yf_results,
            }
    except Exception as exc:
        errors.append(f"yahoo_search: {exc}")

    return {
        "source": "search_financial_web",
        "as_of_date": get_current_date_str(),
        "query": enriched_query,
        "error": f"All web search providers failed: {'; '.join(errors)}",
        "results": [],
    }


def get_wall_street_stock(symbol: str) -> dict[str, Any]:
    """Fetch live Wall Street / global stock, ETF, REIT, or index data via yfinance with web fallback."""
    clean_symbol = (symbol or "").strip().upper()
    if not clean_symbol:
        return {"error": "Stock symbol cannot be empty."}

    yf_error: str | None = None
    try:
        import yfinance as yf

        ticker = yf.Ticker(clean_symbol)
        info = ticker.info or {}
        fast = getattr(ticker, "fast_info", None)

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price is None and fast is not None:
            price = getattr(fast, "last_price", None)

        prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose")
        if prev_close is None and fast is not None:
            prev_close = getattr(fast, "previous_close", None)

        # Fallback to recent OHLCV history if quote fields are missing
        if price is None:
            hist = ticker.history(period="5d")
            if not hist.empty:
                price = round(float(hist["Close"].iloc[-1]), 4)
                if len(hist) >= 2 and prev_close is None:
                    prev_close = round(float(hist["Close"].iloc[-2]), 4)

        change_pct = None
        if price is not None and prev_close:
            change_pct = round(((float(price) - float(prev_close)) / float(prev_close)) * 100, 2)

        news_items = []
        for item in (ticker.news or [])[:3]:
            content = item.get("content", item)
            title = content.get("title") or item.get("title")
            if title:
                news_items.append(title)

        if price is not None:
            return {
                "source": "yfinance",
                "as_of_date": get_current_date_str(),
                "symbol": clean_symbol,
                "name": info.get("shortName") or info.get("longName") or clean_symbol,
                "currency": info.get("currency", "USD"),
                "price": price,
                "previous_close": prev_close,
                "change_percent": change_pct,
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "52w_high": info.get("fiftyTwoWeekHigh"),
                "52w_low": info.get("fiftyTwoWeekLow"),
                "sector": info.get("sector"),
                "recent_headlines": news_items,
            }
        yf_error = f"No live price returned by yfinance for '{clean_symbol}'."
    except Exception as exc:
        yf_error = str(exc)

    # Fallback to live web search for current stock price & news
    fallback = search_financial_web(
        query=f"{clean_symbol} stock price today news",
        category="wall street",
        max_results=4,
        timelimit="w",
    )
    fallback["symbol"] = clean_symbol
    fallback["yfinance_fallback_reason"] = yf_error
    return fallback


def _strip_html(html_text: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    no_script = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", no_script)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def curl_webpage(url: str, max_chars: int = 3500) -> dict[str, Any]:
    """Fetch and extract readable text from any live URL on the internet using curl."""
    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        return {"error": "URL must start with http:// or https://"}

    try:
        proc = subprocess.run(
            [
                "curl",
                "-sL",
                "--max-time",
                "12",
                "-A",
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                clean_url,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        html = proc.stdout or ""
        if proc.returncode != 0 or not html:
            return {
                "source": "curl_webpage",
                "url": clean_url,
                "error": f"curl failed (code={proc.returncode}): {proc.stderr.strip()}",
            }

        title_match = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.DOTALL | re.IGNORECASE)
        title = _strip_html(title_match.group(1)) if title_match else ""
        text = _strip_html(html)

        table_rows: list[list[str]] = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.DOTALL | re.IGNORECASE):
            cells = [_strip_html(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, flags=re.DOTALL | re.IGNORECASE)]
            cells = [c for c in cells if c]
            if len(cells) >= 2:
                table_rows.append(cells)
            if len(table_rows) >= 16:
                break

        out: dict[str, Any] = {
            "source": "curl_webpage",
            "as_of_date": get_current_date_str(),
            "url": clean_url,
            "title": title,
            "content": text[:max_chars],
        }
        if len(table_rows) >= 2:
            out["table_header"] = table_rows[0]
            out["table_rows"] = table_rows[1:15]
        return out
    except Exception as exc:
        return {"source": "curl_webpage", "url": clean_url, "error": str(exc)}


def search_and_read_web(
    query: str,
    max_results: int = 5,
    read_top_pages: int = 2,
    timelimit: str = "w",
) -> dict[str, Any]:
    """Search the entire internet for any topic and curl the top pages for full live content."""
    search_res = search_financial_web(
        query=query,
        category="general",
        max_results=max_results,
        timelimit=timelimit,
    )
    results = search_res.get("results") or []
    pages: list[dict[str, Any]] = []
    for item in results[:max(0, read_top_pages)]:
        url = item.get("url")
        if url:
            page = curl_webpage(url, max_chars=2500)
            pages.append(page)

    return {
        "source": "search_and_read_web",
        "as_of_date": get_current_date_str(),
        "query": query,
        "search_results": results,
        "curled_pages": pages,
        "search_error": search_res.get("error"),
    }


def get_nepse_stock(symbol: str = "", top_n: int = 5) -> dict[str, Any]:
    """Fetch NEPSE (Nepal Stock Exchange) market data via API, or open-internet search + curl."""
    clean_symbol = (symbol or "").strip().upper()

    try:
        from nepse_data_api import Nepse

        nepse = Nepse()
        status = nepse.get_market_status()
        if clean_symbol:
            stocks = nepse.get_stocks()
            match = next(
                (s for s in stocks if str(s.get("symbol", "")).upper() == clean_symbol),
                None,
            )
            if match:
                return {
                    "source": "nepse-data-api",
                    "as_of_date": get_current_date_str(),
                    "market_status": status,
                    "stock": match,
                }
            raise ValueError(f"Symbol '{clean_symbol}' not found in NEPSE live list.")

        gainers = nepse.get_top_gainers(limit=top_n)
        return {
            "source": "nepse-data-api",
            "as_of_date": get_current_date_str(),
            "market_status": status,
            "top_gainers": gainers,
        }
    except Exception as api_err:
        query = (
            f"NEPSE {clean_symbol} live share price today"
            if clean_symbol
            else "NEPSE index live market summary today"
        )
        fallback = search_and_read_web(
            query=query,
            max_results=top_n,
            read_top_pages=2,
            timelimit="w",
        )
        fallback["nepse_api_note"] = f"Direct NEPSE API unavailable ({api_err}); searched open web and curled top pages."
        return fallback


def _collect_section_updates(queries: list[str], max_results: int = 5) -> dict[str, Any]:
    """Search the open web with fallback queries and curl top pages for tables or article items."""
    res: dict[str, Any] = {}
    for q in queries:
        res = search_and_read_web(query=q, max_results=max_results, read_top_pages=2, timelimit="m")
        if res.get("search_results"):
            break

    items: list[dict[str, Any]] = []
    for page in res.get("curled_pages") or []:
        if page.get("table_rows"):
            header = page.get("table_header") or []
            for row in page["table_rows"][:10]:
                if header and len(header) == len(row):
                    items.append({"row": dict(zip(header, row)), "url": page.get("url")})
                else:
                    items.append({"row": " | ".join(row), "url": page.get("url")})

    return {
        "query": res.get("query", queries[0]),
        "items": items[:12],
        "links": res.get("search_results") or [],
        "error": res.get("search_error"),
    }


def get_nepse_news_and_dividends(
    topic: str = "dividend",
    symbol: str = "",
    max_results: int = 6,
) -> dict[str, Any]:
    """Fetch structured NEPSE dividend, bonus share, IPO, AGM, and news updates via open-web search + curl."""
    clean_topic = (topic or "dividend").strip()
    clean_symbol = (symbol or "").strip().upper()
    tl = clean_topic.lower()

    if not clean_symbol and any(k in tl for k in ["dividend", "bonus", "ipo", "all"]) and "right share" not in tl:
        div_queries = [
            f"NEPSE {clean_symbol} proposed dividend announcement".strip(),
            f"NEPSE {clean_symbol} dividend bonus share announcement".strip(),
        ]
        ipo_queries = [
            f"NEPSE {clean_symbol} upcoming open IPO".strip(),
            f"NEPSE {clean_symbol} IPO".strip(),
        ]
        div_section = _collect_section_updates(div_queries, max_results=5)
        ipo_section = _collect_section_updates(ipo_queries, max_results=5)
        combined_links = (div_section.get("links") or [])[:4] + (ipo_section.get("links") or [])[:4]
        return {
            "source": "search_and_read_web",
            "as_of_date": get_current_date_str(),
            "topic": clean_topic,
            "symbol": clean_symbol or None,
            "dividends_and_bonus": div_section,
            "ipo_updates": ipo_section,
            "results": combined_links,
        }

    query = f"NEPSE {clean_symbol} {clean_topic}".strip()
    res = search_and_read_web(query=query, max_results=max_results, read_top_pages=2, timelimit="m")
    if not res.get("search_results") and clean_symbol:
        res = search_and_read_web(
            query=f"{clean_symbol} {clean_topic}".strip(),
            max_results=max_results,
            read_top_pages=2,
            timelimit="m",
        )
    res["topic"] = clean_topic
    if clean_symbol:
        res["symbol"] = clean_symbol
    return res


def get_real_estate_market(topic_or_reit: str) -> dict[str, Any]:
    """Get real estate market insights via REIT ticker lookup (if applicable) + live web search."""
    cleaned = (topic_or_reit or "").strip()
    if not cleaned:
        return {"error": "Please provide a REIT ticker or real estate topic/region."}

    is_ticker = cleaned.isupper() and 1 <= len(cleaned) <= 5 and cleaned.isalpha()
    response: dict[str, Any] = {
        "as_of_date": get_current_date_str(),
        "query": cleaned,
    }
    if is_ticker:
        response["reit_quote"] = get_wall_street_stock(cleaned)

    response["web_insights"] = search_financial_web(
        query=f"{cleaned} real estate market trends prices",
        category="real estate",
        max_results=4,
        timelimit="m",
    )
    return response


TOOL_REGISTRY = {
    "search_and_read_web": search_and_read_web,
    "curl_webpage": curl_webpage,
    "get_wall_street_stock": get_wall_street_stock,
    "get_nepse_stock": get_nepse_stock,
    "get_nepse_news_and_dividends": get_nepse_news_and_dividends,
    "search_financial_web": search_financial_web,
    "get_real_estate_market": get_real_estate_market,
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_wall_street_stock",
            "description": "Fetch live Wall Street or global stock, ETF, REIT, or index data (e.g., AAPL, NVDA, ^GSPC, VNQ, O).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Ticker symbol, e.g. AAPL, TSLA, ^GSPC, VNQ.",
                    }
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_nepse_stock",
            "description": "Fetch live Nepal Stock Exchange (NEPSE) market status, top gainers, or a specific NEPSE company symbol (e.g., NABIL, NTC, HIDCL).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Optional NEPSE ticker symbol (leave empty for market overview/top gainers).",
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Number of top gainers or search results to return.",
                        "default": 5,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_and_read_web",
            "description": "Search the entire live internet (like ChatGPT/Gemini) for any query and automatically curl the top web pages to read their full live content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Any open-web search query."},
                    "max_results": {"type": "integer", "default": 5},
                    "read_top_pages": {"type": "integer", "default": 2},
                    "timelimit": {"type": "string", "default": "w"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "curl_webpage",
            "description": "Fetch and read the live text content of any specific http/https URL using curl.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL to read."},
                    "max_chars": {"type": "integer", "default": 3500},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_nepse_news_and_dividends",
            "description": "Fetch current NEPSE news and corporate actions from ShareSansar, MeroShare, and MeroLagani (dividends, bonus shares, right shares, IPOs, AGM, book closure).",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic such as 'dividend', 'bonus share', 'IPO', 'right share', 'book closure', 'AGM', or 'news'.",
                        "default": "dividend",
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Optional NEPSE company symbol (e.g., NABIL, NTC).",
                        "default": "",
                    },
                    "max_results": {"type": "integer", "default": 6},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_financial_web",
            "description": "Search the live internet for current financial news, earnings, macroeconomics, commodities, crypto, NEPSE, or Wall Street updates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "category": {
                        "type": "string",
                        "description": "Market category: general, nepse, wall street, real estate, crypto.",
                        "default": "general",
                    },
                    "max_results": {"type": "integer", "default": 5},
                    "timelimit": {
                        "type": "string",
                        "description": "Recency filter: 'd' (day), 'w' (week), 'm' (month), 'y' (year), '' (any).",
                        "default": "w",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_real_estate_market",
            "description": "Get live real estate market trends, mortgage rates, property news, or REIT stock quotes (e.g., VNQ, O, 'Kathmandu real estate', 'US housing market').",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic_or_reit": {
                        "type": "string",
                        "description": "REIT ticker symbol or real estate region/topic.",
                    }
                },
                "required": ["topic_or_reit"],
            },
        },
    },
]


def parse_tool_call_json(raw_text: str) -> dict[str, Any]:
    """Parse a model-emitted tool call JSON block, tolerating minor formatting quirks."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Tool call payload is not a JSON object.")
        return parsed


def execute_tool_call(name: str, arguments: str | dict[str, Any]) -> str:
    """Execute a tool call by name and return a JSON-serialized string result."""
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}", "available_tools": list(TOOL_REGISTRY)})

    try:
        parsed_args = parse_tool_call_json(arguments) if isinstance(arguments, str) else (arguments or {})
        result = fn(**parsed_args)
    except Exception as exc:
        result = {"error": f"Tool '{name}' execution failed: {exc}"}

    return json.dumps(result, ensure_ascii=False, default=str)
