"""Read a page: plain fetch first, Firecrawl or Jina Reader when that comes back thin (JavaScript pages)."""
from __future__ import annotations

import logging
import os
import re

import httpx

from tools.market_tools import curl_webpage

log = logging.getLogger("qwen_financial.reader")


def _firecrawl(base: str, url: str) -> str:
    """Self-hosted Firecrawl: renders JavaScript, returns Markdown. No token needed."""
    res = httpx.post(f"{base}/v2/scrape", json={"url": url, "formats": ["markdown"]}, timeout=60)
    res.raise_for_status()
    data = res.json().get("data") or {}
    date = str((data.get("metadata") or {}).get("publishedTime") or "")
    header = f"Published Time: {date}\n" if date else ""
    return header + (data.get("markdown") or "")


def read_page(url: str, max_chars: int = 40000) -> dict[str, str]:
    text = curl_webpage(url, max_chars).get("content", "")
    if len(text) >= 1500 or not url.startswith(("http://", "https://")):
        return {"content": text}
    firecrawl = os.getenv("FIRECRAWL_URL", "").rstrip("/")
    try:
        better = ""
        if firecrawl:
            better = _firecrawl(firecrawl, url)
        elif os.getenv("USE_JINA") == "1":
            key = os.getenv("JINA_API_KEY", "")
            res = httpx.get(f"https://r.jina.ai/{url}", timeout=40,
                            headers={"Authorization": f"Bearer {key}"} if key else {})
            res.raise_for_status()
            better = res.text
        if len(better) > len(text):
            text = better[:max_chars]
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        log.warning("Reader failed for %s: %s", url, exc)
    return {"content": text}


def published(url: str, text: str) -> str:
    """Publish date only from the URL or the reader's header, never a random date in the page."""
    m = (re.search(r"Published Time:\s*(\d{4}-\d{2}-\d{2})", text[:1500])
         or re.search(r"(20\d\d[-/]\d\d[-/]\d\d)", url))
    return m.group(1).replace("/", "-") if m else ""


def check_citations(answer: str, count: int) -> str:
    """Drop citation numbers that point to no source, and flag uncited answers."""
    cited = []

    def keep(m: re.Match) -> str:
        if 1 <= int(m.group(1)) <= count:
            cited.append(m.group(1))
            return m.group(0)
        return ""

    answer = re.sub(r"\[(\d+)\]", keep, answer)
    return answer if cited else f"{answer}\n\nUnverified: the model did not cite a source for this."
