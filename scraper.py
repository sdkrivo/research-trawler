import asyncio
import aiohttp
import trafilatura
from urllib.parse import urlparse
from typing import List

try:
    from newspaper import Article as NewsArticle
    _NEWSPAPER_AVAILABLE = True
except ImportError:
    _NEWSPAPER_AVAILABLE = False

_SEMAPHORE_SIZE = 5
_DEFAULT_TIMEOUT = 10
_MIN_WORDS = 100

USER_AGENT = "ResearchTrawler/0.1 (research automation)"


def _domain(url: str) -> str:
    return urlparse(url).netloc.lstrip("www.")


def _build_result(url: str, title: str, text: str, author: str | None, date: str | None) -> dict:
    words = text.split() if text else []
    return {
        "url": url,
        "title": title or "",
        "text": text or "",
        "author": author,
        "date": date,
        "domain": _domain(url),
        "word_count": len(words),
        "fetch_ok": len(words) >= _MIN_WORDS,
    }


def _extract_with_trafilatura(html: str, url: str) -> dict | None:
    """Try trafilatura extraction. Returns None if content is too thin."""
    raw = trafilatura.bare_extraction(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=False,
    )
    if raw is None:
        return None
    # bare_extraction returns a metadata object; .as_dict() is the non-deprecated API
    result = raw.as_dict() if hasattr(raw, "as_dict") else raw
    if not result.get("text"):
        return None
    return _build_result(
        url=url,
        title=result.get("title") or "",
        text=result.get("text") or "",
        author=result.get("author"),
        date=result.get("date"),
    )


def _extract_with_newspaper(html: str, url: str) -> dict:
    """Newspaper4k fallback — inject pre-fetched HTML so no second request is made."""
    if not _NEWSPAPER_AVAILABLE:
        return _build_result(url, "", "", None, None)

    try:
        article = NewsArticle(url)
        # newspaper4k: pass html directly to download() to skip network fetch
        article.download(input_html=html)
        article.parse()
    except Exception:
        return _build_result(url, "", "", None, None)

    author = ", ".join(article.authors) if getattr(article, "authors", None) else None
    pub_date = getattr(article, "publish_date", None)
    date = pub_date.isoformat() if pub_date else None
    return _build_result(url, article.title or "", article.text or "", author, date)


async def _fetch_and_extract(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
    timeout: int,
) -> dict:
    async with semaphore:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                if resp.status >= 400:
                    return _build_result(url, "", "", None, None)
                html = await resp.text(errors="replace")
        except (aiohttp.ClientError, asyncio.TimeoutError, Exception):
            return _build_result(url, "", "", None, None)

    # CPU-bound extraction — run in thread pool to avoid blocking the event loop
    loop = asyncio.get_running_loop()

    result = await loop.run_in_executor(None, _extract_with_trafilatura, html, url)
    if result and result["fetch_ok"]:
        return result

    # Trafilatura came up short — try newspaper3k fallback
    fallback = await loop.run_in_executor(None, _extract_with_newspaper, html, url)
    if fallback and fallback["fetch_ok"]:
        return fallback

    # Return whatever we have (fetch_ok=False signals downstream to use search snippet)
    return result or fallback or _build_result(url, "", "", None, None)


async def scrape_many(
    urls: List[str],
    timeout: int = _DEFAULT_TIMEOUT,
    concurrency: int = _SEMAPHORE_SIZE,
) -> List[dict]:
    """Scrape multiple URLs concurrently. Returns results in the same order as input."""
    semaphore = asyncio.Semaphore(concurrency)
    headers = {"User-Agent": USER_AGENT}

    async with aiohttp.ClientSession(headers=headers) as session:
        tasks = [_fetch_and_extract(session, url, semaphore, timeout) for url in urls]
        return await asyncio.gather(*tasks)


def scrape(url: str, timeout: int = _DEFAULT_TIMEOUT) -> dict:
    """Synchronous single-URL scrape (convenience wrapper)."""
    return asyncio.run(scrape_many([url], timeout=timeout))[0]
