import time
import os
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
from typing import List
from ddgs import DDGS


USER_AGENT = "ResearchTrawler/0.1 (research automation; contact: sdkrivo@gmail.com)"


# ---------------------------------------------------------------------------
# robots.txt cache — one parser per domain per process lifetime
# ---------------------------------------------------------------------------
_robots_cache: dict[str, RobotFileParser] = {}


def _can_fetch(url: str, user_agent: str = USER_AGENT) -> bool:
    """Return True if robots.txt permits fetching this URL."""
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    if base not in _robots_cache:
        rp = RobotFileParser()
        rp.set_url(f"{base}/robots.txt")
        try:
            rp.read()
        except Exception:
            # If robots.txt is unreachable, assume allowed
            rp.allow_all = True
        _robots_cache[base] = rp

    return _robots_cache[base].can_fetch(user_agent, url)


# ---------------------------------------------------------------------------
# DuckDuckGo backend
# ---------------------------------------------------------------------------
class DuckDuckGoBackend:
    name = "duckduckgo"

    def __init__(self, delay: float = 1.5):
        self.delay = delay

    def search(self, query: str, n_results: int = 5) -> List[dict]:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=n_results * 2):
                url = r.get("href", "")
                if not url:
                    continue
                results.append({
                    "title": r.get("title", ""),
                    "url": url,
                    "snippet": r.get("body", ""),
                })
                if len(results) >= n_results:
                    break
        time.sleep(self.delay)
        return results


# ---------------------------------------------------------------------------
# Brave Search backend (stub — fill in when API key is available)
# ---------------------------------------------------------------------------
class BraveSearchBackend:
    name = "brave"

    def __init__(self, api_key: str | None = None, delay: float = 1.5):
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        self.delay = delay

    def search(self, query: str, n_results: int = 5) -> List[dict]:
        if not self.api_key:
            raise EnvironmentError(
                "Brave Search requires BRAVE_API_KEY in environment or .env file."
            )
        # TODO: implement when API key is available
        # import requests
        # resp = requests.get(
        #     "https://api.search.brave.com/res/v1/web/search",
        #     headers={"Accept": "application/json", "X-Subscription-Token": self.api_key},
        #     params={"q": query, "count": n_results},
        #     timeout=10,
        # )
        # resp.raise_for_status()
        # hits = resp.json().get("web", {}).get("results", [])
        # return [{"title": h["title"], "url": h["url"], "snippet": h.get("description", "")} for h in hits]
        raise NotImplementedError("BraveSearchBackend not yet implemented.")


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
def search(
    query: str,
    n_results: int = 5,
    delay: float = 1.5,
    respect_robots: bool = True,
    backend: str = "duckduckgo",
) -> List[dict]:
    """
    Search for query and return up to n_results results.

    Each result: {"title": str, "url": str, "snippet": str}

    URLs blocked by robots.txt are filtered out when respect_robots=True.
    """
    if backend == "brave":
        engine = BraveSearchBackend(delay=delay)
    else:
        engine = DuckDuckGoBackend(delay=delay)

    raw = engine.search(query, n_results=n_results * 2 if respect_robots else n_results)

    if respect_robots:
        raw = [r for r in raw if _can_fetch(r["url"])]

    return raw[:n_results]
