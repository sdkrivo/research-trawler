import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from scraper import (
    _domain,
    _build_result,
    _extract_with_trafilatura,
    _extract_with_newspaper,
    scrape_many,
    _MIN_WORDS,
)

SAMPLE_URL = "https://www.example.com/article/123"
LONG_TEXT = " ".join(["word"] * 200)   # 200 words — above _MIN_WORDS threshold
SHORT_TEXT = " ".join(["word"] * 50)   # 50 words — below threshold


# ---------------------------------------------------------------------------
# _domain
# ---------------------------------------------------------------------------

class TestDomain:
    def test_strips_www(self):
        assert _domain("https://www.example.com/path") == "example.com"

    def test_no_www(self):
        assert _domain("https://reuters.com/article") == "reuters.com"

    def test_subdomain_preserved(self):
        assert _domain("https://pmc.ncbi.nlm.nih.gov/articles/123") == "pmc.ncbi.nlm.nih.gov"

    def test_http_scheme(self):
        assert _domain("http://www.bbc.co.uk/news") == "bbc.co.uk"

    def test_path_and_query_ignored(self):
        assert _domain("https://example.com/a/b?q=1#frag") == "example.com"


# ---------------------------------------------------------------------------
# _build_result
# ---------------------------------------------------------------------------

class TestBuildResult:
    def test_fetch_ok_true_when_above_min_words(self):
        result = _build_result(SAMPLE_URL, "Title", LONG_TEXT, None, None)
        assert result["fetch_ok"] is True
        assert result["word_count"] == 200

    def test_fetch_ok_false_when_below_min_words(self):
        result = _build_result(SAMPLE_URL, "Title", SHORT_TEXT, None, None)
        assert result["fetch_ok"] is False
        assert result["word_count"] == 50

    def test_fetch_ok_false_on_empty_text(self):
        result = _build_result(SAMPLE_URL, "Title", "", None, None)
        assert result["fetch_ok"] is False
        assert result["word_count"] == 0

    def test_domain_extracted_from_url(self):
        result = _build_result(SAMPLE_URL, "Title", LONG_TEXT, None, None)
        assert result["domain"] == "example.com"

    def test_all_fields_present(self):
        result = _build_result(SAMPLE_URL, "Title", LONG_TEXT, "Author", "2024-01-01")
        expected_keys = {"url", "title", "text", "author", "date", "domain", "word_count", "fetch_ok"}
        assert set(result.keys()) == expected_keys

    def test_none_author_and_date_preserved(self):
        result = _build_result(SAMPLE_URL, "Title", LONG_TEXT, None, None)
        assert result["author"] is None
        assert result["date"] is None

    def test_exact_min_words_boundary(self):
        text = " ".join(["word"] * _MIN_WORDS)
        result = _build_result(SAMPLE_URL, "Title", text, None, None)
        assert result["fetch_ok"] is True

    def test_one_below_min_words_boundary(self):
        text = " ".join(["word"] * (_MIN_WORDS - 1))
        result = _build_result(SAMPLE_URL, "Title", text, None, None)
        assert result["fetch_ok"] is False


# ---------------------------------------------------------------------------
# _extract_with_trafilatura
# ---------------------------------------------------------------------------

class TestExtractWithTrafilatura:
    @patch("scraper.trafilatura.bare_extraction")
    def test_returns_dict_on_success(self, mock_extract):
        metadata = MagicMock()
        metadata.as_dict.return_value = {
            "title": "Test Article",
            "text": LONG_TEXT,
            "author": "Dr. Smith",
            "date": "2024-01-15",
        }
        mock_extract.return_value = metadata

        result = _extract_with_trafilatura("<html></html>", SAMPLE_URL)
        assert result is not None
        assert result["fetch_ok"] is True
        assert result["title"] == "Test Article"
        assert result["author"] == "Dr. Smith"

    @patch("scraper.trafilatura.bare_extraction")
    def test_returns_none_when_no_text(self, mock_extract):
        metadata = MagicMock()
        metadata.as_dict.return_value = {"title": "Title", "text": "", "author": None, "date": None}
        mock_extract.return_value = metadata

        assert _extract_with_trafilatura("<html></html>", SAMPLE_URL) is None

    @patch("scraper.trafilatura.bare_extraction")
    def test_returns_none_when_extraction_fails(self, mock_extract):
        mock_extract.return_value = None
        assert _extract_with_trafilatura("<html></html>", SAMPLE_URL) is None

    @patch("scraper.trafilatura.bare_extraction")
    def test_fetch_ok_false_when_text_too_short(self, mock_extract):
        metadata = MagicMock()
        metadata.as_dict.return_value = {
            "title": "Title", "text": SHORT_TEXT, "author": None, "date": None
        }
        mock_extract.return_value = metadata

        result = _extract_with_trafilatura("<html></html>", SAMPLE_URL)
        assert result is not None
        assert result["fetch_ok"] is False


# ---------------------------------------------------------------------------
# scrape_many (aiohttp mocked)
# ---------------------------------------------------------------------------

class TestScapeMany:
    def _make_mock_response(self, html: str, status: int = 200):
        resp = AsyncMock()
        resp.status = status
        resp.text = AsyncMock(return_value=html)
        resp.__aenter__ = AsyncMock(return_value=resp)
        resp.__aexit__ = AsyncMock(return_value=False)
        return resp

    def _make_mock_session(self, html: str, status: int = 200):
        resp = self._make_mock_response(html, status)
        session = AsyncMock()
        session.get = MagicMock(return_value=resp)
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        return session

    @patch("scraper.trafilatura.bare_extraction")
    @patch("scraper.aiohttp.ClientSession")
    def test_returns_one_result_per_url(self, MockSession, mock_extract):
        metadata = MagicMock()
        metadata.as_dict.return_value = {"title": "T", "text": LONG_TEXT, "author": None, "date": None}
        mock_extract.return_value = metadata
        MockSession.return_value = self._make_mock_session("<html>article</html>")

        results = asyncio.run(scrape_many(["https://a.com", "https://b.com"]))
        assert len(results) == 2

    @patch("scraper.trafilatura.bare_extraction")
    @patch("scraper.aiohttp.ClientSession")
    def test_http_error_returns_fetch_ok_false(self, MockSession, mock_extract):
        mock_extract.return_value = None
        MockSession.return_value = self._make_mock_session("", status=403)

        results = asyncio.run(scrape_many(["https://paywalled.com"]))
        assert results[0]["fetch_ok"] is False

    @patch("scraper.trafilatura.bare_extraction")
    @patch("scraper.aiohttp.ClientSession")
    def test_preserves_url_order(self, MockSession, mock_extract):
        urls = ["https://first.com", "https://second.com", "https://third.com"]
        metadata = MagicMock()
        metadata.as_dict.return_value = {"title": "", "text": LONG_TEXT, "author": None, "date": None}
        mock_extract.return_value = metadata
        MockSession.return_value = self._make_mock_session("<html></html>")

        results = asyncio.run(scrape_many(urls))
        assert [r["url"] for r in results] == urls
