"""Unit tests for the G3 harness-plan items implemented in finance_agent/tools.py:
H1 (sec.gov URL allowlist for parse_html_page), H2 (retrieve_information key
feedback), H4 (shared UA + async rate limiters + 403/429 tool errors).
"""

import inspect
import logging
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from finance_agent import tools as tools_mod
from finance_agent.tools import (
    EDGARSearch,
    ParseHtmlPage,
    PriceHistory,
    RetrieveInformation,
    TavilyWebSearch,
    USER_AGENT,
    _AsyncRateLimiter,
    _PRICING_RATE_LIMITER,
    _SEC_RATE_LIMITER,
    _rate_limiter_for_url,
    _sec_url_block_message,
    _urls_from_edgar_results,
)

LOGGER = logging.getLogger("test_g3_tools")

SEC_INDEX_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/"
    "000032019324000123/000032019324000123-index.htm"
)
SEC_DIR_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/"


def _http_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(
        request_info=MagicMock(), history=(), status=status, message=f"HTTP {status}"
    )


class _CacheOffTestCase(unittest.IsolatedAsyncioTestCase):
    """Disables the disk cache for the duration of each test."""

    def setUp(self) -> None:
        self._cache_patch = patch.object(tools_mod, "TOOL_CACHE_DIR", "off")
        self._cache_patch.start()
        self.addCleanup(self._cache_patch.stop)


class H1UrlAllowlistTests(_CacheOffTestCase):
    async def test_parse_html_page_blocks_unseen_sec_url(self) -> None:
        tool = ParseHtmlPage()
        tool._parse_html_page = AsyncMock(return_value="should not be fetched")
        state: dict = {"_seen_urls": {SEC_INDEX_URL, "https://example.com/a"}}
        url = (
            "https://www.sec.gov/Archives/edgar/data/999999/"
            "000000000099000001/000000000099000001-index.htm"
        )
        out = await tool.execute({"url": url, "key": "doc"}, state, LOGGER)
        self.assertTrue(out.error)
        self.assertIn("edgar_search", out.output)
        self.assertIn("web_search", out.output)
        self.assertIn("Seen URLs", out.output)
        self.assertIn(SEC_INDEX_URL, out.output)  # seen URLs are listed (cap 10)
        tool._parse_html_page.assert_not_called()
        self.assertNotIn("doc", state)

    async def test_parse_html_page_allows_seen_sec_url_exact_and_directory_prefix(self) -> None:
        tool = ParseHtmlPage()
        tool._parse_html_page = AsyncMock(return_value="hello page")
        # exact match
        state: dict = {"_seen_urls": {SEC_INDEX_URL}}
        out = await tool.execute({"url": SEC_INDEX_URL, "key": "doc1"}, state, LOGGER)
        self.assertFalse(out.error)
        self.assertEqual(state["doc1"], "hello page")
        # directory prefix match (filing dir returned by edgar_search)
        state2: dict = {"_seen_urls": {SEC_DIR_URL}}
        out2 = await tool.execute({"url": SEC_INDEX_URL, "key": "doc2"}, state2, LOGGER)
        self.assertFalse(out2.error)
        self.assertEqual(state2["doc2"], "hello page")

    async def test_parse_html_page_allows_non_sec_host(self) -> None:
        tool = ParseHtmlPage()
        tool._parse_html_page = AsyncMock(return_value="web page")
        out = await tool.execute(
            {"url": "https://example.com/article", "key": "web"}, {}, LOGGER
        )
        self.assertFalse(out.error)
        self.assertIn("SUCCESS", out.output)

    async def test_web_search_records_result_urls_in_state(self) -> None:
        tool = TavilyWebSearch(tavily_api_key="test-key")
        results = [
            {"url": SEC_INDEX_URL, "title": "filing"},
            {"url": "https://example.com/b", "title": "other"},
            {"title": "no url"},
        ]
        with patch.object(tool, "_execute_search", AsyncMock(return_value=results)):
            state: dict = {}
            out = await tool.execute({"search_query": "q"}, state, LOGGER)
        self.assertFalse(out.error)
        self.assertEqual(state["_seen_urls"], {SEC_INDEX_URL, "https://example.com/b"})

    async def test_edgar_search_records_archive_urls_in_state(self) -> None:
        tool = EDGARSearch(sec_api_key="test-key")
        filings = [
            {
                "accessionNo": "0000320193-24-000123",
                "cik": "0000320193",
                "formType": "10-K",
                "filedAt": "2024-01-01",
                "companyNameLong": "Apple",
            }
        ]
        with patch.object(tool, "_execute_search", AsyncMock(return_value=filings)):
            state: dict = {}
            out = await tool.execute({"search_query": "apple"}, state, LOGGER)
        self.assertFalse(out.error)
        expected_dir = (
            "https://www.sec.gov/Archives/edgar/data/0000320193/"
            "000032019324000123/"
        )
        expected_index = f"{expected_dir}0000320193-24-000123-index.htm"
        self.assertEqual(state["_seen_urls"], {expected_dir, expected_index})

    async def test_edgar_url_builder_skips_incomplete_hits(self) -> None:
        self.assertEqual(_urls_from_edgar_results([{"cik": "", "accessionNo": ""}]), [])
        self.assertEqual(_urls_from_edgar_results(None), [])

    async def test_disk_cache_preserves_seen_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tools_mod, "TOOL_CACHE_DIR", tmp):
                tool = TavilyWebSearch(tavily_api_key="test-key")
                results = [{"url": SEC_INDEX_URL, "title": "filing"}]
                with patch.object(tool, "_execute_search", AsyncMock(return_value=results)):
                    state1: dict = {}
                    out1 = await tool.execute({"search_query": "q"}, state1, LOGGER)
                    self.assertFalse(out1.error)
                    self.assertIn(SEC_INDEX_URL, state1["_seen_urls"])
                    # Fresh state + identical args -> cache hit; _seen_urls must be restored as a set.
                    state2: dict = {}
                    out2 = await tool.execute({"search_query": "q"}, state2, LOGGER)
                    self.assertFalse(out2.error)
                    self.assertIsInstance(state2["_seen_urls"], set)
                    self.assertIn(SEC_INDEX_URL, state2["_seen_urls"])
                    # Cache hit merges with pre-existing seen URLs instead of overwriting them.
                    state3: dict = {"_seen_urls": {"https://example.com/pre"}}
                    out3 = await tool.execute({"search_query": "q"}, state3, LOGGER)
                    self.assertFalse(out3.error)
                    self.assertEqual(
                        state3["_seen_urls"], {SEC_INDEX_URL, "https://example.com/pre"}
                    )

    def test_sec_url_block_message_lists_at_most_10(self) -> None:
        seen = {f"https://www.sec.gov/x/{i}" for i in range(15)}
        msg = _sec_url_block_message("https://www.sec.gov/y/1", {"_seen_urls": seen})
        self.assertIsNotNone(msg)
        self.assertIn("up to 10", msg or "")
        listed = [line.strip("- ") for line in (msg or "").splitlines() if line.startswith("  - ")]
        self.assertEqual(len(listed), 10)
        self.assertNotIn("https://www.sec.gov/x/9", msg or "")  # sorted order drops the tail
        self.assertIsNone(_sec_url_block_message("https://example.com/x", {}))


class H2RetrieveInformationFeedbackTests(_CacheOffTestCase):
    def _tool(self) -> RetrieveInformation:
        return RetrieveInformation(llm=MagicMock())

    def test_missing_placeholder_lists_available_keys(self) -> None:
        state = {"filing_10k": "text", "_seen_urls": {"https://x"}}
        with self.assertRaises(ValueError) as cm:
            self._tool()._validate_inputs("Summarize this please", [], state)
        msg = str(cm.exception)
        self.assertIn("{{key_name}}", msg)
        self.assertIn("filing_10k", msg)
        self.assertNotIn("_seen_urls", msg)  # internal keys are hidden
        self.assertIn("parse_html_page", msg)

    def test_unknown_key_lists_keys_capped_at_20(self) -> None:
        state = {f"key_{i:02d}": "v" for i in range(30)}
        with self.assertRaises(KeyError) as cm:
            self._tool()._validate_inputs("Extract {{missing}}", [], state)
        msg = str(cm.exception)
        self.assertIn("missing", msg)
        self.assertIn("key_19", msg)
        self.assertNotIn("key_20", msg)
        self.assertIn("30 keys total", msg)
        self.assertIn("parse_html_page", msg)

    def test_empty_storage_says_call_parse_html_page_first(self) -> None:
        with self.assertRaises(ValueError) as cm:
            self._tool()._validate_inputs("no placeholder at all", [], {})
        self.assertIn("call parse_html_page first", str(cm.exception))
        with self.assertRaises(KeyError) as cm2:
            self._tool()._validate_inputs("x {{doc}}", [], {})
        self.assertIn("call parse_html_page first", str(cm2.exception))

    async def test_execute_returns_key_feedback_as_tool_error(self) -> None:
        tool = self._tool()
        state = {"filing_10k": "text"}
        out = await tool.execute({"prompt": "Summarize {{nope}}"}, state, LOGGER)
        self.assertTrue(out.error)
        self.assertIn("filing_10k", out.output)
        self.assertIn("parse_html_page", out.output)
        out2 = await tool.execute({"prompt": "no keys"}, {}, LOGGER)
        self.assertTrue(out2.error)
        self.assertIn("parse_html_page", out2.output)


class H4RateLimitHygieneTests(_CacheOffTestCase):
    def test_single_shared_user_agent_constant(self) -> None:
        self.assertTrue(USER_AGENT.startswith("ValsAI"))
        self.assertIn("@", USER_AGENT)
        src = inspect.getsource(tools_mod)
        self.assertNotIn("your-real-email", src)
        # both former hardcoded UAs now route through the shared constant
        self.assertGreaterEqual(src.count('headers={"User-Agent": USER_AGENT}'), 2)

    def test_rate_limiter_for_url_mapping(self) -> None:
        self.assertIs(
            _rate_limiter_for_url("https://efts.sec.gov/LATEST/search-index"),
            _SEC_RATE_LIMITER,
        )
        self.assertIs(_rate_limiter_for_url(SEC_INDEX_URL), _SEC_RATE_LIMITER)
        self.assertIs(
            _rate_limiter_for_url("https://api.tiingo.com/tiingo/daily/AAPL/prices"),
            _PRICING_RATE_LIMITER,
        )
        self.assertIsNone(_rate_limiter_for_url("https://example.com/"))
        self.assertIsNone(_rate_limiter_for_url("https://api.tavily.com/"))

    async def test_rate_limiter_enforces_min_interval(self) -> None:
        limiter = _AsyncRateLimiter(100)  # 10 ms min interval
        start = time.monotonic()
        for _ in range(6):
            await limiter.acquire()
        elapsed = time.monotonic() - start
        # 6 acquisitions need 5 intervals of >=10ms (small tolerance for clock granularity)
        self.assertGreaterEqual(elapsed, 0.04)

    async def test_edgar_403_and_429_return_rate_limited_tool_error(self) -> None:
        for status in (403, 429):
            tool = EDGARSearch(sec_api_key="test-key")
            with patch.object(
                tool, "_execute_search", AsyncMock(side_effect=_http_error(status))
            ):
                out = await tool.execute({"search_query": "q"}, {}, LOGGER)
            self.assertTrue(out.error)
            self.assertIn("Rate limited", out.output)
            self.assertIn(f"HTTP {status}", out.output)
            self.assertIn("different query", out.output)

    async def test_parse_html_page_429_returns_rate_limited_tool_error(self) -> None:
        tool = ParseHtmlPage()
        with patch.object(
            tool, "_parse_html_page", AsyncMock(side_effect=_http_error(429))
        ):
            out = await tool.execute(
                {"url": "https://example.com/x", "key": "k"}, {}, LOGGER
            )
        self.assertTrue(out.error)
        self.assertIn("Rate limited", out.output)
        self.assertIn("HTTP 429", out.output)

    async def test_price_history_429_returns_rate_limited_tool_error(self) -> None:
        tool = PriceHistory(api_key="test-key")
        with patch.object(tool, "_fetch", AsyncMock(side_effect=_http_error(429))):
            out = await tool.execute(
                {
                    "ticker": "AAPL",
                    "start_date": "2024-01-01",
                    "end_date": "2024-02-01",
                    "asset_class": "equity",
                },
                {},
                LOGGER,
            )
        self.assertTrue(out.error)
        self.assertIn("Rate limited", out.output)
        self.assertIn("HTTP 429", out.output)
        self.assertIn("api.tiingo.com", out.output)

    def test_sec_url_block_message_helper(self) -> None:
        self.assertIsNone(
            _sec_url_block_message(SEC_INDEX_URL, {"_seen_urls": {SEC_INDEX_URL}})
        )
        msg = _sec_url_block_message("https://www.sec.gov/ghost", {})
        self.assertIsNotNone(msg)
        self.assertIn("(none yet)", msg or "")


if __name__ == "__main__":
    unittest.main()
