import asyncio
import functools
import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp
from bs4 import BeautifulSoup
from model_library.agent import Tool, ToolOutput
from model_library.base import LLM
from tavily import AsyncTavilyClient
from tavily.errors import BadRequestError

from simpleeval import SimpleEval

from .exceptions import (
    RetryExhaustedError,
    get_retry_policy,
    retry_http_errors,
    retry_with_policy,
)
from .key_rotator import KeyRotator, get_rotator


MAX_END_DATE = "2026-03-01"

# Single shared User-Agent for every outbound HTTP call. SEC EDGAR requires a
# descriptive UA with a contact address; keep one constant so all tools send
# the same identity. (G3 harness plan H4.)
USER_AGENT = "ValsAI finance-agent (research; contact: antoine@vals.ai)"

# Disk cache for read-only tools (web_search, edgar_search, price_history, parse_html_page).
# Repeated identical calls — common when the agent retries or re-asks across questions — are
# served from disk instead of hitting the API, which keeps tool latency down and avoids rate
# limits. The cache also snapshots any data-storage entries the tool wrote into `state`, so a
# cache hit restores them (parse_html_page results must remain retrievable via
# retrieve_information). Set TOOL_CACHE_DIR=off to disable. (Harness patch, see
# docs/LLM_Research.md section 6.)
TOOL_CACHE_DIR = os.environ.get("TOOL_CACHE_DIR", "cache")


def _tool_disk_cache(tool_name: str) -> Callable:
    """Cache a Tool.execute's ToolOutput (+ state side effects) on disk, keyed by tool name + args."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger):
            if TOOL_CACHE_DIR.lower() in ("", "off"):
                return await fn(self, args, state, logger)
            key = hashlib.sha256(
                json.dumps([tool_name, args], sort_keys=True, default=str).encode()
            ).hexdigest()
            cache_file = Path(TOOL_CACHE_DIR) / tool_name / f"{key}.json"
            if cache_file.exists():
                try:
                    payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    cached_state = dict(payload.get("state") or {})
                    # _seen_urls is a set; it is snapshotted as a sorted list. Merge (union)
                    # on restore so a cache hit never drops URLs already known to this state.
                    cached_seen = cached_state.pop(_SEEN_URLS_KEY, None)
                    if isinstance(cached_seen, list):
                        cached_seen = set(cached_seen)
                    state.update(cached_state)
                    if cached_seen:
                        existing = state.get(_SEEN_URLS_KEY) or set()
                        state[_SEEN_URLS_KEY] = set(existing) | set(cached_seen)
                    logger.info(f"{tool_name} cache hit ({key[:12]})")
                    return ToolOutput(**payload["output"])
                except Exception as e:
                    logger.warning(f"{tool_name} cache read failed, re-executing: {e}")
            before = set(state)
            result = await fn(self, args, state, logger)
            if not result.error:  # only cache successful outputs
                try:
                    snapshot = {k: state[k] for k in set(state) - before}
                    if _SEEN_URLS_KEY in state:
                        # Snapshot even when the key pre-existed the call (a set is not
                        # JSON-serializable, so store it as a sorted list).
                        snapshot[_SEEN_URLS_KEY] = sorted(str(u) for u in state[_SEEN_URLS_KEY])
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(
                        json.dumps(
                            {
                                "output": result.model_dump(mode="json"),
                                "state": snapshot,
                            }
                        ),
                        encoding="utf-8",
                    )
                except Exception as e:
                    logger.warning(f"{tool_name} cache write failed: {e}")
            return result

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# H1: URL allowlist. URLs surfaced by edgar_search/web_search outputs are
# recorded in state["_seen_urls"]; parse_html_page only fetches sec.gov URLs
# that appeared in those outputs (exact match, or inside a seen filing
# directory). (G3 harness plan H1.)
# ---------------------------------------------------------------------------

_SEEN_URLS_KEY = "_seen_urls"
_SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
_MAX_SEEN_URLS_LISTED = 10


def _url_host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _is_sec_host(host: str) -> bool:
    return "sec.gov" in host


def _record_seen_urls(state: dict[str, Any], urls: Iterable[str]) -> None:
    """Merge URLs surfaced by a search tool into state["_seen_urls"].

    A fresh set is assigned (not mutated in place) so the _tool_disk_cache
    wrapper snapshots the entry like any other state write.
    """
    new = {u for u in urls if isinstance(u, str) and u}
    if not new:
        return
    seen = state.get(_SEEN_URLS_KEY) or set()
    state[_SEEN_URLS_KEY] = set(seen) | new


def _urls_from_web_results(results: Any) -> list[str]:
    urls = []
    for item in results or []:
        if isinstance(item, dict) and isinstance(item.get("url"), str) and item["url"]:
            urls.append(item["url"])
    return urls


def _urls_from_edgar_results(results: Any) -> list[str]:
    """Build the sec.gov/Archives URLs for each EDGAR filing hit (directory + index page)."""
    urls = []
    for filing in results or []:
        if not isinstance(filing, dict):
            continue
        cik = str(filing.get("cik", "")).strip()
        accession = str(filing.get("accessionNo", "")).strip()
        if not cik or not accession:
            continue
        base = f"{_SEC_ARCHIVES_BASE}/{cik}/{accession.replace('-', '')}"
        urls.append(f"{base}/")
        urls.append(f"{base}/{accession}-index.htm")
    return urls


def _sec_url_block_message(url: str, state: dict[str, Any]) -> str | None:
    """Return an error message if `url` is a sec.gov URL not seen in prior tool outputs, else None."""
    host = _url_host(url)
    if not _is_sec_host(host):
        return None
    seen = state.get(_SEEN_URLS_KEY) or set()
    if url in seen:
        return None
    if any(isinstance(p, str) and p.endswith("/") and url.startswith(p) for p in seen):
        return None
    listed = sorted(str(u) for u in seen)[:_MAX_SEEN_URLS_LISTED]
    listing = "\n".join(f"  - {u}" for u in listed) if listed else "  (none yet)"
    return (
        f"ERROR: URL '{url}' was not found in prior tool outputs. "
        "Call edgar_search or web_search first and use a URL from its results — "
        "do not guess or construct SEC URLs yourself. "
        f"Seen URLs (up to {_MAX_SEEN_URLS_LISTED}):\n{listing}"
    )


# ---------------------------------------------------------------------------
# H4: rate-limit hygiene. Process-wide async rate limiters: <=8 req/s to
# *.sec.gov, <=2 req/s to the pricing API host. On HTTP 403/429 the tools
# return a rate-limited error telling the model to wait and retry with a
# different query, instead of tight-looping retries. (G3 harness plan H4.)
# ---------------------------------------------------------------------------

PRICING_API_HOST = "api.tiingo.com"


class _AsyncRateLimiter:
    """Async min-interval limiter: at most `rate_per_second` acquisitions per second, process-wide."""

    def __init__(self, rate_per_second: float) -> None:
        self._min_interval = 1.0 / rate_per_second
        self._lock = asyncio.Lock()
        self._next_slot = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_slot = max(now, self._next_slot) + self._min_interval


_SEC_RATE_LIMITER = _AsyncRateLimiter(8)  # <= 8 req/s to *.sec.gov
_PRICING_RATE_LIMITER = _AsyncRateLimiter(2)  # <= 2 req/s to the pricing API


def _rate_limiter_for_url(url: str) -> _AsyncRateLimiter | None:
    host = _url_host(url)
    if _is_sec_host(host):
        return _SEC_RATE_LIMITER
    if host == PRICING_API_HOST:
        return _PRICING_RATE_LIMITER
    return None


def _rate_limited_message(url: str, status: int) -> str:
    host = _url_host(url) or url
    return (
        f"Rate limited (HTTP {status}) by {host}: too many requests in a short window. "
        "Wait a while, then retry with a different query — do not repeat the same request in a tight loop."
    )


VALID_TOOLS = [
    "web_search",
    "retrieve_information",
    "parse_html_page",
    "edgar_search",
    "calculator",
    "price_history",
]

_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_date_format(field_name: str, value: str) -> None:
    if not _DATE_REGEX.match(value):
        raise ValueError(
            f"Invalid {field_name} format: '{value}'. Expected YYYY-MM-DD."
        )


SEARCH_COST_PATH_ENV = "VALKYRIE_SEARCH_COST_PATH"
# Annual Scale contract price, the rate Bills uses (provider-costs daily_ingest/balances.toml)
TAVILY_USD_PER_CREDIT = Decimal("0.0043")


def report_tavily_cost(response: dict[str, Any]) -> None:
    """Append a Tavily call's cost to the Valkyrie search cost report, when the run asks for one.

    The cost is the credits Tavily reports for the call (`include_usage=True`), keyed by its
    request id so Valkyrie counts a call once. A response without usage is not reported.
    """
    path = os.environ.get(SEARCH_COST_PATH_ENV)
    usage = response.get("usage")
    credits = usage.get("credits") if isinstance(usage, dict) else None
    if not path or isinstance(credits, bool) or not isinstance(credits, int | float):
        return
    if not math.isfinite(credits) or credits < 0:
        return
    charge = {"provider": "tavily", "amount_usd": str(TAVILY_USD_PER_CREDIT * Decimal(str(credits)))}
    request_id = response.get("request_id")
    if isinstance(request_id, str) and request_id:
        charge["source_id"] = request_id
    try:
        with open(path, "a", encoding="utf-8") as report:
            report.write(json.dumps(charge) + "\n")
    except OSError as e:
        logging.getLogger(__name__).warning(f"Could not write search cost report {path}: {e}")


async def call_tavily_with_usage(
    call: Callable[..., Awaitable[dict[str, Any]]], **params: Any
) -> dict[str, Any]:
    try:
        response = await call(**params, include_usage=True)
    except (TypeError, BadRequestError) as e:
        logging.getLogger(__name__).warning(
            f"Tavily rejected include_usage, retrying without it: {e}"
        )
        return await call(**params)
    report_tavily_cost(response)
    return response


class Calculator(Tool):
    name = "calculator"
    description = (
        "Evaluate a mathematical expression and return the result. "
        "Use this tool for all arithmetic calculations instead of computing by hand. "
        "Supports: +, -, *, /, ** (exponentiation), % (modulo), "
        "and parentheses for grouping. "
        "Available functions: abs(), min(), max(), sqrt(), log(), log10(). "
        "Examples: '(5000 - 3200) * 0.21', '(2865507 / 1905871) ** 0.5 - 1', '14060 / 2148'."
    )
    parameters: dict[str, Any] = {
        "expression": {
            "type": "string",
            "description": "The mathematical expression to evaluate",
        }
    }
    required: list[str] = ["expression"]

    def __init__(self) -> None:
        self._evaluator = SimpleEval(
            functions={
                "abs": abs,
                "min": min,
                "max": max,
                "sqrt": math.sqrt,
                "log": math.log,
                "log10": math.log10,
            }
        )

    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        expression = args.get("expression", "")
        if not expression:
            return ToolOutput(
                output="Error: expression must not be empty", error="empty expression"
            )
        try:
            result = self._evaluator.eval(expression)
            return ToolOutput(output=str(result))
        except ZeroDivisionError:
            error_msg = f"Error: division by zero in '{expression}'"
            logger.warning(error_msg)
            return ToolOutput(output=error_msg, error=error_msg)
        except OverflowError:
            error_msg = f"Error: numerical overflow in '{expression}'"
            logger.warning(error_msg)
            return ToolOutput(output=error_msg, error=error_msg)
        except Exception as e:
            logger.warning(f"Calculator error for '{expression}': {e}")
            # H10 (docs/G3_Harness_Plan.md): tell the model the accepted grammar so it
            # can repair the expression instead of retrying the identical string.
            error_msg = (
                f"Error: invalid expression '{expression}'. "
                "Supported syntax: numbers, + - * / ** % ( ) and functions "
                "abs() min() max() sqrt() log() log10(). No variables, commas, or units."
            )
            return ToolOutput(output=error_msg, error=error_msg)


class SubmitFinalResult(Tool):
    name = "submit_final_result"
    description = (
        "Submits the final answer to the user. You should include your final answer, as well as any necessary "
        "reasoning, justification, calculations, and explanation. Finally, you should provide any sources used to answer the question. "
        "You MUST use this tool to submit your final result. The user will not see your response if you do not use this tool to submit. "
        "You will not be able to continue working after this tool is called; the conversation will be ended."
    )
    parameters: dict[str, Any] = {
        "final_result": {
            "type": "string",
            "description": "The final result to submit to the user",
        }
    }
    required: list[str] = ["final_result"]

    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            final_result = args["final_result"]
            if not final_result:
                raise ValueError("Final result must not be empty")
            return ToolOutput(output=final_result, done=True)
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Submission failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg, done=False)


class TavilyWebSearch(Tool):
    name = "web_search"
    description = "Search the public internet for information. Each result will contain a url, a title, and one excerpt taken directly from the page."
    parameters: dict[str, Any] = {
        "search_query": {
            "type": "string",
            "description": "The query to search for",
        },
        "start_date": {
            "type": "string",
            "description": "(optional) The start date for the search range in the format YYYY-MM-DD. Must not be equal to end_date.",
        },
        "end_date": {
            "type": "string",
            "description": f"(optional) The end date for the search range in the format YYYY-MM-DD. If the value is later than {MAX_END_DATE}, it will be set to {MAX_END_DATE}.",
        },
        "number_of_results": {
            "type": "integer",
            "description": "(optional) The number of search results to return.",
            "maximum": 20,
            "minimum": 1,
            "default": 10,
        },
    }
    required = ["search_query"]

    def __init__(self, tavily_api_key: str | None = None):
        if not tavily_api_key:
            tavily_api_key = os.getenv("TAVILY_API_KEY")
        if not tavily_api_key:
            raise ValueError("TAVILY_API_KEY is not set")
        self.client = AsyncTavilyClient(api_key=tavily_api_key)

    @retry_http_errors(429, 503, max_tries=8)
    async def _execute_search(
        self,
        search_query: str,
        start_date: str | None = None,
        end_date: str = MAX_END_DATE,
        number_of_results: int = 10,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        kwargs = {}
        date_notes: list[str] = []

        # H11 (docs/G3_Harness_Plan.md): a malformed date should not burn a model turn —
        # fall back to the default range and say so, instead of raising.
        if end_date:
            if _DATE_REGEX.match(end_date):
                end_date = min(end_date, MAX_END_DATE)
            else:
                date_notes.append(f"end_date '{end_date}' is not YYYY-MM-DD; using {MAX_END_DATE}")
                end_date = MAX_END_DATE

        if start_date:
            if _DATE_REGEX.match(start_date):
                start_date = min(start_date, MAX_END_DATE)
                if start_date > end_date:
                    date_notes.append(
                        f"start_date '{start_date}' is later than end_date '{end_date}'; ignoring start_date"
                    )
                else:
                    kwargs["start_date"] = start_date
            else:
                date_notes.append(f"start_date '{start_date}' is not YYYY-MM-DD; ignoring it")

        if date_notes and end_date != MAX_END_DATE:
            end_date = min(end_date, MAX_END_DATE)

        response = await call_tavily_with_usage(
            self.client.search,
            search_depth="fast",
            end_date=end_date,
            max_results=number_of_results,
            chunks_per_source=1,
            query=search_query,
            **kwargs,
        )

        return response.get("results", []), date_notes

    @_tool_disk_cache("web_search")
    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            kwargs = {k: v for k, v in args.items() if k in self.parameters}
            results, date_notes = await self._execute_search(**kwargs)
            _record_seen_urls(state, _urls_from_web_results(results))  # H1: allowlist source
            output = json.dumps(results, default=str)
            if date_notes:
                output = "[note: " + "; ".join(date_notes) + "]\n" + output
            return ToolOutput(output=output)
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Web search failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)


class EDGARSearch(Tool):
    name = "edgar_search"
    description = (
        "Search the EDGAR Database through the SEC API. "
        "You should provide a search query. You can also optionally provide a start date, an end date, a page number, top N results, a list of form types, and/or a list of CIKs. "
        "The results are returned as a list of dictionaries, each containing the metadata for a filing. It does not contain the full text of the filing."
    )
    parameters: dict[str, Any] = {
        "search_query": {
            "type": "string",
            "description": 'The case-insensitive search-term or phrase to search the contents of filings and their attachments. This can be a single word, phrase, or combination of words and phrases. Supported search features include wildcards (*), Boolean operators (OR, NOT), and exact phrase matching by enclosing phrases in quotation marks ("exact phrase"). By default, all terms are joined by an implicit AND operator.',
        },
        "form_types": {
            "type": "array",
            "description": "(optional) Limits search to specific EDGAR form types (e.g., ['8-K', '10-Q']) list of strings. Default: all form types",
            "items": {"type": "string"},
        },
        "ciks": {
            "type": "array",
            "description": '(optional) Filters results to filings from specified CIKs, type list of strings. Leading zeros are optional but may be included. Example: [ "0001811414", "1318605" ]. Default: all CIKs',
            "items": {"type": "string"},
        },
        "start_date": {
            "type": "string",
            "description": f"(optional) Start date for the search range in yyyy-mm-dd format. If the value is a date that is later than {MAX_END_DATE}, it will be set to {MAX_END_DATE}.",
            "default": "1900-01-01",
        },
        "end_date": {
            "type": "string",
            "description": f"(optional) End date for the search range, in the same format as startDate. If the value is a date that is later than {MAX_END_DATE}, it will be set to {MAX_END_DATE}.",
            "default": MAX_END_DATE,
        },
        "page": {
            "type": "integer",
            "description": "(optional) Used for pagination. Each page contains up to 100 matching filings. Increase the page number to retrieve the next set of 100 filings. Example: 3 retrieves the third page. Default: 1",
            "default": 1,
        },
        "top_n_results": {
            "type": "integer",
            "description": "(optional) Return only the first N results out of 100 from the page. If not provided, the first 20 results are returned. E.g. if page is 2, and top_n_results is 10, you will receive results 100 to 110.",
            "maximum": 100,
            "default": 20,
        },
    }
    required = ["search_query"]

    def __init__(
        self,
        sec_api_key: str | None = None,
        key_rotator: KeyRotator | None = None,
    ):
        if key_rotator is not None:
            self._key_rotator = key_rotator
        elif sec_api_key:
            self._key_rotator = KeyRotator([sec_api_key])
        else:
            self._key_rotator = get_rotator("SEC_EDGAR_API_KEY")
        # Env-overridable so a local caching proxy can sit in front of EDGAR. (Harness patch.)
        self.sec_api_url: str = os.environ.get(
            "SEC_API_URL", "https://efts.sec.gov/LATEST/search-index"
        )

    @retry_with_policy({429: 20, 503: 20})
    async def _execute_search(
        self,
        search_query: str,
        start_date: str = "1900-01-01",
        end_date: str = MAX_END_DATE,
        top_n_results: int = 20,
        page: int = 1,
        form_types: list[str] | str | None = None,
        ciks: list[str] | str | None = None,
    ) -> list[str]:
        if form_types is not None and not isinstance(form_types, list):
            raise ValueError(
                f"The parameter form_types must be a list if provided. Was of type {type(form_types)}"
            )

        if ciks is not None and not isinstance(ciks, list):
            raise ValueError(
                f"The parameter ciks must be a list if provided. Was of type {type(ciks)}"
            )

        _validate_date_format("start_date", start_date)
        _validate_date_format("end_date", end_date)

        start_date = min(start_date, MAX_END_DATE)
        end_date = min(end_date, MAX_END_DATE)

        if start_date > end_date:
            raise ValueError(
                f"Parameter start_date '{start_date}' was set to a date that is later than end_date '{end_date}'"
            )

        payload: dict[str, str | int | list[str]] = {
            "query": search_query,
            "startDate": start_date,
            "endDate": end_date,
        }

        if page:
            payload["page"] = page

        if form_types:
            payload["formTypes"] = form_types

        if ciks:
            payload["ciks"] = ciks

        params: dict[str, str] = {
            "q": search_query,
            "from": str((page - 1) * 100),
            "size": "100",
            "sort": "file_date:desc",
            "dateRange": "custom",
            "startdt": start_date,
            "enddt": end_date,
        }
        if form_types:
            params["forms"] = ",".join(form_types)
        if ciks:
            params["ciks"] = ",".join(str(c).lstrip("0") or "0" for c in ciks)

        limiter = _rate_limiter_for_url(self.sec_api_url)  # H4: <=8 req/s to *.sec.gov
        async with aiohttp.ClientSession() as session:
            if limiter is not None:
                await limiter.acquire()
            async with session.get(
                self.sec_api_url,
                params=params,
                headers={"User-Agent": USER_AGENT},
            ) as response:
                response.raise_for_status()
                raw = await response.json()

        hits = raw.get("hits", {}).get("hits", [])
        result = {
            "total": {"value": raw.get("hits", {}).get("total", {}).get("value", 0)},
            "filings": [
                {
                    "accessionNo": h.get("_source", {}).get("adsh", ""),
                    "cik": str(h.get("_source", {}).get("cik", "")),
                    "formType": h.get("_source", {}).get("file_type", ""),
                    "filedAt": h.get("_source", {}).get("file_date", ""),
                    "companyNameLong": (h.get("_source", {}).get("display_names") or [""])[0],
                }
                for h in hits
            ],
        }

        results = result.get("filings", [])
        results = results[: int(top_n_results)]

        return results

    @staticmethod
    def _sanitize_query(q: str) -> str:
        """H8: strip characters the SEC full-text endpoint 500s on, keeping phrase
        quotes, wildcards and Boolean operators."""
        cleaned = re.sub(r'[^A-Za-z0-9 _"*()\-]', " ", q)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned or "10-K"

    @_tool_disk_cache("edgar_search")
    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            kwargs = {k: v for k, v in args.items() if k in self.parameters}
            results = await self._execute_search(**kwargs)
            _record_seen_urls(state, _urls_from_edgar_results(results))  # H1: allowlist source
            return ToolOutput(output=json.dumps(results, default=str))
        except aiohttp.ClientResponseError as e:
            if e.status in (403, 429):
                # H4: recoverable tool error — the model should wait and retry with a different query.
                error_msg = _rate_limited_message(self.sec_api_url, e.status)
                logger.warning(f"EDGAR search rate-limited: {error_msg}")
                return ToolOutput(output=error_msg, error=error_msg)
            if e.status == 503:
                raise RetryExhaustedError(
                    f"SEC API retry attempts exhausted for HTTP {e.status}"
                ) from e
            if e.status in (400, 500):
                # H8: SEC full-text search intermittently 500s (usually rate limiting in
                # disguise). Retry with backoff + a sanitized query, smaller page, and
                # default date range instead of burning a model turn on the raw 500.
                sanitized = self._sanitize_query(str(args.get("search_query", "")))
                retry_kwargs: dict[str, Any] = {
                    "search_query": sanitized,
                    "top_n_results": 10,
                }
                if args.get("form_types"):
                    retry_kwargs["form_types"] = args["form_types"]
                if args.get("ciks"):
                    retry_kwargs["ciks"] = args["ciks"]
                last_retry_e: Exception | None = None
                for attempt, backoff in enumerate((1.0, 3.0), start=1):
                    await asyncio.sleep(backoff)
                    try:
                        results = await self._execute_search(**retry_kwargs)
                        _record_seen_urls(state, _urls_from_edgar_results(results))
                        note = (
                            f"[note: original query failed with HTTP {e.status}; "
                            f"succeeded on retry {attempt} with sanitized query '{sanitized}', "
                            f"default date range, top 10]\n"
                        )
                        return ToolOutput(output=note + json.dumps(results, default=str))
                    except Exception as retry_e:
                        last_retry_e = retry_e
                error_msg = f"{e} (sanitized retries also failed: {last_retry_e})"
                logger.warning(f"EDGAR search failed: {error_msg}")
                return ToolOutput(output=error_msg, error=error_msg)
            error_msg = str(e)
            logger.warning(f"EDGAR search failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"EDGAR search failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)


class ParseHtmlPage(Tool):
    name = "parse_html_page"
    description = (
        "This tool is used to parse the contents of an HTML page and save it to the agent's data storage system. "
        "The tool will retrieve the HTML page from the URL provided, then parse it from HTML to plain text. "
        "Finally, it will save it to the agent's data storage system under the key provided. "
        "You can use the retrieve_information tool to later retrieve information about the stored page."
    )
    parameters: dict[str, Any] = {
        "url": {"type": "string", "description": "The URL of the HTML page to parse"},
        "key": {
            "type": "string",
            "description": "The key to use when saving the result in the conversation's data storage.",
        },
    }
    required = ["url", "key"]

    async def _parse_html_page(self, url: str) -> str:
        @retry_with_policy(get_retry_policy(url))
        async def _fetch(fetch_url: str) -> str:
            limiter = _rate_limiter_for_url(fetch_url)  # H4: <=8 req/s to *.sec.gov
            async with aiohttp.ClientSession() as session:
                if limiter is not None:
                    await limiter.acquire()
                try:
                    async with session.get(
                        fetch_url,
                        timeout=aiohttp.ClientTimeout(total=60),
                        headers={"User-Agent": USER_AGENT},
                    ) as response:
                        response.raise_for_status()
                        return await response.text()
                except asyncio.TimeoutError:
                    raise TimeoutError(
                        "Timeout error when parsing HTML page after 60 seconds. The URL might be blocked or the server is taking too long to respond."
                    )
                except Exception:
                    raise

        try:
            html_content = await _fetch(url)
        except aiohttp.ClientResponseError as e:
            if e.status == 503 and "sec.gov" in url:
                raise RetryExhaustedError(
                    f"sec.gov retry attempts exhausted for HTTP {e.status}"
                ) from e
            raise  # 403/429 fall through to execute's rate-limited error (H4)

        soup = BeautifulSoup(html_content, "html.parser")
        for script_or_style in soup(["script", "style"]):
            _ = script_or_style.extract()

        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = "\n".join(chunk for chunk in chunks if chunk)

        return text

    async def _save_tool_output(
        self, output: str, key: str, state: dict[str, Any]
    ) -> str:
        if not output:
            raise ValueError("HTML output was empty")

        tool_result = ""
        if key in state:
            tool_result = "WARNING: The key already exists in the data storage. The new result overwrites the old one.\n"
        tool_result += (
            f"SUCCESS: The result has been saved to the data storage under the key: {key}."
            + "\n"
        )

        state[key] = output

        keys_list = "\n".join(k for k in state.keys() if not k.startswith("_"))
        tool_result += (
            f"""
        The data_storage currently contains the following keys:
        {keys_list}
        """.strip()
            + "\n"
        )

        return tool_result

    @_tool_disk_cache("parse_html_page")
    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            url = args["url"]
            key = args["key"]
            # H1: sec.gov URLs must come from prior edgar_search/web_search outputs.
            block_msg = _sec_url_block_message(url, state)
            if block_msg:
                # H15: the model often constructs a document URL (e.g. ..._10K.pdf) under a
                # filing directory that WAS surfaced by edgar_search. Instead of just
                # blocking, fetch the filing's index page (which is in the seen-URL set)
                # and hand back its document links, so the turn still makes progress.
                m = re.match(
                    r"https://www\.sec\.gov/Archives/edgar/data/(\d+)/([0-9\-]+)/(.+)",
                    url,
                )
                if m:
                    cik, accession, _rest = m.groups()
                    index_url = (
                        f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
                        f"{accession}-index.htm"
                    )
                    # H15 v2: the referenced filing's index page is public, read-only
                    # sec.gov data; fetching it is safe even when the URL wasn't surfaced
                    # by a search tool. It converts a blocked turn into the filing's
                    # actual file listing.
                    try:
                        text_output = await self._parse_html_page(index_url)
                        save_key = key if not str(key).startswith("_") else f"index_{accession}"
                        tool_result = await self._save_tool_output(
                            text_output, save_key, state
                        )
                        note = (
                            f"NOTE: '{url}' was not in prior tool outputs, so it was not fetched. "
                            f"The filing index page was fetched instead and stored under the key "
                            f"'{save_key}'. Pick an actual document link from that index page for "
                            f"parse_html_page; do not construct document URLs yourself.\n\n"
                        )
                        return ToolOutput(output=note + tool_result)
                    except Exception as idx_e:
                        logger.warning(f"parse_html_page index fallback failed: {idx_e}")
                logger.warning(f"parse_html_page blocked unseen SEC URL: {url}")
                return ToolOutput(output=block_msg, error=block_msg)
            host = _url_host(url)
            if not _is_sec_host(host):
                logger.info(f"parse_html_page fetching non-SEC URL host={host}")
            text_output = await self._parse_html_page(url)
            tool_result = await self._save_tool_output(text_output, key, state)
            return ToolOutput(output=tool_result)
        except RetryExhaustedError:
            raise
        except aiohttp.ClientResponseError as e:
            if e.status in (403, 429):
                # H4: recoverable tool error — wait and retry with a different query.
                error_msg = _rate_limited_message(args.get("url", ""), e.status)
                logger.warning(f"Parse HTML page rate-limited: {error_msg}")
                return ToolOutput(output=error_msg, error=error_msg)
            error_msg = str(e)
            logger.warning(f"Parse HTML page failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Parse HTML page failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)


class PriceHistory(Tool):
    name = "price_history"
    description = (
        "Fetch historical daily price data for a specific asset class. "
        "Returns a CSV table with one row per day. "
        "Use asset_class='equity' or 'etf' for US-listed stocks/ETFs (e.g. AAPL, SPY), 'crypto' for pairs like btcusd (lowercase, no dash), "
        "or 'fx' for pairs like audusd. Non-US equities and most indices/futures are not covered by the pricing provider. "
        "Each row includes raw OHLC (open/high/low/close), split- and dividend-adjusted OHLC (adjOpen/adjHigh/adjLow/adjClose), "
        "raw and adjusted volume, divCash (dividend amount on the date), and splitFactor. "
    )
    parameters: dict[str, Any] = {
        "ticker": {
            "type": "string",
            "description": (
                "Ticker symbol. High-level symbology rules: "
                "(1) Equity/ETF/mutual fund: use the US exchange-listed symbol (AAPL, SPY, VFIAX). "
                "Symbols are case-insensitive and contain only letters and dashes. "
                "(2) Share classes use a dash, not a dot: 'BRK-A' / 'BRK-B' (not 'BRK.A'), 'BF-B'. "
                "(3) Securities are identified by the ticker as listed on the primary US exchange; "
                "non-US listings, OTC pink sheets, indices, and futures are generally not covered. "
                "(4) Tickers can be reused after delisting; data is point-in-time for the entity "
                "that held the ticker on each date. "
                "(5) Crypto: concatenated lowercase pair with no separator, e.g. 'btcusd', 'ethusd'. "
                "(6) FX: concatenated lowercase pair with no separator, e.g. 'audusd', 'eurusd'."
            ),
        },
        "start_date": {
            "type": "string",
            "description": "Start date YYYY-MM-DD (inclusive).",
        },
        "end_date": {
            "type": "string",
            "description": "End date YYYY-MM-DD (inclusive).",
        },
        "asset_class": {
            "type": "string",
            "enum": ["equity", "etf", "crypto", "fx"],
            "description": "Asset class used to route to the proper pricing endpoint.",
        },
    }
    required = ["ticker", "start_date", "end_date", "asset_class"]

    EQUITY_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    CRYPTO_URL = "https://api.tiingo.com/tiingo/crypto/prices"
    FX_URL = "https://api.tiingo.com/tiingo/fx/{pair}/prices"

    _COLUMNS = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "adjOpen",
        "adjHigh",
        "adjLow",
        "adjClose",
        "volume",
        "adjVolume",
        "divCash",
        "splitFactor",
        "volumeNotional",  # crypto only
        "tradesDone",  # crypto only
    ]

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.getenv("PRICING_DATA_API_KEY")
        if not self._api_key:
            raise ValueError("PRICING_DATA_API_KEY is required for price_history")

    @retry_with_policy({429: 4, 503: 4})
    async def _fetch(
        self, endpoint: str, ticker: str, start_date: str, end_date: str
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "startDate": start_date,
            "endDate": end_date,
            "format": "json",
        }
        if endpoint == "equity":
            url = self.EQUITY_URL.format(ticker=ticker.upper())
        elif endpoint == "crypto":
            url = self.CRYPTO_URL
            params["tickers"] = ticker.lower()
            params["resampleFreq"] = "1day"
        else:  # fx
            url = self.FX_URL.format(pair=ticker.lower())
            params["resampleFreq"] = "1day"

        headers = {"Authorization": f"Token {self._api_key}"}
        limiter = _rate_limiter_for_url(url)  # H4: <=2 req/s to the pricing API
        async with aiohttp.ClientSession() as session:
            if limiter is not None:
                await limiter.acquire()
            async with session.get(
                url,
                params=params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                response.raise_for_status()
                payload = await response.json()

        # Crypto responses are nested: [{ticker, priceData: [...]}, ...]
        if endpoint == "crypto":
            if not payload:
                return []
            first = payload[0] if isinstance(payload, list) else payload
            return first.get("priceData", []) if isinstance(first, dict) else []
        return payload

    @classmethod
    def _records_to_csv(cls, records: list[dict[str, Any]]) -> str:
        # Drop columns that are never populated in this response (e.g. adj*/divCash/splitFactor for crypto/fx).
        active_cols = ["date"] + [
            col for col in cls._COLUMNS[1:]
            if any(r.get(col) is not None for r in records)
        ]
        lines = [",".join(active_cols)]
        for record in records:
            date_value = record.get("date", "")
            if isinstance(date_value, str) and "T" in date_value:
                date_value = date_value.split("T", 1)[0]
            row = [str(date_value)]
            for col in active_cols[1:]:
                value = record.get(col)
                row.append("N/A" if value is None else str(value))
            lines.append(",".join(row))
        return "\n".join(lines)

    @staticmethod
    def _route_endpoint(asset_class: str) -> str:
        normalized = asset_class.strip().lower()
        if normalized in {"equity", "etf"}:
            return "equity"
        if normalized in {"crypto", "fx"}:
            return normalized
        raise ValueError(
            f"Unsupported asset_class '{asset_class}'. Expected one of equity, etf, crypto, fx."
        )

    @_tool_disk_cache("price_history")
    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            ticker = str(args["ticker"]).strip()
            start_date = args["start_date"]
            end_date = args["end_date"]
            asset_class = str(args.get("asset_class") or "").strip().lower()

            if not ticker:
                raise ValueError("ticker is required")

            _validate_date_format("start_date", start_date)
            _validate_date_format("end_date", end_date)
            start_date = min(start_date, MAX_END_DATE)
            end_date = min(end_date, MAX_END_DATE)
            if start_date > end_date:
                raise ValueError(
                    f"start_date '{start_date}' is later than end_date '{end_date}'."
                )
            if not asset_class:
                raise ValueError("asset_class is required")

            endpoint = self._route_endpoint(asset_class)
            records = await self._fetch(endpoint, ticker, start_date, end_date)
            if not records:
                return ToolOutput(
                    output=f"No pricing data returned for {ticker} ({asset_class}) {start_date}..{end_date}"
                )
            return ToolOutput(output=self._records_to_csv(records))
        except aiohttp.ClientResponseError as e:
            if e.status in (403, 429):
                # H4: recoverable tool error — wait and retry with a different query.
                error_msg = _rate_limited_message(PRICING_API_HOST, e.status)
            else:
                error_msg = f"Pricing data HTTP {e.status}: {e.message}"
            logger.warning(error_msg)
            return ToolOutput(output=error_msg, error=error_msg)
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Pricing data fetch failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)


_MAX_LISTED_STATE_KEYS = 20


def _data_storage_keys_hint(state: dict[str, Any]) -> str:
    """List the usable data storage keys (internal '_' keys hidden), capped at 20,
    with a pointer to parse_html_page when the storage is empty. (G3 harness plan H2.)"""
    keys = [k for k in state.keys() if not k.startswith("_")]
    shown = keys[:_MAX_LISTED_STATE_KEYS]
    if shown:
        listing = ", ".join(shown)
        if len(keys) > _MAX_LISTED_STATE_KEYS:
            listing += f", ... ({len(keys)} keys total, first {_MAX_LISTED_STATE_KEYS} shown)"
    else:
        listing = "(none)"
    return (
        f"Available data storage keys: {listing}. "
        "If this list is empty, call parse_html_page first to store a document in the data storage."
    )


class RetrieveInformation(Tool):
    name = "retrieve_information"
    description = (
        "This tool allows you to retrieve data from previously saved documents from the agent's data storage system, by applying an LLM prompt to the stored document.\n"
        "\n"
        "To use the tool, you will need to provide a prompt. This prompt will include both the query to be sent to the LLM, "
        "as well as the keys of files you have previously saved to the data storage system.\n"
        "\n"
        'For example, if you want to analyze data stored under the key "financial_report", your prompt should look like the following:\n'
        '"Analyze the following financial report and extract the revenue figures: {{financial_report}}"\n'
        "\n"
        "The {{key_name}} will be replaced with the full text of the document stored under that key before the query is sent.\n"
        "\n"
        "IMPORTANT: Your prompt MUST include at least one key from the data storage using this exact format: {{key_name}}. "
        "If you don't use this exact format with double braces, the tool will fail to retrieve the information.\n"
        "\n"
        "You can also optionally only pass *a portion* of each document to the LLM, rather than the entire document. This can be used to avoid token limit errors or improve efficiency. "
        "To do so, use the input_character_ranges parameter to specify which portions of documents to extract. "
        'For example, if "financial_report" contains "Annual Report 2023" and you specify:  [{"key": "financial_report", "start": 1, "end": 6}], '
        'then only "nnual" will be inserted into the prompt (characters 1 through 5, as end is exclusive).'
    )
    parameters: dict[str, Any] = {
        "prompt": {
            "type": "string",
            "description": "The prompt that will be passed to the LLM. You MUST include at least one data storage key in the format {{key_name}} - for example: 'Summarize this 10-K filing: {{company_10k}}'. The content stored under each key will replace the {{key_name}} placeholder.",
        },
        "input_character_ranges": {
            "type": "array",
            "description": "An optional list of character range specifications for extracting only portions of documents. Each object should have 'key' (the document key), 'start' (start character index, inclusive), and 'end' (end character index, exclusive). By default, the full document is used if this parameter is not provided or if a key is not included in the list.",
            "items": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The document key from data storage",
                    },
                    "start": {
                        "type": "integer",
                        "description": "The starting character index (inclusive)",
                    },
                    "end": {
                        "type": "integer",
                        "description": "The ending character index (exclusive)",
                    },
                },
                "required": ["key", "start", "end"],
            },
        },
    }
    required = ["prompt"]

    def __init__(self, llm: LLM):
        self._llm = llm

    def _validate_inputs(
        self, prompt: str, input_character_ranges: list, state: dict[str, Any]
    ) -> dict[str, tuple[int, int]]:
        """Validate prompt placeholders, character ranges, and data storage keys. Returns the parsed ranges dict."""
        if not re.search(r"{{[^{}]+}}", prompt):
            # H9: when the storage is empty this call can never succeed — say so bluntly
            # so the model stops retrying and calls parse_html_page instead.
            if not any(not k.startswith("_") for k in state):
                raise ValueError(
                    "ERROR: The data storage is EMPTY — retrieve_information will ALWAYS fail right now. "
                    "Do NOT call retrieve_information again until a parse_html_page call has succeeded "
                    "and stored a document. Call parse_html_page next, or submit_final_result if you "
                    "already have enough information."
                )
            raise ValueError(
                "ERROR: Your prompt must include at least one key from data storage in the format {{key_name}}. "
                "Please try again with the correct format. " + _data_storage_keys_hint(state)
            )

        ranges_dict = {}
        for range_spec in input_character_ranges:
            if not isinstance(range_spec, dict):
                raise ValueError(
                    "ERROR: Each item in input_character_ranges must be an object with 'key', 'start', and 'end' fields."
                )
            if (
                "key" not in range_spec
                or "start" not in range_spec
                or "end" not in range_spec
            ):
                raise ValueError(
                    "ERROR: Each range specification must have 'key', 'start', and 'end' fields."
                )
            ranges_dict[range_spec["key"]] = (range_spec["start"], range_spec["end"])

        keys = re.findall(r"{{([^{}]+)}}", prompt)
        keys_set = set(keys)

        for range_key in ranges_dict.keys():
            if range_key not in keys_set:
                raise ValueError(
                    f"ERROR: The key '{range_key}' is specified in input_character_ranges but is not referenced in the prompt. "
                    f"Keys in prompt: {', '.join(keys_set) if keys_set else '(none)'}"
                )

        for key in keys:
            if key not in state:
                # H9: count repeated asks for the same missing key; after the second time,
                # tell the model to stop asking for it.
                bad = state.setdefault("_retrieve_bad_keys", {})
                bad[key] = int(bad.get(key, 0)) + 1
                msg = (
                    f"ERROR: The key '{key}' was not found in the data storage. "
                    + _data_storage_keys_hint(state)
                    + " Copy one of the listed keys EXACTLY into {{...}}."
                )
                if bad[key] >= 2:
                    msg += (
                        f" STOP: you have asked for '{key}' {bad[key]} times and it does not exist. "
                        "Do not request it again."
                    )
                raise KeyError(msg)

        return ranges_dict

    def _format_prompt(
        self,
        prompt: str,
        ranges_dict: dict[str, tuple[int, int]],
        state: dict[str, Any],
    ) -> str:
        """Substitute data storage content into prompt placeholders, applying character ranges.

        Uses a single re.sub pass so that document content is never rescanned — this
        preserves literal curly braces (e.g. JSON the LLM included) and prevents
        {{key}}-looking sequences inside one document from triggering substitution of
        another key's placeholder.
        """

        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            doc_content = state[key]
            if key in ranges_dict:
                start_idx, end_idx = ranges_dict[key]
                return doc_content[start_idx:end_idx]
            return doc_content

        return re.sub(r"{{([^{}]+)}}", replace, prompt)

    async def execute(
        self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger
    ) -> ToolOutput:
        try:
            prompt: str = args["prompt"]
            input_character_ranges = args.get("input_character_ranges", [])
            if input_character_ranges is None:
                input_character_ranges = []

            ranges_dict = self._validate_inputs(prompt, input_character_ranges, state)
            prompt = self._format_prompt(prompt, ranges_dict, state)
            response = await self._llm.query(prompt)
            return ToolOutput(
                output=response.output_text_str,
                metadata=response.metadata,
                native_query_result=response,
            )
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Retrieve information failed: {error_msg}")
            return ToolOutput(output=error_msg, error=error_msg)
