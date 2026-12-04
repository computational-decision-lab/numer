"""Small, auditable client for SEC submissions and raw EDGAR responses.

Set ``SEC_USER_AGENT`` to an application name followed by a monitored email
address, for example ``Jupiter Research contact@example.org``. This module
does not invent or provision contact addresses.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd
import requests

SEC_DATA = "https://data.sec.gov"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
TARGET_FORMS = frozenset({"8-K", "10-Q", "10-K", "20-F", "6-K"})
DEFAULT_TIMEOUT = 30.0
MAX_ATTEMPTS = 5
MIN_REQUEST_INTERVAL = 1 / 8
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def validate_user_agent(user_agent: str | None) -> str:
    """Require a descriptive User-Agent containing a syntactically plausible email."""
    value = (user_agent or "").strip()
    if not value or not _EMAIL_RE.search(value):
        raise ValueError(
            "SEC_USER_AGENT must identify the application and contain a valid contact email, "
            "for example 'Jupiter Research contact@example.org'."
        )
    return value


class RateLimiter:
    """Thread-safe start-time limiter; the default instance is shared process-wide."""

    def __init__(
        self,
        requests_per_second: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_second <= 0 or requests_per_second > 8:
            raise ValueError("requests_per_second must be greater than 0 and at most 8")
        self.interval = 1 / requests_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_request_at = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            delay = self._next_request_at - now
            if delay > 0:
                self._sleep(delay)
                now = self._clock()
            self._next_request_at = max(now, self._next_request_at) + self.interval


_GLOBAL_RATE_LIMITER = RateLimiter()


@dataclass(frozen=True)
class RawResponse:
    """Response body and provenance retained independently of requests.Response."""

    url: str
    status_code: int
    headers: Mapping[str, str]
    content: bytes
    sha256: str
    from_cache: bool = False
    observed_at: str | None = None

    @property
    def text(self) -> str:
        content_type = self.headers.get("Content-Type", "")
        match = re.search(r"charset\s*=\s*[\"']?([^;\s\"']+)", content_type, re.I)
        encoding = match.group(1) if match else "utf-8"
        return self.content.decode(encoding, errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)


class SECCache:
    """Content-addressed raw response cache indexed by the request URL."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def read(self, url: str) -> RawResponse | None:
        key = self._key(url)
        body_path = self.root / f"{key}.body"
        metadata_path = self.root / f"{key}.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            body = body_path.read_bytes()
        except (OSError, ValueError, TypeError):
            return None
        digest = hashlib.sha256(body).hexdigest()
        if metadata.get("url") != url or metadata.get("sha256") != digest:
            return None
        return RawResponse(
            url=url,
            status_code=int(metadata["status_code"]),
            headers=metadata.get("headers", {}),
            content=body,
            sha256=digest,
            from_cache=True,
            observed_at=metadata.get("observed_at"),
        )

    def write(self, response: RawResponse) -> None:
        key = self._key(response.url)
        metadata = json.dumps(
            {
                "url": response.url,
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "sha256": response.sha256,
                "observed_at": response.observed_at,
            },
            sort_keys=True,
        ).encode("utf-8")
        self._atomic_write(self.root / f"{key}.body", response.content)
        self._atomic_write(self.root / f"{key}.json", metadata)

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


class SECClient:
    """SEC GET client with shared rate limiting, retries, and raw response caching."""

    def __init__(
        self,
        user_agent: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        session: Any | None = None,
        rate_limiter: RateLimiter | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_attempts: int = MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.user_agent = validate_user_agent(user_agent or os.environ.get("SEC_USER_AGENT"))
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.session = session or requests.Session()
        self.rate_limiter = rate_limiter or _GLOBAL_RATE_LIMITER
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._clock = clock
        self._sleep = sleep
        self.cache = SECCache(cache_dir) if cache_dir is not None else None

    def get(self, url: str, *, use_cache: bool = True) -> RawResponse:
        """Fetch a URL and cache the original response bytes plus body SHA-256."""
        if use_cache and self.cache is not None:
            cached = self.cache.read(url)
            if cached is not None:
                return cached

        for attempt in range(self.max_attempts):
            self.rate_limiter.acquire()
            try:
                response = self.session.get(
                    url,
                    headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
                    timeout=self.timeout,
                )
            except (requests.Timeout, TimeoutError):
                if attempt + 1 >= self.max_attempts:
                    raise
                self._sleep(self._backoff(attempt, None))
                continue

            status = int(response.status_code)
            if status == 429 or 500 <= status <= 599:
                if attempt + 1 >= self.max_attempts:
                    response.raise_for_status()
                self._sleep(self._backoff(attempt, response.headers.get("Retry-After")))
                continue

            response.raise_for_status()
            body = bytes(response.content)
            raw = RawResponse(
                url=url,
                status_code=status,
                headers=dict(response.headers),
                content=body,
                sha256=hashlib.sha256(body).hexdigest(),
                observed_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            )
            if self.cache is not None:
                self.cache.write(raw)
            return raw

        raise RuntimeError("SEC request retry loop exited unexpectedly")

    def get_json(self, url: str, *, use_cache: bool = True) -> Any:
        return self.get(url, use_cache=use_cache).json()

    def get_text(self, url: str, *, use_cache: bool = True) -> str:
        return self.get(url, use_cache=use_cache).text

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    return max(0.0, retry_at.timestamp() - datetime.now(timezone.utc).timestamp())
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(0.5 * (2**attempt), 30.0)

    def fetch_submissions(
        self,
        cik: int | str,
        *,
        start: str | None = None,
        forms: Iterable[str] = TARGET_FORMS,
    ) -> pd.DataFrame:
        """Return target-form metadata from the submissions recent and older files."""
        cik_digits = str(cik).strip().removeprefix("CIK").lstrip("0") or "0"
        if not cik_digits.isdigit():
            raise ValueError(f"Invalid CIK: {cik!r}")
        cik_int = int(cik_digits)
        cik_padded = f"{cik_int:010d}"
        submissions_url = f"{SEC_DATA}/submissions/CIK{cik_padded}.json"
        company = self.get_json(submissions_url)
        company_filings = company.get("filings", {})
        pages = [_filings_frame(company_filings.get("recent", {}))]

        start_day = _date_key(start) if start else None
        for page in company_filings.get("files", []):
            if not page.get("name"):
                continue
            filing_to = _date_key(page.get("filingTo")) if page.get("filingTo") else None
            if start_day and filing_to and filing_to < start_day:
                continue
            older_url = f"{SEC_DATA}/submissions/{page['name']}"
            pages.append(_filings_frame(self.get_json(older_url)))

        filings = pd.concat(pages, ignore_index=True, sort=False) if pages else pd.DataFrame()
        for column in _SUBMISSION_COLUMNS:
            if column not in filings:
                filings[column] = pd.NA
        if filings.empty:
            selected = filings
        else:
            selected = filings.loc[filings["form"].isin(set(forms))].copy()
            if start_day:
                selected = selected.loc[selected["filingDate"].map(_date_key) >= start_day]
            selected = selected.drop_duplicates(subset=["accessionNumber"], keep="first")
            selected["cik"] = cik_int
            selected["company_name"] = company.get("name")
            selected["tickers"] = ",".join(company.get("tickers", []))
            selected["source_uri"] = selected["accessionNumber"].map(
                lambda accession: _filing_index_uri(cik_int, accession)
            )
        ordered = [*_SUBMISSION_COLUMNS, "cik", "company_name", "tickers", "source_uri"]
        for column in ordered:
            if column not in selected:
                selected[column] = pd.NA
        return selected[ordered].reset_index(drop=True)

    def fetch_submissions_jsonl(
        self,
        cik: int | str,
        output_path: str | Path,
        *,
        start: str | None = None,
        forms: Iterable[str] = TARGET_FORMS,
    ) -> pd.DataFrame:
        """Fetch submissions, write one JSON object per line, and return the frame."""
        frame = self.fetch_submissions(cik, start=start, forms=forms)
        write_jsonl(frame, output_path)
        return frame


_SUBMISSION_COLUMNS = (
    "accessionNumber",
    "filingDate",
    "reportDate",
    "acceptanceDateTime",
    "act",
    "form",
    "fileNumber",
    "filmNumber",
    "items",
    "size",
    "isXBRL",
    "isInlineXBRL",
    "primaryDocument",
    "primaryDocDescription",
)


def _filings_frame(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Convert SEC's column-oriented submissions block or older-page JSON to rows."""
    if not payload:
        return pd.DataFrame(columns=_SUBMISSION_COLUMNS)
    if isinstance(payload, list):
        frame = pd.DataFrame(payload)
    else:
        frame = pd.DataFrame(payload)
    for column in _SUBMISSION_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    return frame[list(_SUBMISSION_COLUMNS)]


def _date_key(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).replace("-", "")[:8]


def _filing_index_uri(cik: int, accession: Any) -> str | None:
    if accession is None or pd.isna(accession):
        return None
    accession = str(accession)
    return f"{SEC_ARCHIVES}/{cik}/{accession.replace('-', '')}/{accession}-index.htm"


def write_jsonl(frame: pd.DataFrame, output_path: str | Path) -> Path:
    """Write DataFrame rows as UTF-8 JSONL, representing missing values as null."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_json(path, orient="records", lines=True, force_ascii=False, date_format="iso")
    return path
