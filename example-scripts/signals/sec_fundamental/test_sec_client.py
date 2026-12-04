import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sec_client import RateLimiter, SECClient, validate_user_agent, write_jsonl


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeResponse:
    def __init__(self, status_code=200, body=b"{}", headers=None):
        self.status_code = status_code
        self.content = body
        self.headers = headers or {"Content-Type": "application/json; charset=utf-8"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def get(self, url, *, headers, timeout):
        self.calls.append((url, headers, timeout))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def client(tmp_path, results, clock=None, **kwargs):
    fake_clock = clock or FakeClock()
    limiter = RateLimiter(clock=fake_clock.clock, sleep=fake_clock.sleep)
    session = FakeSession(results)
    instance = SECClient(
        "Jupiter Test contact@example.org",
        cache_dir=tmp_path / "cache",
        session=session,
        rate_limiter=limiter,
        clock=fake_clock.clock,
        sleep=fake_clock.sleep,
        **kwargs,
    )
    return instance, session, fake_clock


def test_user_agent_requires_email():
    assert validate_user_agent("Jupiter contact@example.org") == "Jupiter contact@example.org"
    for invalid in (None, "", "Jupiter Research", "Jupiter contact@localhost"):
        with pytest.raises(ValueError, match="contact email"):
            validate_user_agent(invalid)


def test_rate_limiter_enforces_at_most_eight_starts_per_second():
    fake_clock = FakeClock()
    limiter = RateLimiter(clock=fake_clock.clock, sleep=fake_clock.sleep)
    starts = []
    for _ in range(10):
        limiter.acquire()
        starts.append(fake_clock.now)
    assert all(right - left >= 0.125 - 1e-12 for left, right in zip(starts, starts[1:]))
    with pytest.raises(ValueError, match="at most 8"):
        RateLimiter(requests_per_second=8.01)


def test_retries_timeout_429_and_5xx_and_sends_user_agent(tmp_path):
    instance, session, fake_clock = client(
        tmp_path,
        [
            requests.Timeout("slow"),
            FakeResponse(429, headers={"Retry-After": "1"}),
            FakeResponse(503),
            FakeResponse(200, b'{"ok":true}'),
        ],
    )
    response = instance.get("https://data.sec.gov/test")
    assert response.json() == {"ok": True}
    assert len(session.calls) == 4
    assert all(call[1]["User-Agent"] == "Jupiter Test contact@example.org" for call in session.calls)
    assert fake_clock.now >= 1.5


def test_raw_json_text_cache_and_sha256_integrity(tmp_path):
    body = "héllo".encode("utf-8")
    instance, session, _ = client(
        tmp_path,
        [FakeResponse(200, body, {"Content-Type": "text/plain; charset=utf-8"})],
    )
    first = instance.get("https://www.sec.gov/raw.txt")
    second = instance.get("https://www.sec.gov/raw.txt")
    assert first.text == "héllo"
    assert first.sha256 == hashlib.sha256(body).hexdigest()
    assert not first.from_cache and second.from_cache
    assert second.content == body
    assert second.observed_at == first.observed_at
    assert len(session.calls) == 1

    cache_files = list((tmp_path / "cache").glob("*.body"))
    assert len(cache_files) == 1
    cache_files[0].write_bytes(b"corrupt")
    assert instance.cache.read("https://www.sec.gov/raw.txt") is None


def _columnar(rows):
    return {key: [row.get(key) for row in rows] for key in rows[0]}


def test_submissions_merge_recent_and_older_filter_forms_and_write_jsonl(tmp_path):
    recent_rows = [
        {
            "accessionNumber": "0000000001-26-000001",
            "filingDate": "2026-10-20",
            "acceptanceDateTime": "2026-10-20T12:00:00.000Z",
            "form": "8-K",
            "primaryDocument": "current.htm",
        },
        {
            "accessionNumber": "0000000001-26-000002",
            "filingDate": "2026-10-21",
            "form": "S-1",
        },
    ]
    older_rows = [
        {
            "accessionNumber": "0000000001-20-000001",
            "filingDate": "2020-04-01",
            "acceptanceDateTime": "2020-04-01T13:00:00.000Z",
            "form": "10-Q",
            "primaryDocument": "quarter.htm",
        },
        {
            "accessionNumber": "0000000001-19-000001",
            "filingDate": "2019-01-01",
            "form": "10-K",
        },
    ]
    payload = {
        "name": "Example Corp",
        "tickers": ["EXM"],
        "filings": {
            "recent": _columnar(recent_rows),
            "files": [{"name": "CIK0000000001-submissions-001.json", "filingTo": "2020-04-01"}],
        },
    }
    instance, session, _ = client(
        tmp_path,
        [
            FakeResponse(200, json.dumps(payload).encode()),
            FakeResponse(200, json.dumps(_columnar(older_rows)).encode()),
        ],
    )
    frame = instance.fetch_submissions("0000000001", start="2020-01-01")
    assert set(frame["form"]) == {"8-K", "10-Q"}
    assert set(frame["accessionNumber"]) == {
        "0000000001-26-000001",
        "0000000001-20-000001",
    }
    assert frame["cik"].eq(1).all()
    assert frame["company_name"].eq("Example Corp").all()
    assert frame.loc[frame["form"].eq("10-Q"), "acceptanceDateTime"].iloc[0].startswith("2020-")
    assert frame["source_uri"].str.contains("Archives/edgar/data/1/").all()
    assert len(session.calls) == 2

    output = tmp_path / "filings.jsonl"
    write_jsonl(frame, output)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 2
    assert {record["form"] for record in records} == {"8-K", "10-Q"}


def test_empty_submissions_return_stable_schema(tmp_path):
    payload = {"name": "Empty Co", "tickers": [], "filings": {"recent": {}, "files": []}}
    instance, _, _ = client(tmp_path, [FakeResponse(200, json.dumps(payload).encode())])
    frame = instance.fetch_submissions(1)
    assert isinstance(frame, pd.DataFrame)
    assert "acceptanceDateTime" in frame.columns
    assert "source_uri" in frame.columns
    assert frame.empty
