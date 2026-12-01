"""Strict UTC market-data input for offline and paper-mode decisions."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

UTC = timezone.utc
DAY = timedelta(days=1)
PUBLICATION_DELAY = timedelta(minutes=5)
API = "https://api.twelvedata.com/time_series"

class FeedError(ValueError):
    """Data is unusable; do not trade."""

@dataclass(frozen=True)
class SessionWindow:
    label: date
    opens_at: datetime
    closes_at: datetime

@dataclass(frozen=True)
class FeedExpectation:
    symbol: str
    source: str
    venue: str | None
    sessions: tuple[SessionWindow, ...] = ()
    schedule_start: date | None = None
    schedule_end: date | None = None

# Provider metadata label, not a claim of an executable USD market.
BTC_DAILY = FeedExpectation("BTC/USD", "Twelve Data", "Binance")

@dataclass(frozen=True)
class Candle:
    label: date
    opens_at: datetime
    closes_at: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float | None

@dataclass(frozen=True)
class ValidatedSnapshot:
    symbol: str
    source: str
    venue: str | None
    sha256: str
    candles: tuple[Candle, ...]

    @property
    def latest_closed_at(self):
        return self.candles[-1].closes_at

    def legacy_rows(self):
        return [(c.label.isoformat(), c.open, c.close) for c in self.candles]

def _utc(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise FeedError("A timezone-aware timestamp is required")
    return value.astimezone(UTC)

def _date(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return date.fromisoformat(value)
    raise FeedError("Candle dates must use YYYY-MM-DD")

def latest_btc_label(now):
    return (_utc(now) - PUBLICATION_DELAY).date() - DAY

def _schedule(rule, start, end, now, fresh):
    if rule == BTC_DAILY:
        latest = latest_btc_label(now)
        if end > latest:
            raise FeedError("BTC candle not closed and past publication allowance")
        if fresh and end != latest:
            raise FeedError(f"Stale BTC snapshot; expected {latest}")
        windows = []
        for offset in range((end - start).days + 1):
            day = start + offset * DAY
            op = datetime.combine(day, time.min, UTC)
            windows.append(SessionWindow(day, op, op + DAY))
        return windows
    if (not rule.sessions or rule.schedule_start is None or rule.schedule_end is None
            or not rule.schedule_start <= start <= end <= rule.schedule_end):
        raise FeedError("Requested dates lack an exhaustive confirmed UTC session calendar")
    if fresh and not rule.schedule_start <= now.date() < rule.schedule_end:
        raise FeedError("Confirmed session calendar does not cover the current check")
    previous = None
    closed = []
    wanted = []
    for row in rule.sessions:
        op, cl = _utc(row.opens_at), _utc(row.closes_at)
        window = SessionWindow(row.label, op, cl)
        if (op >= cl or not rule.schedule_start <= row.label <= rule.schedule_end
                or (previous is not None and
                    (row.label <= previous.label or op < previous.closes_at))):
            raise FeedError("Invalid or overlapping confirmed market sessions")
        previous = window
        complete = cl + PUBLICATION_DELAY <= now
        if complete:
            closed.append(window)
        if start <= row.label <= end:
            if not complete:
                raise FeedError(f"Unclosed session {row.label}")
            wanted.append(window)
    if not wanted:
        raise FeedError("No confirmed sessions in snapshot range")
    if fresh and (not closed or wanted[-1] != closed[-1]):
        raise FeedError("Stale snapshot; missing latest published session")
    return wanted

def _number(v, zero=False):
    if type(v) not in (int, float, str):
        raise FeedError("Price and volume must be numeric")
    v = float(v)
    if not math.isfinite(v) or v < 0 or (not zero and v == 0):
        raise FeedError("Price or volume is out of range")
    return v

def validate_snapshot_bytes(raw, *, now=None, require_fresh=False, expectation=None):
    """Validate the provider, exact date coverage, and finite OHLCV."""
    try:
        stamp = _utc(now if now is not None else datetime.now(UTC))
        payload = json.loads(raw)
        symbol, source = payload["symbol"], payload["source"]
        if expectation is None:
            if symbol != BTC_DAILY.symbol:
                raise FeedError(f"{symbol}: no confirmed UTC session calendar or pinned feed")
            expectation = BTC_DAILY
        if symbol == BTC_DAILY.symbol and expectation != BTC_DAILY:
            raise FeedError("BTC/USD provider, venue, and UTC session cannot be overridden")
        meta = payload["provider_metadata"]
        if (symbol != expectation.symbol or source != expectation.source
                or payload["interval"] != "1day" or meta["symbol"] != symbol
                or meta["interval"] != "1day" or meta.get("exchange") != expectation.venue):
            raise FeedError("Unexpected provider, symbol, venue, or candle interval")
        if expectation == BTC_DAILY and meta.get("exchange_timezone") not in (None, "UTC", "Etc/UTC"):
            raise FeedError("BTC daily sessions must be UTC")
        start, end = (_date(payload[k]) for k in ("requested_start", "requested_end"))
        if not 0 <= (end - start).days <= 3650:
            raise FeedError("Snapshot span must be 1 to 3,651 calendar days")
        expected = _schedule(expectation, start, end, stamp, require_fresh)
        rows = payload["candles"]
        if not isinstance(rows, list):
            raise FeedError("Candles must be an array")
        if [_date(row["date"]) for row in rows] != [w.label for w in expected]:
            raise FeedError("Missing, extra, duplicate, or unsorted candle labels")
        candles = []
        for row, day in zip(rows, expected):
            o, h, l, c = (_number(row[k]) for k in ("open", "high", "low", "close"))
            if not l <= min(o, c) <= max(o, c) <= h:
                raise FeedError(f"{day.label}: inconsistent open/high/low/close")
            v = None if row.get("volume") is None else _number(row["volume"], zero=True)
            candles.append(Candle(day.label, day.opens_at, day.closes_at, o, h, l, c, v))
        return ValidatedSnapshot(symbol, source, expectation.venue,
                                 hashlib.sha256(raw).hexdigest(), tuple(candles))
    except FeedError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise FeedError(f"Malformed daily snapshot ({type(exc).__name__})") from None

def load_validated_snapshot(path, *, now=None, require_fresh=False, expectation=None):
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise FeedError("Could not read daily snapshot") from None
    return validate_snapshot_bytes(raw, now=now, require_fresh=require_fresh,
                                   expectation=expectation)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def fetch_btc_snapshot(start, end, *, now=None, key=None):
    stamp = _utc(now if now is not None else datetime.now(UTC))
    if not 0 <= (end - start).days <= 3650:
        raise FeedError("Fetch span must be 1 to 3,651 calendar days")
    _schedule(BTC_DAILY, start, end, stamp, False)
    key = (key if key is not None else os.environ.get("TWELVE_DATA_API_KEY", "")).strip()
    if not key or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise FeedError("Set a valid TWELVE_DATA_API_KEY locally")
    args = dict(symbol=BTC_DAILY.symbol, exchange=BTC_DAILY.venue, interval="1day",
                start_date=start, end_date=end + DAY)
    req = Request(f"{API}?{urlencode(args)}")
    req.add_unredirected_header("Authorization", f"apikey {key}")
    try:
        with build_opener(NoRedirect()).open(req, timeout=20) as response:
            incoming = json.load(response)
    except HTTPError as exc:
        raise FeedError(f"Twelve Data request failed (HTTP {exc.code})") from None
    except (URLError, TimeoutError, OSError, ValueError, TypeError):
        raise FeedError("Twelve Data request failed or returned malformed data") from None
    try:
        if incoming.get("status") == "error":
            code = incoming.get("code")
            raise FeedError(f"Twelve Data rejected the request (code {code if type(code) is int else 'unknown'})")
        allowed_meta = ("symbol", "exchange", "exchange_timezone", "interval",
                        "type", "currency_base", "currency_quote")
        data = dict(symbol=BTC_DAILY.symbol, source=BTC_DAILY.source, interval="1day",
                    requested_start=str(start), requested_end=str(end), candles=[],
                    provider_metadata={k: v for k, v in incoming["meta"].items() if k in allowed_meta})
        for row in incoming["values"]:
            label = _date(row["datetime"])
            if label == end + DAY:
                continue  # Exclude the optional end-boundary candle.
            values = {k: row[k] for k in ("open", "high", "low", "close")}
            data["candles"].append(dict(date=str(label), volume=row.get("volume"), **values))
        data["candles"].sort(key=lambda row: row["date"])
        raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    except FeedError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError):
        raise FeedError("Twelve Data returned an unexpected candle schema") from None
    validate_snapshot_bytes(raw, now=stamp)
    return raw

def save_snapshot(raw, out, *, now=None):
    validated = validate_snapshot_bytes(raw, now=now)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{validated.symbol.replace('/', '-')}-{validated.sha256[:16]}.json"
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
            tmp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                raise FeedError("Snapshot path contains different bytes")
    finally:
        if tmp is not None:
            tmp.unlink()
    return target

def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--inspect", type=Path)
    modes.add_argument("--fetch-btc", action="store_true")
    p.add_argument("--require-fresh", action="store_true")
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--out", type=Path, default=Path("market_snapshots"))
    args = p.parse_args()
    try:
        if args.fetch_btc:
            now = datetime.now(UTC)
            end = args.end or latest_btc_label(now)
            start = args.start or end - 364 * DAY
            raw = fetch_btc_snapshot(start, end, now=now)
            snapshot = validate_snapshot_bytes(raw, now=now, require_fresh=args.require_fresh)
            print(f"Saved {save_snapshot(raw, args.out, now=now)}")
        else:
            snapshot = load_validated_snapshot(args.inspect, require_fresh=args.require_fresh)
        print(f"{snapshot.symbol}, {snapshot.venue}: {len(snapshot.candles)} candles, "
              f"latest UTC close {snapshot.latest_closed_at.isoformat()}, sha256 {snapshot.sha256}")
    except (FeedError, OSError) as exc:
        p.exit(1, f"Data blocked: {exc}\n")

if __name__ == "__main__":
    main()
