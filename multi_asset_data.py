"""Fetch reproducible, historical daily candles for a paper-only prototype."""
import argparse
import hashlib
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

SYMBOLS = ("EUR/USD", "BTC/USD", "XAU/USD")
SOURCE = "https://api.twelvedata.com/time_series"


def validate(payload, symbol, start, end):
    if not isinstance(payload, dict) or payload.get("status") == "error":
        code = payload.get("code", "unknown") if isinstance(payload, dict) else "unknown"
        raise ValueError(f"{symbol}: provider error ({code}); check plan, symbol, and quota")
    meta = payload.get("meta", {})
    if meta.get("symbol") != symbol or meta.get("interval") != "1day":
        raise ValueError(f"{symbol}: unexpected symbol or interval returned")
    rows = []
    seen = set()
    for item in payload.get("values", []):
        day = date.fromisoformat(item["datetime"])
        if not start <= day <= end:
            continue
        if day in seen:
            raise ValueError(f"{symbol}: duplicate candle for {day}")
        seen.add(day)
        o, h, l, c = (float(item[k]) for k in ("open", "high", "low", "close"))
        if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c)) or not (l <= min(o, c) <= max(o, c) <= h):
            raise ValueError(f"{symbol}: invalid candle for {day}")
        volume = item.get("volume")
        volume = float(volume) if volume not in (None, "") else None
        if volume is not None and (not math.isfinite(volume) or volume < 0):
            raise ValueError(f"{symbol}: invalid volume for {day}")
        rows.append(dict(date=day.isoformat(), open=o, high=h, low=l, close=c, volume=volume))
    if not rows:
        raise ValueError(f"{symbol}: no candles in requested range")
    return sorted(rows, key=lambda row: row["date"])


def fetch(symbol, start, end, key):
    args = dict(symbol=symbol, interval="1day", start_date=start, end_date=end + timedelta(days=1), apikey=key)
    try:
        with urlopen(f"{SOURCE}?{urlencode(args)}", timeout=20) as reply:
            payload = json.load(reply)
    except HTTPError as exc:
        raise ValueError(f"{symbol}: HTTP {exc.code}; check plan, credentials, and quota") from None
    except (URLError, TimeoutError):
        raise ValueError(f"{symbol}: could not reach data provider") from None
    return {"source": "Twelve Data", "symbol": symbol, "interval": "1day",
            "requested_start": str(start), "requested_end": str(end),
            "provider_metadata": payload.get("meta", {}) if isinstance(payload, dict) else {},
            "candles": validate(payload, symbol, start, end)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, default=Path("market_snapshots"))
    opts = parser.parse_args()
    if not 0 <= (opts.end - opts.start).days <= 3650:
        parser.error("choose a period of up to 3,651 calendar days")
    if opts.end > datetime.now(timezone.utc).date() - timedelta(days=2):
        parser.error("use an end date at least 2 UTC days ago for this historical-only prototype")
    key = os.environ.get("TWELVE_DATA_API_KEY")
    if not key:
        parser.error("set TWELVE_DATA_API_KEY locally")
    opts.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for symbol in SYMBOLS:
        try:
            data = fetch(symbol, opts.start, opts.end, key)
        except (ValueError, KeyError, TypeError) as exc:
            print(f"{symbol}: {exc}")
            failed = True
            continue
        encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        path = opts.out / f"{symbol.replace('/', '-')}-{digest}.json"
        try:
            with path.open("xb") as f:
                f.write(encoded)
        except FileExistsError:
            pass
        rows = data["candles"]
        print(f"{symbol}: {len(rows)} bars, {rows[0]['date']} to {rows[-1]['date']} -> {path}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
