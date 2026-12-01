"""Verified UTC core-session bars for EUR/USD and XAU/USD, for paper mode only."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener

import paper_cycle as bot
from strict_market_data import NoRedirect, FeedError

URL = "https://api.twelvedata.com/time_series"
UTC = timezone.utc
ONE = timedelta(days=1)
HOUR = timedelta(hours=1)
METADATA = {
    "EUR/USD": ("Physical Currency", {None, "Forex Aggregate", "Forex"}),
    "XAU/USD": ("Precious Metal", {None, "Commodity Aggregate", "Commodity"}),
}
START_HOUR, STOP_HOUR = 13, 16  # Strategy-defined, not provider daily candle boundaries.
DELAY = timedelta(minutes=10)
SESSION = "Twelve Data 1h composite / Mon-Fri 13:00–16:00 UTC"
MAX_DAYS = 175  # 4200 hourly slots, under the provider's 5000-result cap.


def timestamp(label, hour):
    return datetime.combine(label, time(hour, tzinfo=UTC))


def load_closures(path):
    if path is None:
        return {}
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, dict) or any(not isinstance(reason, str) or not reason.strip()
                                         for reason in rows.values()):
        raise FeedError("Closures must map YYYY-MM-DD to a verified calendar reason")
    return {date.fromisoformat(day): reason.strip() for day, reason in rows.items()}


def latest_label(now, closed):
    if now.utcoffset() is None:
        raise FeedError("UTC-aware current time required")
    now = now.astimezone(UTC)
    latest = now.date()
    if now < timestamp(latest, STOP_HOUR) + DELAY:
        latest -= ONE
    while latest.weekday() >= 5 or latest in closed:
        latest -= ONE
    return latest


def schedule(start, end, closed):
    if not 0 <= (end - start).days < MAX_DAYS:
        raise FeedError(f"Request between 1 and {MAX_DAYS} calendar days")
    for offset in range((end - start).days + 1):
        label = start + offset * ONE
        if label.weekday() < 5 and label not in closed:
            yield label


def validate_ohlc(row):
    o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
    if not all(math.isfinite(v) and v > 0 for v in (o, h, l, c)) or not l <= min(o,c) <= max(o,c) <= h:
        raise FeedError("Invalid hourly OHLC")
    return o,h,l,c


def aggregate(payload, symbol, start, end, *, now, closed):
    if now.utcoffset() is None:
        raise FeedError("UTC-aware current time required")
    now = now.astimezone(UTC)
    try:
        labels = list(schedule(start,end,closed))
        if not labels or labels[-1] != end:
            raise FeedError("End date must be an expected session")
        if now < timestamp(end, STOP_HOUR) + DELAY:
            raise FeedError("The final session is not closed and published yet")
        meta = payload["meta"]
        type_, allowed_exchanges = METADATA[symbol]
        if (meta["symbol"],meta["interval"],meta["type"]) != (symbol,"1h",type_) or meta.get("exchange") not in allowed_exchanges:
            raise FeedError("Unexpected provider symbol, interval, or instrument type")
        if "timezone" in meta and meta["timezone"] not in ("UTC", "Etc/UTC"):
            raise FeedError("Provider returned a non-UTC time zone")
        wanted=set(labels)
        seen={}
        for row in payload["values"]:
            label=row["datetime"]
            if not isinstance(label,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:00:00",label):
                raise FeedError("Unexpected UTC hourly timestamp")
            stamp=datetime.fromisoformat(label).replace(tzinfo=UTC)
            if stamp.date() in wanted and START_HOUR <= stamp.hour < STOP_HOUR:
                if stamp in seen:
                    raise FeedError(f"Duplicate hourly bar at {stamp.isoformat()}")
                seen[stamp]=validate_ohlc(row)
        candles=[]
        for day in labels:
            hours=[timestamp(day,i) for i in range(START_HOUR,STOP_HOUR)]
            missing=[t.isoformat() for t in hours if t not in seen]
            if missing:
                raise FeedError("Missing required hourly bars: " + ", ".join(missing)
                                + ". Check provider history or verify an actual session closure.")
            vals=[seen[t] for t in hours]
            candles.append(dict(date=day.isoformat(),open=vals[0][0],high=max(x[1] for x in vals),
                                low=min(x[2] for x in vals),close=vals[-1][3],volume=None))
        return candles
    except FeedError:
        raise
    except (KeyError,TypeError,ValueError,AttributeError):
        raise FeedError("Malformed provider candle response") from None


def fetch(symbol,start,end,key):
    if not key or not re.fullmatch(r"[A-Za-z0-9_-]+",key):
        raise FeedError("Set the Twelve Data key locally")
    query=dict(symbol=symbol,interval="1h",timezone="UTC",order="asc",outputsize=5000,
               start_date=f"{start} {START_HOUR:02}:00:00",
               end_date=f"{end} {STOP_HOUR:02}:00:00")
    req=Request(f"{URL}?{urlencode(query)}")
    req.add_unredirected_header("Authorization",f"apikey {key}")
    try:
        with build_opener(NoRedirect()).open(req,timeout=25) as result:
            payload=json.load(result)
    except HTTPError as exc:
        raise FeedError(f"Twelve Data returned HTTP {exc.code}") from None
    except (URLError,OSError,ValueError):
        raise FeedError("Unable to fetch or decode Twelve Data hourly prices") from None
    if not isinstance(payload,dict):
        raise FeedError("Malformed provider response")
    if payload.get("status")=="error":
        code=payload.get("code")
        raise FeedError(f"Twelve Data rejected the request (code {code if type(code) is int else 'unknown'})")
    return payload


def sync(symbol, database, archive, *, one_way_bps, start=None, closures=None, now=None):
    """First run is historical seed; afterwards accept no more than one new session."""
    now=now or datetime.now(UTC)
    closed=load_closures(closures)
    end=latest_label(now,closed)
    with closing(bot.connect(database,symbol=symbol,one_way_bps=one_way_bps)) as db:
        try:
            with bot.transaction(db):
                seen,_=bot.reconciled(db)
            if seen:
                anchored=date.fromisoformat(next(iter(seen)))
                if start is not None and start!=anchored:
                    raise FeedError("Start date differs from the ledger's committed history")
                start=anchored
                if next(reversed(seen))==end.isoformat():
                    return dict(processed=0,**bot.status(db,expected=end))
                last=date.fromisoformat(next(reversed(seen)))
                if len(list(schedule(last+ONE,end,closed))) != 1:
                    raise FeedError("Expected exactly one unprocessed session; inspect the missed sessions")
                fetch_start=last
            else:
                start=start or end-90*ONE
                if len(list(schedule(start,end,closed)))<51:
                    raise FeedError("At least 51 expected sessions are needed to initialize")
                fetch_start=start
            key=os.environ.get("TWELVE_DATA_API_KEY","").strip()
            payload=fetch(symbol,fetch_start,end,key)
            candles=aggregate(payload,symbol,fetch_start,end,now=now,closed=closed)
            if seen and candles[0]!=seen[str(last)]:
                raise FeedError("Provider revised the last committed session; inspect before resuming")
            raw=bot.canonical(dict(symbol=symbol,session=SESSION,
                                   requested_start=str(fetch_start),requested_end=str(end),
                                   closures={str(d):r for d,r in closed.items() if fetch_start<=d<=end},
                                   metadata={k:payload["meta"][k] for k in ("symbol","interval","type","exchange","timezone")
                                             if k in payload["meta"]},candles=candles))
            fingerprint=bot.digest(json.loads(raw))
            archive.mkdir(parents=True,exist_ok=True)
            target=archive/f"{symbol.replace('/','-')}-{fingerprint[:16]}.json"
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(mode="w",dir=archive,encoding="utf-8",delete=False) as f:
                    tmp=Path(f.name)
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.link(tmp,target)
                except FileExistsError:
                    if target.read_text()!=raw:
                        raise FeedError("Archive hash collision or damaged file")
            finally:
                if tmp is not None:
                    tmp.unlink()
            joined=list(seen.values())+candles[1:] if seen else candles
            count=0
            with bot.transaction(db,write=True):
                while bot.step(db,joined,fresh=bool(seen)) is not None:
                    count+=1
                    if seen:
                        break
                bot.event(db,"snapshot_checked",dict(sha256=fingerprint,session=SESSION,last_candle=str(end),processed=count))
            return dict(processed=count,session=SESSION,**bot.status(db,expected=end))
        except (ValueError,OSError) as exc:
            bot.event(db,"input_or_state_block",{"reason":str(exc)})
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("symbol",choices=METADATA)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--cost-bps",type=float,required=True)
    p.add_argument("--start",type=date.fromisoformat)
    p.add_argument("--closures",type=Path,help="JSON of independently verified UTC dates and closure reasons")
    p.add_argument("--archive",type=Path,default=Path("session_snapshots"))
    p.add_argument("--dashboard",type=Path)
    a=p.parse_args()
    try:
        s=sync(a.symbol,a.db,a.archive,one_way_bps=a.cost_bps,start=a.start,closures=a.closures)
        if a.dashboard:
            with a.dashboard.open("x",encoding="utf-8") as f:
                f.write(bot.dashboard(s))
        print(json.dumps(s,indent=2,allow_nan=False))
    except (ValueError,OSError) as exc:
        p.exit(2,f"Paper sync blocked: {exc}\n")


if __name__=="__main__":
    main()
