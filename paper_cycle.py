"""BTC/USD paper execution and monitoring; no live broker or order path."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import sqlite3

SYMBOL = "BTC/USD"
CONFIG = dict(capital=10000., fast=20, slow=50, one_way_bps=10.,
              max_exposure=.25, daily_loss=.02, max_drawdown=.08)
SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1), policy TEXT NOT NULL, paused INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS cycles(day TEXT PRIMARY KEY, candle TEXT NOT NULL, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fills(order_id TEXT PRIMARY KEY, day TEXT UNIQUE NOT NULL REFERENCES cycles(day), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
"""


def utc():
    return datetime.now(timezone.utc)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return sha256(canonical(x).encode()).hexdigest()


def connect(path, *, symbol=SYMBOL, one_way_bps=None):
    if symbol not in (SYMBOL, "EUR/USD", "XAU/USD"):
        raise ValueError("Unsupported paper instrument")
    if symbol == SYMBOL and one_way_bps is None:
        policy = CONFIG
    else:
        if one_way_bps is None or not math.isfinite(one_way_bps) or not 0 <= one_way_bps < 10000:
            raise ValueError("Supply finite one-way simulated costs below 10,000 bps")
        policy = dict(CONFIG, symbol=symbol, one_way_bps=one_way_bps)

    db = sqlite3.connect(path, timeout=15, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        db.execute("INSERT OR IGNORE INTO settings(id,policy) VALUES(1,?)", (canonical(policy),))
        if db.execute("SELECT policy FROM settings WHERE id=1").fetchone()[0] != canonical(policy):
            raise ValueError("Risk or strategy parameters changed; use a new ledger")
    except BaseException:
        db.close()
        raise
    return db


@contextmanager
def transaction(db, write=False):
    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def event(db, kind, detail):
    db.execute("INSERT INTO events(at,kind,detail) VALUES(?,?,?)", (utc().isoformat(), kind, canonical(detail)))


def get_policy(db):
    return json.loads(db.execute("SELECT policy FROM settings WHERE id=1").fetchone()[0])


def initial(policy):
    c = policy["capital"]
    return dict(cash=c, qty=0., equity=c, peak=c, desired=None, halted=False, reason="not started",
                daily_loss=0., drawdown=0., attempt=None, fill=None)


def reconciled(db):
    policy = get_policy(db)
    state, records = initial(policy), {}
    fills = {day: (oid, json.loads(payload)) for oid, day, payload in db.execute(
        "SELECT order_id,day,payload FROM fills")}
    for day, payload, result in db.execute("SELECT day,candle,result FROM cycles ORDER BY day"):
        candle, row = json.loads(payload), json.loads(result)
        cash, qty = state["cash"], state["qty"]
        fill = row["fill"]
        if fill:
            if fills.pop(day, None) != (fill["order_id"], fill):
                raise ValueError("Fill mismatch")
            q, price, fee = (fill[k] for k in ("qty", "price", "fee"))
            if fill["side"] not in ("buy", "sell") or q <= 0 or price != candle["open"]:
                raise ValueError("Invalid committed fill")
            if not math.isclose(fee, q * price * policy["one_way_bps"]/10000, abs_tol=1e-8):
                raise ValueError("Fee mismatch")
            signed = q if fill["side"] == "buy" else -q
            cash, qty = cash - signed * price - fee, qty + signed
        if day != row["date"] or day != candle["date"] or cash < -1e-8 or qty < -1e-8 or not all(
            math.isclose(row[k], v, abs_tol=1e-8) for k, v in
            dict(cash=cash, qty=qty, equity=cash + qty*candle["close"]).items()
        ):
            raise ValueError("Cash, position or equity mismatch")
        records[day] = candle
        state = row
    if fills:
        raise ValueError("Unexpected fills without matching decisions")
    return records, state


def step(db, candles, *, fresh=False, simulate="normal", failure=None):
    """Atomically process a single closed candle. No external calls in this transaction."""
    if simulate not in ("normal", "partial", "rejected"):
        raise ValueError("Unknown simulation mode")
    with (nullcontext() if db.in_transaction else transaction(db, write=True)):
        policy = get_policy(db)
        symbol = policy.get("symbol", SYMBOL)
        seen, prev = reconciled(db)
        n = len(seen)
        if list(seen.values()) != candles[:n]:
            raise ValueError("Committed candle history was changed or is missing")
        if n == len(candles):
            return None
        if fresh and n != len(candles)-1:
            raise ValueError("More than one candle is unprocessed; do not backdate ongoing fills")
        candle = candles[n]
        day, o, close = (candle[k] for k in ("date", "open", "close"))
        cash, qty = prev["cash"], prev["qty"]
        eq_open = cash + qty*o
        at_open = (1-eq_open/prev["equity"] >= policy["daily_loss"] or
                   1-eq_open/prev["peak"] >= policy["max_drawdown"])
        halted = prev["halted"] or at_open
        paused = bool(db.execute("SELECT paused FROM settings WHERE id=1").fetchone()[0])
        side = ("sell" if qty and (prev["desired"] == 0 or halted) else
                "buy" if not qty and prev["desired"] == 1 and not (paused or halted) else None)
        fill, attempt = None, None
        if side:
            rate = policy["one_way_bps"]/10000
            size = qty if side == "sell" else min(eq_open*policy["max_exposure"], cash/(1+rate))/o
            done = size * {"normal":1, "partial":.5, "rejected":0}[simulate]
            oid = digest([symbol, day, side, "paper-v1"])[:32]
            label = "filled" if done == size else "partial_remainder_canceled" if done else "rejected"
            attempt = dict(order_id=oid, side=side, status=label, requested_qty=size)
            if done:
                fee = done*o*rate
                signed = done if side == "buy" else -done
                cash, qty = cash - signed*o - fee, qty + signed
                fill = dict(order_id=oid, side=side, qty=done, fee=fee, price=o, day=day,
                            prior_candle=candles[n-1]["date"] if n else None,
                            trigger="risk_at_open" if at_open and side=="sell" else "prior_close")
            event(db, "order_attempt", {"date":day, **attempt})
        elif prev["desired"] == 1 and not qty:
            event(db, "entry_blocked", dict(date=day, paused=paused, risk_halt=halted))
        equity = cash + qty*close
        peak = max(prev["peak"], eq_open, equity)
        dd, loss = 1-equity/peak, 1-equity/prev["equity"]
        halted = halted or dd >= policy["max_drawdown"] or loss >= policy["daily_loss"]
        if halted and not prev["halted"]:
            event(db, "risk_halt", dict(date=day, drawdown=dd, daily_loss=loss, at_open=at_open))
        slow, fast = policy["slow"], policy["fast"]
        values = [b["close"] for b in candles[max(0,n+1-slow):n+1]]
        if halted:
            desired, reason = 0, "Risk halt: block entries and reduce exposure"
        elif len(values) < slow:
            desired, reason = None, "Warming up on closed candles"
        else:
            desired = int(sum(values[-fast:])/fast > sum(values)/slow)
            reason = "Fast average above slow" if desired else "Fast average not above slow"
            if paused and desired:
                desired, reason = None, "Manually paused: block new exposure"
        result = dict(date=day, cash=cash, qty=qty, equity=equity, peak=peak, drawdown=dd,
                      daily_loss=loss, halted=halted, desired=desired, reason=reason,
                      position_input=int(qty > 0), fill=fill, attempt=attempt)
        db.execute("INSERT INTO cycles VALUES(?,?,?)", (day, canonical(candle), canonical(result)))
        if fill:
            db.execute("INSERT INTO fills VALUES(?,?,?)", (fill["order_id"],day,canonical(fill)))
        if failure == "before_commit":
            raise RuntimeError("Simulated crash before commit")
    if failure == "after_commit":
        raise RuntimeError("Simulated lost acknowledgement after commit")
    return result


def set_pause(db, paused):
    with transaction(db, write=True):
        db.execute("UPDATE settings SET paused=? WHERE id=1", (int(paused),))
        event(db, "manual_pause" if paused else "manual_resume", {})


def status(db, expected=None):
    with transaction(db):
        policy = get_policy(db)
        symbol = policy.get("symbol", SYMBOL)
        records, s = reconciled(db)
        paused = bool(db.execute("SELECT paused FROM settings WHERE id=1").fetchone()[0])
        last = next(reversed(records), None)
        alerts = (["MANUAL_PAUSE"] if paused else []) + (["RISK_HALT"] if s["halted"] else [])
        if expected and (not last or last < expected.isoformat()):
            alerts.append("MISSED_OR_STALE_CYCLE")
        if s["attempt"] and s["attempt"]["status"] != "filled":
            alerts.append("LAST_ORDER_" + s["attempt"]["status"].upper())
        events = [dict(time=t, kind=k, detail=json.loads(x)) for t,k,x in db.execute(
            "SELECT at,kind,detail FROM events ORDER BY id DESC LIMIT 25")]
        feed_events = [e for e in events if e["kind"] in ("input_or_state_block", "snapshot_checked")]
        if feed_events and feed_events[0]["kind"] == "input_or_state_block":
            alerts.append("INPUT_OR_STATE_BLOCK")
        return dict(mode="paper-only", symbol=symbol, last_valid_candle=last, cycles=len(records),
                    cash=s["cash"], equity=s["equity"], **({"position_btc": s["qty"]} if symbol == SYMBOL else {"position_units": s["qty"]}),
                    drawdown_pct=100*s["drawdown"], costs=sum(json.loads(x[0])["fee"] for x in db.execute(
                    "SELECT payload FROM fills")), reason=s["reason"], alerts=alerts, config=policy,
                    last_decision=s, events=events)


def dashboard(s):
    def escape(value):
        return html.escape(str(value))
    table = "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>"
                    for k,v in s.items() if k not in ("events", "last_decision", "config"))
    details = html.escape(json.dumps({k:s[k] for k in ("config","last_decision","events")}, indent=2))
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><title>BTC Paper Bot</title>"
            "<style>body{font:16px system-ui;max-width:850px;margin:2em auto;padding:0 1em}"
            "td,th{text-align:left;padding:.4em;border-bottom:1px solid #ccc}pre{white-space:pre-wrap}</style>"
            f"<h1>{escape(s['symbol'])} Paper Bot</h1><p>Offline simulation. No broker connection.</p><table>"
            + table + "</table><h2>Audit log</h2><pre>" + details + "</pre></html>")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    sp = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("step","replay"):
        q = sp.add_parser(cmd)
        q.add_argument("snapshot", type=Path)
        q.add_argument("--simulate", choices=("normal","partial","rejected"), default="normal")
        if cmd == "step":
            q.add_argument("--historical", action="store_true")
    q = sp.add_parser("sync", help="Fetch the latest closed BTC candle and advance once")
    q.add_argument("--snapshots", type=Path, default=Path("market_snapshots"))
    for cmd in ("status","health","dashboard","pause","resume"):
        q = sp.add_parser(cmd)
        if cmd in ("health","dashboard"):
            q.add_argument("--expected-date", type=date.fromisoformat)
        if cmd == "dashboard":
            q.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        with closing(connect(a.db)) as db:
            if a.cmd in ("step","replay","sync"):
                from strict_market_data import (fetch_btc_snapshot, latest_btc_label,
                                                load_validated_snapshot, save_snapshot)
                fresh = a.cmd == "sync" or (a.cmd == "step" and not a.historical)
                try:
                    now = utc()
                    path = getattr(a, "snapshot", None)
                    if a.cmd == "sync":
                        with transaction(db):
                            records, _ = reconciled(db)
                        if not records:
                            raise ValueError("Seed the ledger with validated history using replay first")
                        latest = latest_btc_label(now)
                        last = date.fromisoformat(next(reversed(records)))
                        if last >= latest:
                            print(json.dumps(dict(processed_now=0, **status(db)), indent=2, allow_nan=False))
                            return 0
                        if last != latest - timedelta(days=1):
                            raise ValueError("Missed more than one BTC candle; inspect before resuming")
                        first = date.fromisoformat(next(iter(records)))
                        path = save_snapshot(fetch_btc_snapshot(first, latest, now=now), a.snapshots, now=now)
                    feed = load_validated_snapshot(path, now=now, require_fresh=fresh)
                    if (feed.symbol, feed.source, feed.venue) != (SYMBOL, "Twelve Data","Binance"):
                        raise ValueError("BTC cycle requires the pinned Binance BTC/USD series")
                    bars = [dict(date=b.label.isoformat(), open=b.open, high=b.high, low=b.low,
                                 close=b.close, volume=b.volume) for b in feed.candles]
                    count = 0
                    while step(db, bars, fresh=fresh, simulate=getattr(a, "simulate", "normal")) is not None:
                        count += 1
                        if a.cmd != "replay":
                            break
                    event(db, "snapshot_checked", {"sha256":feed.sha256,
                                                   "last_candle":bars[-1]["date"],"processed":count})
                except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
                    event(db,"input_or_state_block",{"reason":str(exc)})
                    raise
                print(json.dumps(dict(processed_now=count, **status(db)), indent=2, allow_nan=False))
                return 0
            if a.cmd in ("pause","resume"):
                set_pause(db, a.cmd == "pause")
            from strict_market_data import latest_btc_label
            expected = ((a.expected_date or latest_btc_label(utc()))
                        if a.cmd in ("health","dashboard") else None)
            s = status(db,expected=expected)
            if a.cmd == "dashboard":
                with a.output.open("x", encoding="utf-8") as f:
                    f.write(dashboard(s))
                print(a.output)
            else:
                print(json.dumps(s, indent=2, allow_nan=False))
            return 2 if a.cmd == "health" and s["alerts"] else 0
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        p.exit(2, f"Paper bot stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
