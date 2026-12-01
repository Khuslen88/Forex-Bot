"""Offline, long-or-cash daily baseline. No broker, credentials, or network."""
import argparse
import hashlib
import json
import math
from collections import deque
from datetime import date
from pathlib import Path

SOURCE = "Twelve Data"
SYMBOLS = {"EUR/USD", "BTC/USD", "XAU/USD"}


def load_snapshot(raw):
    data = json.loads(raw)
    symbol = data["symbol"]
    meta = data["provider_metadata"]
    if (symbol not in SYMBOLS or data["source"] != SOURCE or data["interval"] != "1day"
            or meta["symbol"] != symbol or meta["interval"] != "1day"):
        raise ValueError("Unexpected instrument, data source, or candle interval")
    start, end = (date.fromisoformat(data[k]) for k in ("requested_start", "requested_end"))
    last = date.min
    candles = []
    for item in data["candles"]:
        day = date.fromisoformat(item["date"])
        o, h, l, c = (float(item[k]) for k in ("open", "high", "low", "close"))
        if not (start <= day <= end and day > last):
            raise ValueError("Candles must be in range, unique, and chronological")
        if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c)) or not (
            l <= min(o, c) <= max(o, c) <= h
        ):
            raise ValueError(f"Invalid OHLC on {day}")
        candles.append((day.isoformat(), o, c))
        last = day
    return symbol, candles


def replay(candles, *, fast, slow, cost_bps, capital):
    if not (0 < fast < slow) or len(candles) <= slow:
        raise ValueError("Need 0 < fast < slow and at least slow + 1 candles")
    if not math.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("One-way cost must be finite and between 0 and 10000 bps")
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Initial cash must be positive and finite")
    rate = cost_bps / 10000
    cash, units, peak, max_dd = capital, 0.0, capital, 0.0
    window = deque(maxlen=slow)
    pending, previous_day = None, None
    fills, ledger = [], []
    bench_units = capital / (candles[slow][1] * (1 + rate))
    for day, open_, close in candles:
        if pending is not None and pending != bool(units):
            side = "buy" if pending else "sell"
            if pending:
                units = cash / (open_ * (1 + rate))
                fee = units * open_ * rate
                size, cash = units, 0.0
            else:
                size = units
                fee = units * open_ * rate
                cash, units = units * open_ - fee, 0.0
            fills.append(dict(signal_date=previous_day, fill_date=day, side=side,
                              price=open_, quantity=size, modeled_cost=fee))
        window.append(close)
        if len(window) == slow:
            pending = (sum(list(window)[-fast:]) / fast) > sum(window) / slow
        equity = cash + units * close
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        ledger.append(dict(date=day, target_at_close=None if pending is None else int(pending),
                           equity=equity))
        previous_day = day
    return dict(fills=fills, ledger=ledger, final_equity=equity,
                return_pct=100 * (equity / capital - 1),
                max_drawdown_pct=100 * max_dd,
                buy_hold_return_pct=100 * (bench_units * candles[-1][2] / capital - 1),
                total_modeled_cost=sum(x["modeled_cost"] for x in fills))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path, help="JSON written by multi_asset_data.py")
    p.add_argument("--cost-bps", type=float, required=True,
                   help="One-way all-in spread, fee and slippage assumption for this symbol")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--capital", type=float, default=10000)
    p.add_argument("--out", type=Path, help="New JSON report file (defaults to stdout)")
    a = p.parse_args()
    try:
        raw = a.snapshot.read_bytes()
        symbol, candles = load_snapshot(raw)
        report = dict(symbol=symbol, source=SOURCE, snapshot_sha256=hashlib.sha256(raw).hexdigest(),
                      mode="offline-paper-replay", strategy="sma-long-cash-v1",
                      final_positions="marked at last close; no forced liquidation",
                      fast=a.fast, slow=a.slow, cost_bps=a.cost_bps, initial_cash=a.capital,
                      **replay(candles, fast=a.fast, slow=a.slow, cost_bps=a.cost_bps,
                               capital=a.capital))
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if a.out:
            with a.out.open("x", encoding="utf-8") as f:
                f.write(serialized)
        else:
            print(serialized, end="")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
