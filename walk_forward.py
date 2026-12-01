"""Expanding-window strategy comparisons on a fixed, validated paper snapshot."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from strict_market_data import validate_snapshot_bytes


def state(closes, held):
    momentum = closes[-1] / closes[-6] - 1
    return (int(closes[-1] > sum(closes[-20:]) / 20),
            -1 if momentum < -0.005 else 1 if momentum > 0.005 else 0, held)


def fit_tabular_rl(training, rate):
    """Fit empirical Bellman action values; use the training prefix only."""
    transitions = defaultdict(list)
    closes = []
    for i, (_, _, close) in enumerate(training[:-1]):
        closes.append(close)
        if len(closes) < 20:
            continue
        _, next_open, next_close = training[i + 1]
        next_closes = [*closes[-19:], next_close]
        for held in (0, 1):
            for target in (0, 1):
                gap = math.log(next_open / close) if held else 0
                intraday = math.log(next_close / next_open) if target else 0
                fee = 0 if target == held else (-math.log1p(rate) if target else math.log1p(-rate))
                transitions[state(closes, held), target].append(
                    (gap + intraday + fee, state(next_closes, target)))
    q = dict.fromkeys(transitions, 0.0)
    for _ in range(32):
        q = {k: sum(reward + 0.9 * max(q.get((nxt, 0), 0), q.get((nxt, 1), 0))
                    for reward, nxt in outcomes) / len(outcomes)
             for k, outcomes in transitions.items()}
    return q


def rl_policy(q, closes, held):
    key = state(closes, held)
    cash, long = q.get((key, 0)), q.get((key, 1))
    if cash is None or long is None or cash == long:
        return held
    return int(long > cash)


def evaluate(history, upcoming, policy, rate, capital):
    """Initial signal uses last training close; fills use next open with costs."""
    closes = [c for _, _, c in history]
    cash, qty, peak, dd, total_cost = capital, 0.0, capital, 0.0, 0.0
    signal_date = history[-1][0]
    target = policy(closes, 0)
    ledger, fills = [], []
    for i, (day, opn, close) in enumerate(upcoming):
        if target not in (0, 1):
            raise ValueError("Policy must return 0 (cash) or 1 (long)")
        if target != bool(qty):
            if target:
                qty = cash / (opn * (1 + rate))
                size, cash = qty, 0.0
            else:
                size, qty = qty, 0.0
                cash = size * opn * (1 - rate)
            fee = size * opn * rate
            total_cost += fee
            fills.append(dict(signal_date=signal_date, fill_date=day, price=opn,
                              side="buy" if target else "sell", qty=size, cost=fee))
        equity = cash + qty * close
        peak = max(peak, equity)
        dd = max(dd, 1 - equity / peak)
        ledger.append(dict(date=day, equity=equity, position=int(bool(qty))))
        closes.append(close)
        if i + 1 < len(upcoming):
            signal_date, target = day, policy(closes, int(bool(qty)))
    return dict(return_pct=100 * (equity / capital - 1), max_drawdown_pct=100 * dd,
                total_cost=total_cost, fills=fills, equity_curve=ledger)


def score(bars, *, cost_bps, train_bars=120, test_bars=45, fast=20, slow=50, capital=10000):
    if not (0 < fast < slow and train_bars >= max(slow, 21)
            and test_bars > 0 and len(bars) >= train_bars + test_bars):
        raise ValueError("Not enough bars for a complete chronological fold and SMA warmup")
    if not math.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("Cost must be finite and below 10,000 bps")
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Capital must be finite and positive")
    dates = [x[0] for x in bars]
    if dates != sorted(set(dates)):
        raise ValueError("Bars must be strictly chronological")
    rate = cost_bps / 10000
    folds = []
    for split in range(train_bars, len(bars) - test_bars + 1, test_bars):
        prefix, test = bars[:split], bars[split:split + test_bars]
        q = fit_tabular_rl(prefix, rate)
        policies = {
            "tabular_rl": lambda w, p: rl_policy(q, w, p),
            "sma": lambda w, p: int(sum(w[-fast:]) / fast > sum(w[-slow:]) / slow),
            "buy_and_hold": lambda w, p: 1,
            "cash": lambda w, p: 0,
        }
        folds.append(dict(train_start=prefix[0][0], train_end=prefix[-1][0],
                          test_start=test[0][0], test_end=test[-1][0],
                          strategies={n: evaluate(prefix, test, pol, rate, capital)
                                      for n, pol in policies.items()}))
    summary = {}
    for name in folds[0]["strategies"]:
        results = [f["strategies"][name] for f in folds]
        summary[name] = dict(
            mean_fold_return_pct=sum(x["return_pct"] for x in results) / len(results),
            worst_fold_return_pct=min(x["return_pct"] for x in results),
            largest_fold_drawdown_pct=max(x["max_drawdown_pct"] for x in results),
            total_fills=sum(len(x["fills"]) for x in results))
    return dict(folds=folds, summary=summary, unused_trailing_bars=(len(bars) - train_bars) % test_bars)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--cost-bps", type=float, required=True)
    p.add_argument("--train-bars", type=int, default=120)
    p.add_argument("--test-bars", type=int, default=45)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--capital", type=float, default=10000)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    try:
        raw = a.snapshot.read_bytes()
        validated = validate_snapshot_bytes(raw)
        symbol, bars = validated.symbol, validated.legacy_rows()
        cfg = dict(cost_bps=a.cost_bps, train_bars=a.train_bars, test_bars=a.test_bars,
                   fast=a.fast, slow=a.slow, capital=a.capital)
        report = dict(mode="offline-expanding-walk-forward", symbol=symbol, config=cfg,
                      snapshot_sha256=hashlib.sha256(raw).hexdigest(),
                      caveats=["new tabular RL benchmark, not legacy DQN/PPO",
                               "previously inspected history is not an untouched holdout",
                               "each fold resets to cash; final inventory marked at last close",
                               "fixed assumed one-way costs and fills at next available open"],
                      **score(bars, **cfg))
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if a.out:
            with a.out.open("x", encoding="utf-8") as f:
                f.write(output)
        else:
            print(output, end="")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
