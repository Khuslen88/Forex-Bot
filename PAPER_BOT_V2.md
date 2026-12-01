# Paper Bot v2

This is a BTC/USD-only operational pilot, not a live bot or a return forecast.
It imports no broker library. Existing services and live settings are not
changed. Keep credentials out of code and the repository. The fetch and sync commands only request
market data from Twelve Data.

## Try the offline loop

Use Python 3.10+ and run from the repository root.

```sh
python3 -m unittest discover -s tests -v
python3 strict_market_data.py --inspect path/to/BTC-USD-snapshot.json
python3 walk_forward.py path/to/BTC-USD-snapshot.json --cost-bps 10 --out eval.json
python3 paper_cycle.py --db btc-historical.sqlite replay path/to/BTC-USD-snapshot.json
python3 paper_cycle.py --db btc-historical.sqlite dashboard status.html --expected-date 2025-12-31
```

- Strict data gate pins the observed Twelve Data BTC/USD series labelled
  Binance; it does not claim that label is a directly executable venue
  instrument. It requires an unbroken UTC daily series, closed bars plus
  publication allowance, valid prices, and exact coverage. The replay and
  expanding-window strategy evaluator use this same gate. The legacy
  exploratory replay remains available but does not enforce operational sessions.
- EUR/USD and XAU/USD strict processing requires an independently confirmed
  session calendar supplied to the data module. The runtime deliberately accepts
  only BTC. Do not infer another asset's weekends or cutoffs from the BTC rules.
- The evaluator trains a new lightweight tabular RL benchmark, with paper position
  in its observation, and compares it with fixed SMA, cash and buy-and-hold on
  identical chronological folds. It does not run legacy DQN/PPO checkpoints.
  Already-inspected 2025 data is not an untouched holdout. The evaluator's
  full allocation is for matched strategy comparisons, not the risk-capped cycle.
- The stateful cycle uses SMA by design. The separate legacy CLI now passes
  the actual position to its model in paper mode; MT5 and the legacy dashboard
  are unchanged. Example simulation limits: 25% maximum
  exposure for entries, 2% close-to-close daily loss halt, 8% drawdown halt,
  fixed illustrative 10 bps one-way cost, no leverage or shorting. Limits
  aren't guarantees: gaps can exceed a threshold, and a simulated exit may
  reject or only partially fill. A risk halt stays latched; manual resume only
  clears manual pause. Don't bypass a risk halt by creating a fresh ledger.
- State, order attempts and fills are written atomically to a SQLite ledger.
  An interrupted pre-commit cycle rolls back. A committed cycle isn't applied
  again if the same snapshot is retried. The bot refuses revised historical
  bars and reconstructs cash, size and equity before processing another bar.
  Rejected attempts and partial fills can be simulated with `--simulate`.
- This is daily closed-bar replay, not broker fill verification: inferred
  historical open fills are simulated, and costs are assumptions. There is
  no live mode, continuous minute-level surveillance or external delivery.

## Operational paper checks

Use a **separate** DB for ongoing paper checks. Seed it with validated recent
history, ideally ending on yesterday's last published closed UTC candle. To
fetch that history using a key already set securely in your local environment:

```sh
python3 strict_market_data.py --fetch-btc --require-fresh
python3 paper_cycle.py --db btc-paper.sqlite replay market_snapshots/BTC-USD-YOUR-HASH.json
```

After the next candle publishes, run:

```sh
python3 paper_cycle.py --db btc-paper.sqlite sync
python3 paper_cycle.py --db btc-paper.sqlite health
python3 paper_cycle.py --db btc-paper.sqlite dashboard fresh-status.html
```

`sync` checks the pinned source and only advances one newly closed candle. It
refuses missed backlogs rather than making pretend current trades. `health`
uses a nonzero exit status for stale/missed cycles, pauses, risk halts, failed
inputs and execution/state problems. Read JSON or the static HTML dashboard for
the decision and event log. These commands are suitable for a scheduler, but
no scheduler, hosting, push channel or persistent key storage is installed.

```sh
python3 paper_cycle.py --db btc-paper.sqlite pause
python3 paper_cycle.py --db btc-paper.sqlite resume
```
