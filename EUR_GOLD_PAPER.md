# EUR/USD and spot gold paper mode

The daily provider's date label does not determine whether a forex or
spot-metal bar is valid. This extension instead constructs a **strategy-defined
13:00–16:00 UTC weekday session** from three completed Twelve Data hourly bars.
It waits until 16:10 UTC before processing the same day, never uses weekend
labels, and stops if any expected hour is absent or if the overlapping session
changes. These are **three-hour research session bars**, not Twelve Data's
official daily bars, a verified broker session, gold futures, or executable
bid/ask quotes. Do not reuse models fitted to a different bar definition.

Twelve Data supports the UTC timezone parameter for intraday data but not daily
bars: https://twelvedata.com/docs/statistic-functions/linearregintercept

Run independently for both instruments. Each ledger, price archive, order ID
namespace, dashboard, and cost assumption stays separate from BTC and the
other instrument. The 2/5 bps wrapper costs are illustrative, not market quotes.
No broker or live orders are available through this code. Existing BTC ledger
configuration remains compatible.

```sh
python3 session_paper.py EUR/USD --db eur.sqlite --cost-bps 2 --dashboard eur.html
python3 session_paper.py XAU/USD --db gold.sqlite --cost-bps 5 --dashboard gold.html
```

Supply the Twelve Data key through your local environment, never the command
line or source. On Mac the accompanying `Verify EUR and Gold.command` launcher
prompts privately and does not store it. The first successful run replays
roughly 90 days of completed sessions, with a 50-session warm-up. Subsequent
runs verify the last committed session and accept at most one new completed
session. Rerunning the same session is a no-op. Catch-up after missed sessions
is deliberately blocked so that simulated fills are not silently backdated.

If a weekday holiday legitimately removed part or all of the fixed window,
confirm the closure with a reliable source before supplying
`--closures market-closures.json` (an object mapping exact UTC dates to reasons).
Never skip a data gap just to make the check pass. The launcher will read
`EUR-USD-closures.json` and `XAU-USD-closures.json` if present. There is no
unattended scheduler. This paper path does not repurpose the old RL weights.
