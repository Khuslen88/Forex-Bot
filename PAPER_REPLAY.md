# Multi-asset paper replay

Add these files to the root of Forex-Bot. Nothing in the existing trader is
changed. This harness deliberately does not import the broker or RL stack.

1. Set `TWELVE_DATA_API_KEY` in your local environment.
2. Fetch fixed historical snapshots:
   `python3 multi_asset_data.py --start 2025-01-01 --end 2025-12-31`
3. From each generated file, run:
   `python3 paper_replay.py market_snapshots/FILE.json --cost-bps 10 --out replay.json`
   Use a new report filename and a symbol-specific cost assumption; 10 bps is
   an example, not an estimate. Run each symbol separately.
4. Check independent replay behavior:
   `python3 -m unittest discover -s tests -p test_paper_replay.py -v`

The report records the exact snapshot hash, simulated fills, equity curve,
max drawdown, and a same-start buy-and-hold comparison. The strategy uses
completed daily candles and fills at the next available candle's open.
Do not use a snapshot until you have verified its venue, calendar coverage,
daily boundary, and adequate historical depth. Gold history may depend on
your Twelve Data plan. This is a long/cash illustration, not a broker fill
model: one-way costs are flat estimates, open positions are marked at the
last close, and there is no leverage, funding, futures rolling or live mode.
No performance conclusion can be drawn from the synthetic tests.
