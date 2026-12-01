import json
import tempfile
import unittest
from pathlib import Path
from subprocess import run
from sys import executable

from paper_replay import load_snapshot, replay

BARS = [(f"2025-01-{i:02d}", o, c) for i, (o, c) in enumerate(
    [(10, 10), (10, 12), (20, 11), (15, 9), (8, 10), (11, 12)], 1)]
CFG = dict(fast=1, slow=2, cost_bps=10, capital=1000)
SYMBOLS = ["EUR/USD", "BTC/USD", "XAU/USD"]


def snapshot(symbol, rows=BARS):
    return json.dumps(dict(symbol=symbol, source="Twelve Data", interval="1day",
                           provider_metadata=dict(symbol=symbol, interval="1day"),
                           requested_start="2025-01-01", requested_end="2025-01-31",
                           candles=[dict(date=d, open=o, high=max(o,c), low=min(o,c), close=c)
                                    for d,o,c in rows])).encode()


class ReplayTests(unittest.TestCase):
    def test_fill_next_bar_with_cost(self):
        result = replay(BARS, **CFG)
        buy, sell, *_ = result["fills"]
        self.assertEqual((buy["signal_date"], buy["fill_date"], buy["price"]),
                         ("2025-01-02", "2025-01-03", 20))
        self.assertEqual((sell["fill_date"], sell["price"]), ("2025-01-04", 15))
        self.assertGreater(buy["modeled_cost"], 0)
        self.assertLess(result["final_equity"], replay(BARS, **dict(CFG, cost_bps=0))["final_equity"])

    def test_later_bars_cannot_change_earlier_signal_or_fill(self):
        original = replay(BARS, **CFG)
        revised = replay(BARS[:4] + [(BARS[4][0], 99, 99), BARS[5]], **CFG)
        prefix = replay(BARS[:4], **CFG)
        for other in (revised, prefix):
            self.assertEqual(original["ledger"][:4], other["ledger"][:4])
            self.assertEqual(original["fills"][:2], other["fills"][:2])

    def test_no_fill_after_end(self):
        result = replay(BARS[:3], **CFG)
        self.assertEqual(len(result["fills"]), 1)
        self.assertEqual(result["ledger"][-1]["target_at_close"], 0)

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            load_snapshot(snapshot("EUR/USD", BARS[:2] + BARS[1:]))

    def test_source_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            load_snapshot(snapshot("BTC/USD").replace(b"Twelve Data", b"Other"))

    def test_cli_replays_three_markets_reproducibly(self):
        script = Path(__file__).resolve().parents[1] / "paper_replay.py"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            for symbol in SYMBOLS:
                path.write_bytes(snapshot(symbol))
                cmd = [executable, str(script), str(path), "--cost-bps", "10",
                       "--fast", "1", "--slow", "2"]
                first = run(cmd, capture_output=True, check=True).stdout
                second = run(cmd, capture_output=True, check=True).stdout
                self.assertEqual(first, second)
                self.assertEqual(json.loads(first)["symbol"], symbol)


if __name__ == "__main__":
    unittest.main()
