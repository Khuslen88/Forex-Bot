import unittest
from datetime import date, timedelta
from walk_forward import evaluate, fit_tabular_rl, score, state


def bars(n):
    return [((date(2024, 1, 1) + timedelta(days=i)).isoformat(), 100 + i + i % 7,
             101 + i - i % 5) for i in range(n)]


class WalkForwardTest(unittest.TestCase):
    config = dict(train_bars=30, test_bars=20, fast=5, slow=20, cost_bps=10)

    def test_folds_and_chronology(self):
        rows = bars(80)
        run = score(rows, **self.config)
        self.assertEqual(run, score(rows, **self.config))
        self.assertEqual(len(run["folds"]), 2)
        self.assertEqual(run["unused_trailing_bars"], 10)
        for fold in run["folds"]:
            self.assertLess(fold["train_end"], fold["test_start"])
            self.assertEqual(fold["strategies"]["cash"]["return_pct"], 0)
            for strat in fold["strategies"].values():
                for fill in strat["fills"]:
                    self.assertLess(fill["signal_date"], fill["fill_date"])

    def test_later_prices_cannot_change_first_fold(self):
        x = bars(80)
        y = x[:50] + [(d, o * 2, c * 2) for d, o, c in x[50:]]
        self.assertEqual(score(x, **self.config)["folds"][0], score(y, **self.config)["folds"][0])

    def test_actual_position_and_cost(self):
        x = bars(25)
        closes = [r[2] for r in x]
        self.assertNotEqual(state(closes, 0), state(closes, 1))
        seen = []
        report = evaluate(x[:20], x[20:], lambda w, p: seen.append(p) or 1, 0.01, 100)
        self.assertEqual(seen, [0, 1, 1, 1, 1])
        self.assertEqual(report["fills"][0]["price"], x[20][1])
        self.assertGreater(report["total_cost"], 0)
        self.assertTrue(fit_tabular_rl(x, 0.01))

    def test_reject_nonchronological(self):
        x = bars(51)
        x[10:12] = reversed(x[10:12])
        with self.assertRaisesRegex(ValueError, "chronological"):
            score(x, **self.config)
