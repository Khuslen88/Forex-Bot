import io
import json
import unittest
from datetime import date, datetime, timezone
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import strict_market_data as m


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def payload(symbol="BTC/USD", exchange="Binance"):
    return dict(symbol=symbol, source="Twelve Data", interval="1day",
                requested_start="2025-01-03", requested_end="2025-01-05",
                provider_metadata=dict(symbol=symbol, interval="1day", exchange=exchange),
                candles=[dict(date=f"2025-01-0{d}", open=1, high=3, low=1, close=2, volume=10)
                         for d in (3, 4, 5)])


def valid(obj, now="2025-01-06T00:06:00Z", **kwargs):
    return m.validate_snapshot_bytes(json.dumps(obj).encode(), now=stamp(now), **kwargs)


class StrictDataTests(unittest.TestCase):
    def test_utc_close_and_weekends(self):
        result = valid(payload(), require_fresh=True)
        self.assertEqual(result.latest_closed_at, stamp("2025-01-06T00:00:00Z"))
        self.assertEqual(result.candles[1].opens_at.tzinfo, timezone.utc)
        self.assertEqual(result.legacy_rows()[1], ("2025-01-04", 1., 2.))
        self.assertEqual(result.candles[1].label.weekday(), 5)

    def test_naive_clock_and_unpublished_candle(self):
        with self.assertRaisesRegex(m.FeedError, "timezone-aware"):
            m.validate_snapshot_bytes(json.dumps(payload()).encode(), now=datetime(2025, 1, 6))
        for t in ("2025-01-05T23:59:00Z", "2025-01-06T00:04:59Z"):
            with self.assertRaisesRegex(m.FeedError, "not closed"):
                valid(payload(), t)

    def test_stale_and_venue(self):
        with self.assertRaisesRegex(m.FeedError, "Stale"):
            valid(payload(), "2025-01-07T00:06:00Z", require_fresh=True)
        with self.assertRaisesRegex(m.FeedError, "venue"):
            valid(payload(exchange="Coinbase"))
        with self.assertRaisesRegex(m.FeedError, "overridden"):
            valid(payload(), expectation=m.FeedExpectation("BTC/USD", "Twelve Data", "Coinbase"))
        x = payload()
        x["provider_metadata"]["exchange_timezone"] = "Australia/Sydney"
        with self.assertRaisesRegex(m.FeedError, "UTC"):
            valid(x)

    def test_integrity(self):
        for pos in (0, 1, 2):
            x = payload()
            del x["candles"][pos]
            with self.assertRaisesRegex(m.FeedError, "Missing"):
                valid(x)
        x = payload()
        x["candles"][2] = x["candles"][1]
        with self.assertRaisesRegex(m.FeedError, "duplicate"):
            valid(x)
        x = payload()
        x["candles"].reverse()
        with self.assertRaisesRegex(m.FeedError, "unsorted"):
            valid(x)
        for bad in (float("nan"), float("inf"), 0, True, 4):
            x = payload()
            x["candles"][0]["close"] = bad
            with self.assertRaises(m.FeedError):
                valid(x)

    def test_fx_metals_fail_closed_without_calendar(self):
        for symbol in ("EUR/USD", "XAU/USD"):
            x = payload(symbol, None)
            with self.assertRaisesRegex(m.FeedError, "no confirmed"):
                valid(x)
            with self.assertRaisesRegex(m.FeedError, "confirmed UTC"):
                valid(x, expectation=m.FeedExpectation(symbol, "Twelve Data", None))
            # Synthetic session, not an assertion about provider behavior.
            d = date(2025, 1, 3)
            x["candles"] = x["candles"][:1]
            rule = m.FeedExpectation(symbol, "Twelve Data", None,
                (m.SessionWindow(d, stamp("2025-01-03T09:00:00Z"), stamp("2025-01-03T20:00:00Z")),),
                d, date(2025, 1, 8))
            self.assertEqual(valid(x, require_fresh=True, expectation=rule).latest_closed_at,
                             stamp("2025-01-03T20:00:00Z"))

    def test_pinned_transport(self):
        x = payload()
        incoming = dict(meta=x["provider_metadata"], values=[
            dict(datetime=row["date"], **{k: v for k, v in row.items() if k != "date"})
            for row in reversed(x["candles"])
        ])
        incoming["meta"]["discard_me"] = "irrelevant"
        op = Mock()
        op.open.return_value = io.BytesIO(json.dumps(incoming).encode())
        args = (date(2025, 1, 3), date(2025, 1, 5))
        clock = stamp("2025-01-06T00:06:00Z")
        with patch.object(m, "build_opener", return_value=op):
            raw = m.fetch_btc_snapshot(*args, now=clock, key="fake-test-key")
        req = op.open.call_args.args[0]
        self.assertIn("exchange=Binance", req.full_url)
        self.assertNotIn("fake-test-key", req.full_url)
        self.assertEqual(req.get_header("Authorization"), "apikey fake-test-key")
        self.assertNotIn("discard_me", json.loads(raw)["provider_metadata"])
        self.assertEqual(len(m.validate_snapshot_bytes(raw, now=clock).candles), 3)
        op.open.side_effect = HTTPError(req.full_url, 401, "sensitive provider message", {}, None)
        with patch.object(m, "build_opener", return_value=op):
            with self.assertRaisesRegex(m.FeedError, "^Twelve Data request failed [(]HTTP 401[)]$"):
                m.fetch_btc_snapshot(*args, now=clock, key="fake-test-key")


if __name__ == "__main__":
    unittest.main()
