from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import paper_cycle
import session_paper as s

UTC = timezone.utc


def fixture(symbol,start,end):
    rows=[]
    for d in s.schedule(start,end,{}):
        base=100+(d-date(2025,1,1)).days/10
        for i in range(13,16):
            rows.append(dict(datetime=f"{d} {i}:00:00",open=base+i,
                             high=base+i+1,low=base+i-1,close=base+i+.5))
    return dict(meta=dict(symbol=symbol,interval="1h",type=s.METADATA[symbol][0],
                          timezone="UTC"),values=rows)


class Sessions(unittest.TestCase):
    def test_schedule_and_finality(self):
        self.assertEqual(s.latest_label(datetime(2025,3,3,16,9,tzinfo=UTC),{}),date(2025,2,28))
        self.assertEqual(s.latest_label(datetime(2025,3,3,16,10,tzinfo=UTC),{}),date(2025,3,3))
        self.assertEqual(s.latest_label(datetime(2025,3,3,16,10,tzinfo=UTC),{date(2025,3,3):"closure"}),date(2025,2,28))

    def test_both_symbols_aggregate_and_block_incomplete(self):
        d=date(2025,3,3)
        for symbol in s.METADATA:
            p=fixture(symbol,d,d)
            run=lambda t: s.aggregate(p,symbol,d,d,now=t,closed={})
            now=datetime(2025,3,3,16,10,tzinfo=UTC)
            with self.assertRaisesRegex(s.FeedError,"not closed"):
                run(now-timedelta(minutes=1))
            out=run(now)
            self.assertEqual(out[0]["open"],p["values"][0]["open"])
            self.assertEqual(out[0]["close"],p["values"][-1]["close"])
            p["values"].pop()
            with self.assertRaisesRegex(s.FeedError,"Missing required hourly"):
                run(now)

    def test_sync_replay_idempotence_and_pinning(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(s,"fetch",side_effect=lambda a,b,c,k:fixture(a,b,c)) as f:
            for symbol,i in (("EUR/USD",2.),("XAU/USD",5.)):
                db=Path(tmp)/f"v{i}.sqlite"
                run=lambda d: s.sync(symbol,db,Path(tmp)/"archive",one_way_bps=i,
                                     now=datetime(2025,4,d,17,tzinfo=UTC))
                x=run(1)
                self.assertGreaterEqual(x["processed"],51)
                self.assertEqual(x["symbol"],symbol)
                self.assertEqual(run(2)["processed"],1)
                self.assertEqual(f.call_args.args[1:3],(date(2025,4,1),date(2025,4,2)))
                self.assertEqual(run(2)["processed"],0)
                with self.assertRaisesRegex(ValueError,"Risk or strategy parameters changed"):
                    paper_cycle.connect(db,symbol="XAU/USD" if i==2. else "EUR/USD",one_way_bps=i)
                with self.assertRaisesRegex(s.FeedError,"missed sessions"):
                    run(4)

    def test_btc_original_ledger_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"btc.sqlite"
            with paper_cycle.connect(path) as db:
                self.assertEqual(paper_cycle.get_policy(db),paper_cycle.CONFIG)
                self.assertIn("position_btc",paper_cycle.status(db))
