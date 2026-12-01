import contextlib
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import paper_cycle
import strict_market_data


def make_snapshot(n):
    start = date(2025,1,1)
    candles = []
    for i in range(n):
        d = start+timedelta(days=i)
        price = 100.0+i
        candles.append(dict(date=d.isoformat(),open=price,close=price,
                            high=price+1,low=price-1,volume=2.))
    return json.dumps(dict(source="Twelve Data",symbol="BTC/USD",interval="1day",
                           requested_start=str(start),requested_end=str(d),
                           provider_metadata=dict(symbol="BTC/USD",exchange="Binance",interval="1day"),
                           candles=candles)).encode()


class TestSync(unittest.TestCase):
    def test_sync_health_and_dashboard_end_to_end(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            snap=root/"btc.json"
            snap.write_bytes(make_snapshot(50))
            db=root/"state.sqlite"
            base=[sys.executable,"paper_cycle.py","--db",str(db)]
            subprocess.run(base+["replay",str(snap)],check=True,capture_output=True)
            args=["paper_cycle.py","--db",str(db),"sync","--snapshots",str(root/"cache")]
            now=datetime(2025,2,21,0,10,tzinfo=timezone.utc)
            with (patch.object(sys,"argv",args), patch.object(paper_cycle,"utc",return_value=now),
                  patch.object(strict_market_data,"fetch_btc_snapshot",return_value=make_snapshot(51)) as fetch,
                  contextlib.redirect_stdout(io.StringIO()) as output):
                self.assertEqual(paper_cycle.main(),0)
                result=json.loads(output.getvalue())
                self.assertEqual(result["processed_now"],1)
                self.assertEqual(result["last_decision"]["fill"]["side"],"buy")
                self.assertEqual(fetch.call_args.args,(date(2025,1,1),date(2025,2,20)))
                output.seek(0)
                output.truncate()
                self.assertEqual(paper_cycle.main(),0)
                self.assertEqual(json.loads(output.getvalue())["processed_now"],0)
                self.assertEqual(fetch.call_count,1)
            self.assertEqual(subprocess.run(base+["health","--expected-date","2025-02-21"],
                                            capture_output=True).returncode,2)
            html=root/"dashboard.html"
            subprocess.run(base+["dashboard",str(html),"--expected-date","2025-02-20"],
                           check=True,capture_output=True)
            self.assertIn("2025-02-20",html.read_text())
