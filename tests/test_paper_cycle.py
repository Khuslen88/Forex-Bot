import tempfile
import unittest
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from paper_cycle import CONFIG, connect, dashboard, set_pause, status, step


class PaperCycleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "state.sqlite"
        self.db = connect(self.path)
        self.addCleanup(self.db.close)
        start = date(2025, 1, 1)
        self.rows = [dict(date=(start + timedelta(days=i)).isoformat(), open=100.+i,
                          high=101.+i, low=99.+i, close=100.+i, volume=None) for i in range(51)]

    def warm(self):
        for _ in range(50):
            self.assertIsNone(step(self.db,self.rows)["fill"])

    def test_atomic_failure_and_restart(self):
        self.warm()
        with self.assertRaises(RuntimeError):
            step(self.db,self.rows,failure="before_commit")
        self.assertEqual(status(self.db)["cycles"],50)
        self.assertEqual(self.db.execute("SELECT count(*) FROM fills").fetchone()[0],0)
        with self.assertRaises(RuntimeError):
            step(self.db,self.rows,failure="after_commit")
        with closing(connect(self.path)) as reopened:
            self.assertIsNone(step(reopened,self.rows))
            self.assertEqual(reopened.execute("SELECT count(*) FROM fills").fetchone()[0],1)
            s = status(reopened)
            self.assertEqual(s["last_decision"]["position_input"],1)
            self.assertLessEqual(s["position_btc"]*150, CONFIG["capital"]*.25+1e-8)

    def test_partial_and_rejected(self):
        self.warm()
        self.assertIsNone(step(self.db,self.rows,simulate="rejected")["fill"])
        self.assertIn("LAST_ORDER_REJECTED",status(self.db)["alerts"])
        self.rows.append(dict(self.rows[-1],date="2025-02-21"))
        s=step(self.db,self.rows,simulate="partial")
        self.assertEqual(s["attempt"]["status"],"partial_remainder_canceled")
        self.assertAlmostEqual(s["fill"]["qty"]*2,s["attempt"]["requested_qty"])

    def test_manual_pause(self):
        self.warm()
        set_pause(self.db,True)
        self.assertIsNone(step(self.db,self.rows)["fill"])
        self.assertIn("MANUAL_PAUSE",status(self.db)["alerts"])
        set_pause(self.db,False)
        self.assertNotIn("MANUAL_PAUSE",status(self.db)["alerts"])

    def test_risk_halt_is_sticky_and_reduces_exposure(self):
        self.warm()
        self.rows[-1]["close"]=self.rows[-1]["low"]=120.
        self.assertTrue(step(self.db,self.rows)["halted"])
        self.rows.append(dict(self.rows[-1],date="2025-02-21"))
        self.assertEqual(step(self.db,self.rows)["fill"]["side"],"sell")
        set_pause(self.db,False)
        self.assertIn("RISK_HALT",status(self.db)["alerts"])

    def test_edits_and_balance_mismatch_fail_closed(self):
        self.warm()
        self.rows[0]["close"] += .1
        with self.assertRaisesRegex(ValueError,"changed or is missing"):
            step(self.db,self.rows)
        self.rows[0]["close"] -= .1
        step(self.db,self.rows)
        self.db.execute("DELETE FROM fills")
        with self.assertRaisesRegex(ValueError,"Fill mismatch"):
            status(self.db)

    def test_fresh_mode_and_dashboard(self):
        step(self.db,self.rows)
        s=status(self.db,date(2025,1,2))
        self.assertIn("MISSED_OR_STALE_CYCLE",s["alerts"])
        self.assertIn("Offline simulation",dashboard(s))
        with self.assertRaisesRegex(ValueError,"More than one"):
            step(self.db,self.rows,fresh=True)


if __name__ == "__main__":
    unittest.main()
