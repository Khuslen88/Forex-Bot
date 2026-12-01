"""Smoke test legacy inference without loading a model or broker."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None


@unittest.skipIf(np is None or pd is None, "Legacy inference needs numpy/pandas")
class PaperPositionTest(unittest.TestCase):
    def invoke(self, broker, position):
        src = Path(__file__).resolve().parents[1] / "live_trader.py"
        code = ast.parse(src.read_text(encoding="utf-8"))
        code.body = [f for f in code.body if isinstance(f, ast.FunctionDef)
                     and f.name in {"get_model_action", "run_pair"}]
        observed, queried, executed = [], [], []

        def predict(obs, deterministic):
            self.assertTrue(deterministic)
            observed.append(float(obs[21]))
            return 0, None

        model = SimpleNamespace(observation_space=SimpleNamespace(shape=(29,)), predict=predict)
        df = pd.DataFrame({"Close": [100 + x for x in range(25)],
                           **{k: [1.0] * 25 for k in ("RSI", "MACD", "MACD_signal",
                                                      "BB_width", "ATR", "ADX", "SMA_ratio")}})
        client = SimpleNamespace(
            get_net_position=lambda s: queried.append(s) or position,
            get_account_summary=lambda: {"balance": 1},
        )
        args = SimpleNamespace(broker=broker, pair="EURUSD", model=None,
                               use_best=False, units=1, dry_run=True)
        ns = dict(np=np, pd=pd, get_symbol=lambda pair, broker: pair,
                  load_model=lambda *a, **kw: model, fetch_and_prepare=lambda *a, **kw: df,
                  ACTION_NAMES={0: "HOLD"}, execute_action=lambda *a: executed.append(a),
                  log_trade=lambda *a: None)
        exec(compile(code, str(src), "exec"), ns)
        with redirect_stdout(StringIO()):
            ns["run_pair"]("EURUSD", client, args)
        self.assertEqual(len(executed), 1)
        self.assertIs(executed[0][-1], True)
        return observed, queried

    def test_paper_observes_position(self):
        for p in (-1, 0, 1):
            with self.subTest(position=p):
                self.assertEqual(self.invoke("paper", p), ([p], ["EURUSD"]))

    def test_mt5_path_unchanged(self):
        self.assertEqual(self.invoke("mt5", 1), ([0], []))
