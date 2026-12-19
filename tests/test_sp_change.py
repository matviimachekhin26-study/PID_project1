# Зміна уставки та інших параметрів «на ходу» (Пауза → Застосувати → Продовжити). Написано з допомогою ШІ.
import csv
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from control_loop import ControlLoop, DataBuffer
from loop_process import LoopProcess
from pid_models import load_defaults


def run_until(loop, t, timeout=20.0):
    # чекати, доки модельний час дійде до t
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        d = loop.data
        if hasattr(loop, "poll"):
            loop.poll()
        if len(d.t) and d.t[-1] >= t:
            return
        time.sleep(0.02)
    raise AssertionError(f"модельний час не дійшов до {t} с")


class SimSetpointTest(unittest.TestCase):

    def run_loop(self, kind):
        p = load_defaults()
        p.update(time=4.0, realtime=False)  # тут перевіряється SP, а не встигання (test_realtime.py)
        loop = ControlLoop(p, "sim", kind)
        loop.start()
        run_until(loop, 1.5)
        loop.pause()
        loop.apply(dict(p, SP=50.0))
        loop.resume()
        loop.join(15.0)
        self.assertFalse(loop.is_alive())
        self.assertTrue(loop.finished, loop.error)
        return loop, loop.data.snapshot()

    def check_common(self, d, dt_rec):
        t, sp = d["t"], d["sp"]
        self.assertTrue(np.allclose(np.diff(t), dt_rec), "пропущені кроки або точки")  # пауза не губить кроків
        self.assertAlmostEqual(t[-1], 4.0, places=6)
        self.assertEqual(sp[0], 100.0)
        self.assertEqual(sp[-1], 50.0)
        self.assertEqual(int(np.sum(np.diff(sp) != 0)), 1)  # одна зміна SP

    def test_fixed_pid_follows_new_setpoint(self):
        loop, d = self.run_loop("fixed")
        self.check_common(d, loop.dt * loop.record_every)
        self.assertLess(abs(d["pv"][0][-1] - 50.0), 2.0)

    def test_nn_pid_follows_new_setpoint_within_bounds(self):
        loop, d = self.run_loop("nn")
        self.check_common(d, loop.dt * loop.record_every)
        self.assertLess(abs(d["pv"][0][-1] - 50.0), 2.0)
        g = d["gains"][0]
        p = loop.p
        for j, name in enumerate(("Kp", "Ki", "Kd")):
            self.assertTrue(np.all(g[:, j] >= p[f"{name}_min"] - 1e-9) and np.all(g[:, j] <= p[f"{name}_max"] + 1e-9),
                            f"{name} НМ вийшов за межі")

    def test_lim_change_applies_immediately(self):
        p = load_defaults()
        p.update(time=3.0, realtime=False)
        loop = ControlLoop(p, "sim", "fixed")
        loop.start()
        run_until(loop, 1.0)
        loop.pause()
        t_change = loop.steps * loop.dt
        loop.apply(dict(p, lim=20.0, SP=0.0))  # SP 0: регулятор тисне в мінус до упору
        loop.resume()
        loop.join(15.0)
        d = loop.data.snapshot()
        after = d["t"] > t_change + 1e-9
        self.assertTrue(np.all(np.abs(d["u"][0][after]) <= 20.0 + 1e-9))
        self.assertAlmostEqual(float(d["u"][0][after].min()), -20.0, places=6)


class ProcessSetpointCsvTest(unittest.TestCase):
    # те саме через окремий процес керування, як у вікні, зі збереженням CSV і JSON після зупинки

    def test_setpoint_change_in_csv_and_json(self):
        p = load_defaults()
        p.update(time=3.0, realtime=False)
        loop = LoopProcess(p, "sim", "compare")
        loop.data = DataBuffer(2, 50)  # буфер графіків на 0,5 с: запис має зберегти всю історію
        loop.start()
        run_until(loop, 1.0, timeout=60.0)  # перший запуск процесу вантажить PyTorch
        loop.pause()
        loop.apply(dict(p, SP=40.0))
        loop.resume()
        loop.join(20.0)
        self.assertTrue(loop.finished, loop.error)
        self.assertEqual(len(loop.data.t), 50)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.csv")
            loop.record.save_csv(path)
            loop.record.save_json(os.path.join(tmp, "run.json"))
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as f:
                meta = json.load(f)

        self.assertEqual({r["controller"] for r in rows}, {"nn", "fixed"})
        nn = [r for r in rows if r["controller"] == "nn"]
        t = np.array([float(r["t_s"]) for r in nn])
        sp = np.array([float(r["sp"]) for r in nn])
        self.assertTrue(np.allclose(np.diff(t), 0.01), "у CSV пропущені точки")
        self.assertAlmostEqual(t[0], 0.01, places=6)  # з самого початку, а не лише видиме на графіку
        self.assertAlmostEqual(t[-1], 3.0, places=6)
        self.assertEqual((sp[0], sp[-1]), (100.0, 40.0))
        for r in rows[:50]:
            self.assertAlmostEqual(float(r["error"]), float(r["sp"]) - float(r["pv"]), places=3)
        self.assertEqual(len(meta["changes"]), 1)
        self.assertEqual(meta["changes"][0]["values"], {"SP": 40.0})
        self.assertAlmostEqual(meta["changes"][0]["t_s"], 1.0, delta=0.2)
        self.assertTrue(meta["stopped_by_time"])
        self.assertEqual(meta["points"] * 2, len(rows))


if __name__ == "__main__":
    unittest.main()
