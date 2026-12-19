# Строга синхронізація з реальним часом: відставання понад допуск — помилка, кроки не пропускаються. Написано з допомогою ШІ.
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from control_loop import ControlLoop
from pid_models import load_defaults


class RealtimeTest(unittest.TestCase):

    def make(self, **kw):
        p = load_defaults()
        p.update(realtime=True, rt_tol=100.0, time=1.0)
        p.update(kw)
        return ControlLoop(p, "sim", "fixed")

    def test_keeps_up_and_takes_wall_time(self):
        # допуск із запасом: Windows зрідка затримує потік на ~100 мс (бачили 107 мс), тест не про це
        loop = self.make(rt_tol=300.0)
        start = time.perf_counter()
        loop.start()
        loop.join(10.0)
        wall = time.perf_counter() - start
        self.assertTrue(loop.finished, loop.error)
        self.assertEqual(loop.steps, 1000)  # усі кроки
        self.assertGreaterEqual(wall, 1.0)  # модельний час не випереджає реальний
        self.assertLess(wall, 1.5)
        t = loop.data.snapshot()["t"]
        self.assertTrue(np.allclose(np.diff(t), 0.01))

    def test_lag_over_tolerance_is_an_error(self):
        loop = self.make(time=0.0)
        slow = loop._sim_step

        def step():
            if loop.steps == 300:
                time.sleep(0.25)  # один крок «завис» на 250 мс при допуску 100 мс
            slow()
        loop._sim_step = step
        loop.start()
        loop.join(5.0)
        self.assertFalse(loop.is_alive())
        self.assertIsNotNone(loop.error)
        self.assertIn("відстає від реального часу", loop.error)
        self.assertEqual(loop.steps, 301)  # зупинка саме там, без пропущених кроків до неї

    def test_without_sync_lag_is_caught_up(self):
        loop = self.make(realtime=False, time=1.0)
        slow = loop._sim_step

        def step():
            if loop.steps == 300:
                time.sleep(0.25)
            slow()
        loop._sim_step = step
        loop.start()
        loop.join(10.0)
        self.assertTrue(loop.finished, loop.error)
        self.assertEqual(loop.steps, 1000)  # відставання догнане, жоден крок не пропущено


if __name__ == "__main__":
    unittest.main()
