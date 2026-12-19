# Граничні параметри: перевірка полів вікна і поведінка моделей на крайніх значеннях. Написано з допомогою ШІ.
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import PID4
from pid_models import FixedPIDController, load_defaults
from plant_emulator import Engine


class FieldValidationTest(unittest.TestCase):
    # _read_entries справжнього вікна: що приймається, а що відкидається з повідомленням

    @classmethod
    def setUpClass(cls):
        cls.app = PID4.App(load_defaults())
        cls.app.withdraw()
        cls.good = {k: v.get() for k, v in cls.app.vars.items()}

    @classmethod
    def tearDownClass(cls):
        cls.app.on_close()

    def setUp(self):
        for k, v in self.good.items():
            self.app.vars[k].set(v)

    def read(self, **fields):
        for k, v in fields.items():
            self.app.vars[k].set(v)
        return self.app._read_entries()

    def test_defaults_are_valid(self):
        v = self.read()
        self.assertEqual(v["dt"], 0.001)

    def test_accepted_boundary_values(self):
        cases = [dict(dt="0,001"),  # кома як десятковий знак
                 dict(time=""), dict(time="0"),  # без автозупинки
                 dict(SP="0"), dict(SP="-50"), dict(K="-1"),  # нульова й від'ємна уставка, від'ємний K
                 dict(Kp_min="0"), dict(momentum="0"), dict(momentum="0.99"),
                 dict(hidden="1"), dict(hidden=str(PID4.MAX_HIDDEN)), dict(seed="0"),
                 dict(rt_tol="0"), dict(lim="1e-6"), dict(T1="1e-6", T2="1e6")]
        for case in cases:
            with self.subTest(**case):
                self.read(**case)

    def test_rejected_values(self):
        cases = [
            ("dt", "0"), ("dt", "-0.001"), ("dt", "abc"), ("dt", ""),
            ("dt", "nan"), ("dt", "inf"), ("dt", "1e400"),  # раніше проходили перевірку «> 0»
            ("T1", "0"), ("T2", "-1"), ("lim", "0"), ("lr", "0"), ("K", "nan"), ("SP", "inf"),
            ("hidden", "0"), ("hidden", "2.5"), ("hidden", str(PID4.MAX_HIDDEN + 1)),
            ("seed", "-1"), ("seed", str(2 ** 64)),  # раніше 2^64 валило створення НМ
            ("momentum", "-0.1"), ("momentum", "1"),  # раніше: при пуску помилка PyTorch, на паузі без перевірки
            ("time", "-1"), ("rt_tol", "-1"),
            ("Kp_min", "-1"), ("Kp_min", "15"),  # min < 0, min = max
            ("Kp_nn", "20"),  # стартовий поза межами
        ]
        for key, text in cases:
            with self.subTest(key=key, text=text):
                with self.assertRaises(ValueError) as cm:
                    self.read(**{key: text})
                self.assertTrue(str(cm.exception))  # є зрозуміле повідомлення

    def test_parse_float(self):
        self.assertEqual(PID4.parse_float(" 0,5 "), 0.5)
        for text in ("nan", "inf", "-inf", "x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                PID4.parse_float(text)


class NumericBoundaryTest(unittest.TestCase):

    def test_fixed_pid_output_never_exceeds_lim(self):
        for Kp, Ki, Kd in [(1e6, 1e6, 1e6), (0, 0, 0), (1e-9, 0, 0)]:
            pid = FixedPIDController(Kp, Ki, Kd, lim=5.0, dt=0.001)
            u = [pid.step(100.0, pv) for pv in np.linspace(0, 200, 500)]
            self.assertTrue(np.all(np.isfinite(u)))
            self.assertLessEqual(max(abs(x) for x in u), 5.0)

    def test_plant_is_stable_for_any_step(self):
        # неявна схема: стійка і при dt ≫ T, і при дуже малому dt
        for dt, T1, T2 in [(10.0, 1e-3, 1e-3), (1e-6, 0.2, 0.05), (0.01, 1e3, 1e3)]:
            e = Engine(2.0, T1, T2, dt)
            y = [e.compute(1.0) for _ in range(5000)]
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(max(y), 2.0 + 1e-9)  # вихід не перевищує K·u

    def test_nn_gains_stay_in_bounds_for_extreme_errors(self):
        from neural_pid import NeuralPIDController
        p = load_defaults()
        K_min, K_max = [p["Kp_min"], p["Ki_min"], p["Kd_min"]], [p["Kp_max"], p["Ki_max"], p["Kd_max"]]
        for SP, PV in [(1e6, -1e6), (0.0, 50.0), (100.0, 100.0), (-100.0, 1e3)]:
            ctrl = NeuralPIDController(p["Kp_nn"], p["Ki_nn"], p["Kd_nn"], 100.0, 0.001, K_min, K_max,
                                       5, 0.02, 0.0, 0)
            for _ in range(200):
                u = ctrl.step(SP, PV)
                g = ctrl.gains()
                self.assertTrue(np.isfinite(u) and np.all(np.isfinite(g)), (SP, PV))
                self.assertTrue(all(lo - 1e-9 <= x <= hi + 1e-9 for x, lo, hi in zip(g, K_min, K_max)), (SP, PV, g))


if __name__ == "__main__":
    unittest.main()
