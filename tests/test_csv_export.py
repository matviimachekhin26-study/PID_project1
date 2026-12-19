# Запис CSV, читання назад, показники порівняння, SVG і ліміт історії. Написано з допомогою ШІ.
import csv
import json
import math
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import compare_csv
from control_loop import CHANNELS
from csv_logger import COLUMNS, RunRecord, read_csv
from pid_models import load_defaults


def first_order_rows(tau=0.5, sp=100.0, n=500, dt=0.01):
    # відгук 1-го порядку: наростання 10–90 % = τ·ln 9, встановлення ±2 % = τ·ln 50
    rows = []
    for i in range(1, n + 1):
        t = i * dt
        pv = sp * (1 - math.exp(-t / tau))
        rows.append((t, sp, [pv, pv], [1.0, 2.0], [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], 0.0005, [1.0, 1.0]))
    return rows


class RecordSvgTest(unittest.TestCase):
    # SVG усього запуску: з історії в пам'яті, ті самі числа, що в CSV, без проріджування, ширина за тривалістю

    def test_svg_has_every_point_and_scale(self):
        rec = RunRecord("sim", CHANNELS["compare"], load_defaults())
        rows = first_order_rows(n=3000)
        rows = [(t, sp, [pv + 3 * math.sin(i), pv], us, g, a, m)  # дрібні коливання: проріджування їх би злило
                for i, (t, sp, (pv, _), us, g, a, m) in enumerate(rows)]
        rec.add(rows)
        items = compare_csv.record_series(rec, "run")
        with tempfile.TemporaryDirectory() as tmp:
            rec.save_csv(os.path.join(tmp, "x.csv"))
            from_csv = compare_csv.series([os.path.join(tmp, "x.csv")], None)
            full, thin = os.path.join(tmp, "full.svg"), os.path.join(tmp, "thin.svg")
            compare_csv.plot(items, full, every_point=True)
            compare_csv.plot(items, thin)
            sizes = os.path.getsize(full), os.path.getsize(thin)
            with open(full, encoding="utf-8") as f:
                svg = f.read()
            # 30 с запуску → 30 / SVG_SECONDS_PER_INCH дюймів графіка + поля; у SVG ширина в пунктах (72 на дюйм)
            long_rec = RunRecord("sim", CHANNELS["fixed"], load_defaults())
            long_rec.add([(i * 1.0, 1.0, [1.0], [1.0], [(1.0, 1.0, 1.0)], 0.0, [0.0]) for i in range(1801)])  # 30 хв
            wide = os.path.join(tmp, "wide.svg")
            compare_csv.plot(compare_csv.record_series(long_rec, "x"), wide, every_point=True)
            with open(wide, encoding="utf-8") as f:
                wide_svg = f.read(2000)
        self.assertTrue(svg.lstrip().startswith("<?xml"))
        width_pt = float(re.search(r'<svg[^>]*width="([\d.]+)pt"', wide_svg).group(1))
        expected_in = 1800 / compare_csv.SVG_SECONDS_PER_INCH + compare_csv.SVG_EXTRA_IN
        self.assertAlmostEqual(width_pt / 72, expected_in, delta=0.5)
        self.assertEqual([(n.split(": ")[1], k) for n, k, _ in items],
                         [("ПІД з НМ", "nn"), ("Фіксований ПІД", "fixed")])
        for (_, _, a), (_, _, b) in zip(items, from_csv):  # як у CSV (там 6 значущих цифр)
            for key in ("t_s", "sp", "pv", "error", "u", "kp", "ki", "kd", "mse"):
                self.assertTrue(np.allclose(a[key], b[key], rtol=1e-5, atol=1e-6), key)
        self.assertGreater(sizes[0], 2 * sizes[1])  # без проріджування файл помітно більший


class RunRecordTest(unittest.TestCase):

    def test_history_limit_keeps_last_hours(self):
        # ліміт історії: найстаріші точки відкидаються, решта — без змін
        import csv_logger
        self.assertEqual(csv_logger.HISTORY_S, 6 * 3600)
        rec = RunRecord("sim", CHANNELS["compare"], load_defaults(), history_s=1.0)  # 1 с замість 6 год
        rows = first_order_rows(n=500)  # 5 с по 10 мс
        for i in range(0, 500, 3):  # порціями, як із процесу керування
            rec.add(rows[i:i + 3])
        self.assertAlmostEqual(rec.rows[-1][0], 5.0)
        self.assertAlmostEqual(rec.rows[0][0], 4.0)  # рівно останні 1 с
        self.assertEqual(rec.dropped + len(rec.rows), 500)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.csv")
            self.assertEqual(rec.save_csv(path), len(rec.rows) * 2)
            rec.save_json(os.path.join(tmp, "x.json"))
            with open(os.path.join(tmp, "x.json"), encoding="utf-8") as f:
                meta = json.load(f)
            data = read_csv(path)
        self.assertAlmostEqual(data["nn"]["t_s"][0], 4.0)
        self.assertEqual((meta["dropped_points"], meta["history_limit_s"]), (rec.dropped, 1.0))
        self.assertAlmostEqual(meta["t_start_s"], 4.0)

    def test_columns_rows_and_roundtrip(self):
        rec = RunRecord("sim", CHANNELS["compare"], load_defaults())
        rec.add(first_order_rows(n=10))
        rec.change(0.05, {"SP": 50.0})
        rec.finish(True, None)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "x.csv")  # теку створює сам
            self.assertEqual(rec.save_csv(path), 20)
            rec.save_json(os.path.join(tmp, "x.json"))  # окремо, куди завгодно
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            with open(os.path.join(tmp, "x.json"), encoding="utf-8") as f:
                meta = json.load(f)
            data = read_csv(path)
        self.assertEqual(rows[0], COLUMNS)
        self.assertEqual(len(rows), 1 + 10 * 2)  # «Порівняння»: два рядки на момент
        nn, fixed = rows[1], rows[2]
        self.assertEqual((nn[2], fixed[2]), ("nn", "fixed"))
        self.assertEqual((nn[7], fixed[7]), ("1", "4"))  # Kp свого регулятора
        self.assertEqual(nn[-1], "0.5")  # час НМ, мс
        self.assertEqual(fixed[-1], "")  # у фіксованого немає НМ
        self.assertEqual(meta["points"], 10)
        self.assertAlmostEqual(meta["t_end_s"], 0.1)
        self.assertEqual(meta["changes"], [{"t_s": 0.05, "values": {"SP": 50.0}}])
        self.assertTrue(meta["stopped_by_time"])
        self.assertEqual(meta["mode"], "sim")
        self.assertEqual(meta["params"]["SP"], 100.0)
        self.assertEqual(len(data["nn"]["t_s"]), 10)
        self.assertAlmostEqual(data["fixed"]["error"][0], 100 - data["fixed"]["pv"][0], places=3)

    def test_json_while_running_and_default_name(self):
        rec = RunRecord("real", CHANNELS["nn"], load_defaults(), {"name": "COM5", "baudrate": 115200})
        rec.add(first_order_rows(n=3))
        self.assertRegex(rec.default_name(), r"^\d{8}_\d{6}_real_nn$")
        with tempfile.TemporaryDirectory() as tmp:
            rec.save_json(os.path.join(tmp, "p.json"))
            with open(os.path.join(tmp, "p.json"), encoding="utf-8") as f:
                meta = json.load(f)
        self.assertIsNone(meta["finished"])  # збережено на паузі: запуск ще триває
        self.assertEqual(meta["port"]["name"], "COM5")


class CompareTest(unittest.TestCase):

    def test_step_metrics_on_first_order_response(self):
        tau = 0.5
        t = np.arange(1, 501) * 0.01
        pv = 100 * (1 - np.exp(-t / tau))
        m = compare_csv.step_metrics(t, np.full_like(t, 100.0), pv)
        self.assertAlmostEqual(m["overshoot_pct"], 0.0)
        self.assertAlmostEqual(m["rise_s"], tau * math.log(9), delta=0.02)
        self.assertAlmostEqual(m["settling_s"], tau * math.log(50), delta=0.02)

    def test_metrics_use_initial_value_and_first_step_only(self):
        t = np.arange(0, 400) * 0.01
        pv = np.where(t < 2, 50 + 50 * (1 - np.exp(-t / 0.2)), 80.0)  # старт з 50, потім SP змінюється
        sp = np.where(t < 2, 100.0, 80.0)
        m = compare_csv.step_metrics(t, sp, pv)
        self.assertAlmostEqual(m["rise_s"], 0.2 * math.log(9), delta=0.02)

    def test_png_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.csv")
            rec = RunRecord("sim", CHANNELS["compare"], load_defaults())
            rec.add(first_order_rows())
            rec.save_csv(path)
            out = os.path.join(tmp, "cmp.png")
            items = compare_csv.series([path], ["A"])
            compare_csv.plot(items, out)
            with open(out, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            table = compare_csv.metrics_table(items, md=True)
        self.assertIn("| A: ПІД з НМ | sim |", table)
        self.assertIn("A: Фіксований ПІД", table)


if __name__ == "__main__":
    unittest.main()
