# Кнопки вікна «Збереження і порівняння» (CSV, JSON, SVG, порівняння CSV) і «Скинути моделювання» у справжньому вікні. Написано з допомогою ШІ.
import csv
import json
import math
import os
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import PID4
from control_loop import CHANNELS
from csv_logger import RunRecord
from pid_models import load_defaults


class SaveButtonsTest(unittest.TestCase):

    def setUp(self):
        self.app = PID4.App(load_defaults())
        self.app.withdraw()
        self.app.kind_var.set("Фіксований ПІД")  # без PyTorch: процес стартує швидко
        self.app.realtime_var.set(False)  # перевіряються кнопки, а не встигання за часом
        self.app._kind_changed()
        self.app.open_files_window()  # кнопки CSV, JSON і SVG — у вікні «Збереження і порівняння»
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.app.on_close()
        self.tmp.cleanup()

    def pump(self, seconds):
        # події вікна, як у mainloop
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.update()
            time.sleep(0.01)

    def enabled(self):
        return tuple(str(b["state"]) == tk.NORMAL for b in (self.app.csv_btn, self.app.json_btn, self.app.svg_btn))

    def save(self, method, name):
        path = os.path.join(self.tmp.name, name)
        with mock.patch.object(PID4.filedialog, "asksaveasfilename", return_value=path) as ask:
            method()
        return path, ask.call_args.kwargs["initialfile"]

    def test_buttons_follow_state_and_save_whole_run(self):
        self.pump(0.3)
        self.assertEqual(self.enabled(), (False, False, False))  # ще нічого не запускали
        self.assertEqual(self.app.run_label["text"], "Запуску на екрані немає")
        self.app.start()
        self.pump(1.5)
        self.assertEqual(self.app.state, "running")
        self.assertEqual(self.enabled(), (False, False, False))  # під час роботи — ні
        self.assertIn("іде", self.app.run_label["text"])

        self.app.pause()
        self.pump(0.3)
        self.assertEqual(self.enabled(), (True, True, True))
        self.assertRegex(self.app.run_label["text"], r"^\d{8}_\d{6}_sim_fixed: \d+ точок, пауза$")
        self.app.files_win.destroy()  # закрите вікно не заважає оновленню головного
        self.pump(0.3)
        self.app.open_files_window()
        self.assertEqual(self.enabled(), (True, True, True))  # знову відкрите — одразу в актуальному стані
        path, initial = self.save(self.app.save_csv, "pause.csv")
        self.assertRegex(initial, r"^\d{8}_\d{6}_sim_fixed\.csv$")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 50)
        self.assertAlmostEqual(float(rows[0]["t_s"]), 0.01, places=6)

        self.app.start()  # продовжити
        self.pump(0.5)
        self.app.stop()
        self.pump(0.3)
        self.assertEqual(self.enabled(), (True, True, True))
        path, _ = self.save(self.app.save_json, "stop.json")
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["mode"], "sim")
        self.assertEqual(meta["points"], len(self.app.loop.record.rows))
        self.assertGreater(meta["points"], len(rows))  # після продовження точок більше
        self.assertIn("JSON: stop.json", self.app.info_var.get())
        path, initial = self.save(self.app.save_svg, "stop.svg")
        self.assertRegex(initial, r"^\d{8}_\d{6}_sim_fixed\.svg$")
        with open(path, "rb") as f:
            pdf = f.read()
        self.assertTrue(pdf.lstrip().startswith(b"<?xml"))
        self.assertIn("SVG: stop.svg", self.app.info_var.get())

        self.app.kind_var.set("Порівняння")  # інший регулятор: графік очищено
        self.app._kind_changed()
        self.pump(0.3)
        self.assertEqual(self.enabled(), (False, False, False))


class CompareButtonTest(unittest.TestCase):

    def setUp(self):
        self.app = PID4.App(load_defaults())
        self.app.withdraw()
        self.tmp = tempfile.TemporaryDirectory()
        rec = RunRecord("sim", CHANNELS["compare"], load_defaults())
        rec.add([(i * 0.01, 100.0, [100 * (1 - math.exp(-i / 50))] * 2, [1.0, 1.0], [(1, 2, 3)] * 2, 0.0, [1.0, 1.0])
                 for i in range(1, 300)])
        self.a, self.b = os.path.join(self.tmp.name, "a.csv"), os.path.join(self.tmp.name, "b.csv")
        rec.save_csv(self.a)
        rec.save_csv(self.b)

    def tearDown(self):
        self.app.on_close()
        self.tmp.cleanup()

    def test_two_csv_to_svg(self):
        out = os.path.join(self.tmp.name, "cmp.svg")
        with mock.patch.object(PID4.filedialog, "askopenfilename", side_effect=[self.a, self.b]) as ask_open, \
                mock.patch.object(PID4.filedialog, "asksaveasfilename", return_value=out) as ask_save, \
                mock.patch.object(PID4.messagebox, "askyesno", return_value=False) as yesno:
            self.app.compare_csv_files()
        self.assertEqual(ask_open.call_count, 2)  # два файли по черзі
        self.assertEqual(ask_save.call_args.kwargs["initialfile"], "compare_a_vs_b.svg")
        with open(out, "rb") as f:
            self.assertTrue(f.read(100).lstrip().startswith(b"<?xml"))
        text = yesno.call_args.args[1]
        self.assertIn("a: ПІД з НМ", text)
        self.assertIn("b: Фіксований ПІД", text)
        self.assertIn("Порівняння: cmp.svg", self.app.info_var.get())

    def test_cancel_and_wrong_file(self):
        with mock.patch.object(PID4.filedialog, "askopenfilename", side_effect=[self.a, ""]), \
                mock.patch.object(PID4.filedialog, "asksaveasfilename") as ask_save:
            self.app.compare_csv_files()  # скасовано на другому файлі
        ask_save.assert_not_called()

        wrong = os.path.join(self.tmp.name, "wrong.csv")
        with open(wrong, "w", encoding="utf-8") as f:
            f.write("x,y\n1,2\n")
        with mock.patch.object(PID4.filedialog, "askopenfilename", side_effect=[self.a, wrong]), \
                mock.patch.object(PID4.filedialog, "asksaveasfilename",
                                  return_value=os.path.join(self.tmp.name, "c.svg")), \
                mock.patch.object(PID4.messagebox, "showerror") as err:
            self.app.compare_csv_files()
        self.assertIn("не CSV запуску", err.call_args.args[1])
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "c.svg")))


class ResetSimTest(unittest.TestCase):
    # кнопка «Скинути моделювання»

    def setUp(self):
        self.app = PID4.App(load_defaults())
        self.app.withdraw()
        self.d = self.app.defaults

    def tearDown(self):
        self.app.on_close()

    def button_on(self):
        self.app._update_reset_buttons()  # те саме робить таймер вікна кожні 100 мс
        return str(self.app.sim_reset_btn["state"]) == tk.NORMAL

    def test_reset_when_stopped(self):
        self.assertFalse(self.button_on())  # усе типове — скидати нічого
        for key, text in [("K", "2,5"), ("T1", "abc"), ("dt", "0.01"), ("SP", "50"), ("time", "3"), ("rt_tol", "7")]:
            self.app.vars[key].set(text)
        self.app.realtime_var.set(not self.d["realtime"])
        self.app.vars["lr"].set("0.5")  # поле НМ не чіпається
        self.assertTrue(self.button_on())
        self.app.reset_sim()
        for key in PID4.SIM_KEYS:
            self.assertEqual(self.app.vars[key].get(), PID4.fmt(key, self.d[key]))
        self.assertEqual(self.app.realtime_var.get(), bool(self.d["realtime"]))
        self.assertEqual(self.app.vars["lr"].get(), "0.5")
        self.assertFalse(self.button_on())

    def test_pause_keeps_dt_and_realtime(self):
        self.app.vars["dt"].set("0.01")
        self.app.realtime_var.set(not self.d["realtime"])
        self.app.vars["SP"].set("50")
        self.app._set_state("paused")  # як після «Пауза»: dt і синхронізація вже діють у запуску
        self.assertTrue(self.button_on())
        self.app.reset_sim()
        self.assertEqual(self.app.vars["SP"].get(), PID4.fmt("SP", self.d["SP"]))
        self.assertEqual(self.app.vars["dt"].get(), "0.01")
        self.assertEqual(self.app.realtime_var.get(), not self.d["realtime"])
        self.assertFalse(self.button_on())
        self.app._set_state("running")
        self.app.vars["SP"].set("50")
        self.assertFalse(self.button_on())  # під час роботи — ні
        self.app._set_state("stopped")


if __name__ == "__main__":
    unittest.main()
