# Обрив і втрата COM-зв'язку посеред роботи циклу керування. Написано з допомогою ШІ.
# Без обладнання: імітація порту (fake_serial.py). Із com0com: задайте PID_TEST_PORT і PID_TEST_MOTOR_PORT
# (два кінці вільної пари, напр. CNCA1 і CNCB1) — тоді запускається справжній com_motor.py і зупиняється.
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import serial_link
from serial_link import SerialLink, driver_settings
from control_loop import ControlLoop
from pid_models import load_defaults
from fake_serial import FakeSerial


def wait_for(cond, timeout):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    return cond()


class LinkBreakTest(unittest.TestCase):

    def setUp(self):
        FakeSerial.instances.clear()
        self.patch = mock.patch.object(serial_link, "open_serial", FakeSerial)
        self.patch.start()
        self.link = SerialLink(driver_settings())
        self.assertTrue(self.link.connect("FAKE1", 115200))
        self.port = FakeSerial.instances[-1]
        self.p = load_defaults()
        self.p.update(time=0.0, timeout=0.1, realtime=False)

    def tearDown(self):
        self.link.disconnect()
        self.patch.stop()

    def start_loop(self, kind="fixed", **kw):
        self.p.update(kw)
        loop = ControlLoop(self.p, "real", kind, self.link)
        loop.start()
        self.assertTrue(wait_for(lambda: loop.steps >= 20, 5.0), "цикл не почав обмін")
        return loop

    def test_break_stops_loop_with_message_and_keeps_data(self):
        loop = self.start_loop()
        steps_before = loop.steps
        self.port.break_link()
        loop.join(3.0)
        self.assertFalse(loop.is_alive())
        self.assertIsNotNone(loop.error)
        self.assertIn("Зв'язок втрачено", loop.error)
        self.assertFalse(loop.finished)
        self.assertGreaterEqual(loop.steps, steps_before)  # дані до обриву лишилися
        self.assertGreater(len(loop.data.t), 0)

    def test_silent_motor_in_strict_mode_is_an_error(self):
        loop = self.start_loop(realtime=True, rt_tol=100.0)
        self.port.behaviour = "silent"
        loop.join(3.0)
        self.assertFalse(loop.is_alive())
        self.assertIn("Немає відповіді об'єкта", loop.error)

    def test_silent_motor_without_sync_waits_and_recovers(self):
        loop = self.start_loop(realtime=False)
        self.port.behaviour = "silent"
        self.assertTrue(wait_for(lambda: self.link.get_status()[0] == SerialLink.TIMEOUT, 2.0))
        frozen = loop.steps
        time.sleep(0.3)
        self.assertEqual(loop.steps, frozen)  # без відповіді кроки ПІД не рахуються, а не вигадуються
        self.assertTrue(loop.is_alive())
        self.port.behaviour = "ok"
        self.assertTrue(wait_for(lambda: loop.steps > frozen + 10, 3.0), "обмін не відновився")
        self.assertEqual(self.link.get_status()[0], SerialLink.OK)
        loop.stop()
        loop.join(2.0)
        self.assertIsNone(loop.error)

    def test_stop_sends_zero_control(self):
        loop = self.start_loop()
        loop.stop()
        loop.join(2.0)
        self.assertEqual(self.port.written[-1].split(",")[-1], "0.0000")  # двигун не лишається з останнім u


@unittest.skipUnless(os.environ.get("PID_TEST_PORT") and os.environ.get("PID_TEST_MOTOR_PORT"),
                     "потрібна вільна пара com0com: PID_TEST_PORT і PID_TEST_MOTOR_PORT")
class Com0comBreakTest(unittest.TestCase):
    # справжній двигун-емулятор у сусідньому процесі; «обрив» — процес двигуна зупиняється

    def test_motor_process_killed(self):
        motor = subprocess.Popen([sys.executable, os.path.join(ROOT, "com_motor.py"),
                                  "--port", os.environ["PID_TEST_MOTOR_PORT"]],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        link = SerialLink(driver_settings())
        try:
            self.assertTrue(wait_for(lambda: link.connect(os.environ["PID_TEST_PORT"], 115200)
                                     and link.device_info != "", 10.0), "двигун не відповів")
            p = load_defaults()
            p.update(time=0.0, timeout=0.2, realtime=True, rt_tol=100.0)
            loop = ControlLoop(p, "real", "fixed", link)
            loop.start()
            self.assertTrue(wait_for(lambda: loop.steps >= 50, 5.0))
            motor.kill()
            loop.join(5.0)
            self.assertFalse(loop.is_alive())
            self.assertIn("Немає відповіді об'єкта", loop.error)
        finally:
            motor.kill()
            link.disconnect()


if __name__ == "__main__":
    unittest.main()
