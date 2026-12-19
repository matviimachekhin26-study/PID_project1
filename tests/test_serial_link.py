# ASCII-протокол і поведінка SerialLink: нормальний обмін, некоректні дані, мовчання, обрив. Написано з допомогою ШІ.
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import serial_link
from serial_link import SerialLink, driver_settings
from fake_serial import FakeSerial


class SerialLinkTest(unittest.TestCase):

    def setUp(self):
        FakeSerial.instances.clear()
        self.patch = mock.patch.object(serial_link, "open_serial", FakeSerial)
        self.patch.start()
        self.link = SerialLink(driver_settings())
        self.assertTrue(self.link.connect("FAKE1", 115200))
        self.port = FakeSerial.instances[-1]

    def tearDown(self):
        self.link.disconnect()
        self.patch.stop()

    def test_probe_reads_device_info(self):
        self.assertEqual(self.link.device_info, "fake")
        self.assertEqual(self.link.get_status()[0], SerialLink.OK)
        self.assertEqual(self.port.written[0], "?")

    def test_exchange_sends_sp_u_and_returns_pv(self):
        pv = self.link.exchange(100.0, 5.0, 0.5)
        self.assertEqual(self.port.written[-1], "100.0000,5.0000")  # формат запиту протоколу
        self.assertIsInstance(pv, float)
        self.assertGreater(pv, 0.0)
        self.assertEqual(self.link.get_status()[0], SerialLink.OK)

    def test_bad_reply_is_rejected(self):
        self.port.behaviour = "bad"
        self.assertIsNone(self.link.exchange(100.0, 5.0, 0.5))
        status, message = self.link.get_status()
        self.assertEqual(status, SerialLink.ERROR)
        self.assertIn("некоректні дані", message)

    def test_nonfinite_reply_is_rejected(self):
        self.port.behaviour = "nan"
        self.assertIsNone(self.link.exchange(100.0, 5.0, 0.5))
        self.assertEqual(self.link.get_status()[0], SerialLink.ERROR)

    def test_silent_motor_gives_timeout_then_recovers(self):
        self.port.behaviour = "silent"
        self.assertIsNone(self.link.exchange(100.0, 5.0, 0.1))
        self.assertEqual(self.link.get_status()[0], SerialLink.TIMEOUT)
        self.port.behaviour = "ok"  # двигун знову відповідає: після бар'єра "?" обмін відновлюється
        pv = None
        for _ in range(3):
            pv = self.link.exchange(100.0, 5.0, 0.5)
            if pv is not None:
                break
        self.assertIsNotNone(pv)
        self.assertEqual(self.link.get_status()[0], SerialLink.OK)

    def test_link_break_raises_connection_error(self):
        self.assertIsNotNone(self.link.exchange(100.0, 5.0, 0.5))
        self.port.break_link()
        with self.assertRaises(ConnectionError):
            for _ in range(3):  # потік читання помічає обрив протягом одного читання
                self.link.exchange(100.0, 5.0, 0.2)
        self.assertEqual(self.link.get_status()[0], SerialLink.ERROR)
        deadline = time.monotonic() + 1.0  # потік читання позначає порт втраченим трохи пізніше за запис
        while self.link.is_open() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.link.is_open())


if __name__ == "__main__":
    unittest.main()
