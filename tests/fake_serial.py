# Імітація COM-порту з двигуном для тестів без обладнання. Написано з допомогою ШІ.
# Підміняє serial_link.open_serial: SerialLink працює з нею як зі справжнім портом (потік читання, тайм-аути).
import threading

import serial

from plant_emulator import Engine


class FakeSerial:
    # behaviour: "ok" — відповідає PV; "silent" — мовчить; "bad" — некоректні дані; "nan" — "nan"
    instances = []

    def __init__(self, port, baudrate, settings, timeout, write_timeout="settings", K=1.0, T1=0.2, T2=0.05,
                 dt=0.01):
        self.port, self.baudrate, self.timeout = port, int(baudrate), timeout
        self.settings = settings
        self.is_open = True
        self.behaviour = "ok"
        self.broken = False
        self.engine = Engine(K, T1, T2, dt)
        self.written = []  # рядки від програми
        self._rx = bytearray()
        self._cv = threading.Condition()
        FakeSerial.instances.append(self)

    # як pyserial
    @property
    def in_waiting(self):
        with self._cv:
            return len(self._rx)

    def read(self, n=1):
        with self._cv:
            if self.broken:
                raise serial.SerialException("пристрій від'єднано (тест)")
            if not self._rx:
                self._cv.wait(self.timeout)
            if self.broken:
                raise serial.SerialException("пристрій від'єднано (тест)")
            data = bytes(self._rx[:n])
            del self._rx[:n]
            return data

    def write(self, data):
        if self.broken:
            raise serial.SerialException("пристрій від'єднано (тест)")
        for line in data.decode("ascii").replace("\r", "\n").split("\n"):
            if line:
                self.written.append(line)
                self._answer(line)
        return len(data)

    def close(self):
        self.is_open = False
        with self._cv:
            self._cv.notify_all()

    # керування з тесту
    def break_link(self):
        # обрив: USB-перехідник витягли
        with self._cv:
            self.broken = True
            self._cv.notify_all()

    def _reply(self, text):
        with self._cv:
            self._rx += (text + "\n").encode("ascii")
            self._cv.notify_all()

    def _answer(self, line):
        if line == "?":
            if self.behaviour != "silent":
                self._reply("MOTOR,fake")
            return
        u = float(line.split(",")[-1])
        pv = self.engine.compute(u)
        if self.behaviour == "ok":
            self._reply(f"{pv:.6f}")
        elif self.behaviour == "bad":
            self._reply("#ERR")
        elif self.behaviour == "nan":
            self._reply("nan")
