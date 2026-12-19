# Обмін з COM-портом через PySerial
# Протокол: запит "SP,u" (уставка, керування; роздільник кома), відповідь "PV"; перевірка зв'язку: запит "?", відповідь "MOTOR,..."
# Рядки закінчуються обраним символом (LF, CRLF або CR); прийом розуміє будь-який з них
import math
import queue
import re
import sys
import threading
import time

import serial
import serial.tools.list_ports

PROBE_REQUEST = "?"
PROBE_PREFIX = "MOTOR"

# параметри драйвера порту (ключі як у .pid3_defaults)
DRIVER_DEFAULTS = {"bytesize": 8, "parity": "N", "stopbits": 1, "flow": "none",
                   "dtr": True, "rts": True, "newline": "LF", "write_timeout": 0.5}
PARITY_NAMES = {"N": "Немає", "E": "Парна (Even)", "O": "Непарна (Odd)", "M": "Mark (1)", "S": "Space (0)"}
FLOW_NAMES = {"none": "Немає", "rtscts": "RTS/CTS (апаратне)", "xonxoff": "XON/XOFF (програмне)",
              "dsrdtr": "DSR/DTR (апаратне)"}
NEWLINES = {"LF": "\n", "CRLF": "\r\n", "CR": "\r"}


def driver_settings(p=None):
    # параметри драйвера з базових значень, відсутні беруться типові
    s = dict(DRIVER_DEFAULTS)
    s.update({k: p[k] for k in DRIVER_DEFAULTS if p and k in p})
    s["bytesize"] = int(s["bytesize"])
    s["stopbits"] = float(s["stopbits"])
    s["stopbits"] = int(s["stopbits"]) if s["stopbits"].is_integer() else s["stopbits"]
    s["dtr"], s["rts"] = bool(s["dtr"]), bool(s["rts"])
    return s


def frame_text(s):
    # коротко: 8N1, RTS/CTS
    text = f"{s['bytesize']}{s['parity']}{s['stopbits']:g}"
    return text + (f", {s['flow'].upper()}" if s["flow"] != "none" else "")


def open_serial(port, baudrate, s, timeout, write_timeout="settings"):
    # відкриття порту з параметрами драйвера
    ser = serial.Serial()
    ser.port = os_port_name(port)
    ser.baudrate = int(baudrate)
    ser.bytesize = int(s["bytesize"])
    ser.parity = s["parity"]
    ser.stopbits = s["stopbits"]
    ser.xonxoff = s["flow"] == "xonxoff"
    ser.rtscts = s["flow"] == "rtscts"
    ser.dsrdtr = s["flow"] == "dsrdtr"
    ser.timeout = timeout
    ser.write_timeout = s["write_timeout"] if write_timeout == "settings" else write_timeout
    if not ser.rtscts:  # стан лінії, якою не керує потік
        ser.rts = s["rts"]
    if not ser.dsrdtr:
        ser.dtr = s["dtr"]
    ser.open()
    return ser


def os_port_name(name):
    # CNCA0 і подібні відкриваються як \\.\CNCA0
    if sys.platform == "win32" and not name.startswith("\\\\.\\") and not re.fullmatch(r"COM\d+", name, re.I):
        return "\\\\.\\" + name  # зроблено з ШІ
    return name


def _com_number(name):
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 10 ** 6


def _registry_ports():
    # порти з реєстру Windows (там є й com0com)
    if sys.platform != "win32":
        return {}
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM")
    except OSError:
        return {}
    ports = {}
    try:
        i = 0
        while True:
            try:
                device, port, _ = winreg.EnumValue(key, i)
            except OSError:
                break
            ports[str(port)] = str(device)
            i += 1
    finally:
        winreg.CloseKey(key)
    return ports


def _com0com_id(text):
    # кінець пари com0com: ("A", 0), ("B", 0)
    m = re.search(r"CNC([AB])(\d+)", text, re.IGNORECASE)
    if m:
        return m.group(1).upper(), int(m.group(2))
    m = re.search(r"\\Device\\com0com([12])(\d+)", text, re.IGNORECASE)
    if m:
        return ("A" if m.group(1) == "1" else "B"), int(m.group(2))
    return None


def scan_ports(check_busy=True, own=()):
    # сканування: pyserial + реєстр, пари com0com, зайнятість
    found = {}
    for p in serial.tools.list_ports.comports():
        found[p.device] = {"device": p.device, "description": p.description or "",
                           "id": _com0com_id(f"{p.hwid} {p.description}")}
    for port, device in _registry_ports().items():
        info = found.setdefault(port, {"device": port, "description": device, "id": None})
        info["id"] = info["id"] or _com0com_id(device)

    by_id = {info["id"]: port for port, info in found.items() if info["id"]}
    result = []
    for port in sorted(found, key=_com_number):
        info = found[port]
        cid = info.pop("id")
        info["com0com"] = cid is not None
        info["end"] = cid[0] if cid else None
        info["pair"] = by_id.get(("B" if cid[0] == "A" else "A", cid[1])) if cid else None
        if info["com0com"] and "com0com" not in info["description"].lower():
            info["description"] = "com0com"
        if not check_busy or port in own:
            info["busy"] = None
        else:
            try:
                serial.Serial(os_port_name(port), timeout=0).close()
                info["busy"] = False
            except (serial.SerialException, OSError, ValueError):
                info["busy"] = True
        result.append(info)
    return result


def describe_port(info):
    # підпис порту для списку
    text = info["device"]
    if info["com0com"]:
        text += " com0com" + (f", пара {info['pair']}" if info["pair"] else "")
    elif info["description"] and info["description"] != "n/a":
        desc = re.sub(r"\s*\(COM\d+\)\s*$", "", info["description"])
        text += f" {desc}"
    if info["busy"]:
        text += " (зайнятий)"
    return text


class SerialLink:
    OFF = "Відключено"
    OK = "Підключено"
    ERROR = "Помилка"
    TIMEOUT = "Тайм-аут"

    def __init__(self, settings=None):
        self.settings = driver_settings(settings)  # діють з наступного підключення
        self.ser = None
        self.rx = queue.Queue()
        self._stop = threading.Event()
        self._lost = threading.Event()  # порт зник
        self._thread = None
        self._lock = threading.Lock()
        self.status, self.message = self.OFF, ""
        self.bad_lines = 0
        self.timeouts = 0
        self._need_sync = False  # після тайм-ауту в черзі можуть бути запізнілі відповіді

        self.port_name = ""
        self.device_info = ""  # відповідь на "?"

    @staticmethod
    def list_ports():
        return [p["device"] for p in scan_ports(check_busy=False)]

    def scan(self):
        # власний порт не перевіряється
        own = (self.port_name,) if self.is_open() else ()  # зроблено з ШІ
        return scan_ports(own=own)

    def _set(self, status, message=""):
        with self._lock:
            self.status, self.message = status, message

    def get_status(self):
        with self._lock:
            return self.status, self.message

    def is_open(self):
        return self.ser is not None and self.ser.is_open and not self._lost.is_set()

    def connect(self, port, baudrate, probe=True):
        self.disconnect()
        try:
            self.ser = open_serial(port, baudrate, self.settings, timeout=0.1)
        except (serial.SerialException, ValueError, OSError) as exc:
            self.ser = None
            self._set(self.ERROR, f"не вдалося відкрити {port}: {exc}")
            return False

        self.port_name = port
        self.rx = queue.Queue()
        self.bad_lines = self.timeouts = 0
        self._need_sync = False
        self._stop.clear()
        self._lost.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        self._set(self.OK, self._port_text())
        if probe:
            self.probe()
        return True

    def autoconnect(self, baudrate, probe_timeout=0.7):
        # пошук двигуна по вільних портах
        self.disconnect()
        ports = [p for p in scan_ports() if not p["busy"]]
        ports.sort(key=lambda p: (p["end"] != "A", not p["com0com"]))
        if not ports:
            self._set(self.ERROR, "вільних COM-портів не знайдено")
            return None
        for p in ports:
            self._set(self.OFF, f"пошук: {p['device']}")
            if not self.connect(p["device"], baudrate, probe=False):
                continue
            if self.probe(probe_timeout):
                return p["device"]
            self.disconnect()
        self._set(self.ERROR, "двигун не знайдено")
        return None

    def _port_text(self):
        dev = f"; двигун: {self.device_info}" if self.device_info else ""
        return f"{self.port_name}, {self.ser.baudrate} бод, {frame_text(self.settings)}{dev}"

    def _send(self, text):
        self.ser.write((text + NEWLINES[self.settings["newline"]]).encode("ascii"))

    def probe(self, timeout=1.0):
        # перевірка зв'язку
        port = self.port_name
        self.device_info = ""
        while not self.rx.empty():
            self.rx.get_nowait()
        try:
            self._send(PROBE_REQUEST)
        except (serial.SerialException, OSError) as exc:
            self._set(self.ERROR, f"помилка запису: {exc}")
            return False
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                line = self.rx.get(timeout=left)
            except queue.Empty:
                break
            if line.startswith(PROBE_PREFIX):
                self.device_info = line.split(",", 1)[1].strip() if "," in line else line
                self._set(self.OK, self._port_text())
                return True
        self._set(self.TIMEOUT, f"{port}: двигун не відповідає")
        return False

    def disconnect(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.ser is not None:
            try:
                self.ser.close()
            except (serial.SerialException, OSError):
                pass
            self.ser = None
        if self.get_status()[0] != self.ERROR:
            self._set(self.OFF)

    def _reader(self):
        # фоновий потік читання рядків
        buf = b""
        while not self._stop.is_set():
            try:
                data = self.ser.read(self.ser.in_waiting or 1)
            except (serial.SerialException, OSError, TypeError, AttributeError) as exc:
                self._lost.set()
                self._set(self.ERROR, f"зв'язок втрачено: {exc}")
                return
            if not data:
                continue
            buf += data.replace(b"\r", b"\n")  # будь-який кінець рядка; зроблено з ШІ
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if line:  # CRLF дає порожній рядок
                    self.rx.put(line.decode("ascii", errors="replace"))

    def _send_barrier(self):
        # запит "?" як бар'єр: двигун відповідає по черзі, тож усе до "MOTOR,..." запізніле
        try:
            self._send(PROBE_REQUEST)
        except (serial.SerialException, OSError) as exc:
            self._set(self.ERROR, f"помилка запису: {exc}")
            raise ConnectionError(str(exc))
        self._need_sync = True

    def _get_line(self, deadline):
        # наступний рядок до deadline; None: тайм-аут
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        try:
            return self.rx.get(timeout=left)
        except queue.Empty:
            return None

    def _sync(self, timeout):
        # відкидає запізнілі відповіді до відповіді на "?"
        deadline = time.monotonic() + timeout
        while True:
            line = self._get_line(deadline)
            if line is None:
                return False
            if line.startswith(PROBE_PREFIX):
                self._need_sync = False
                return True

    def _timeout(self, timeout, what):
        if self._lost.is_set():
            raise ConnectionError(self.get_status()[1])
        self.timeouts += 1
        self._set(self.TIMEOUT, f"{what} {timeout:g} с (усього {self.timeouts})")

    def exchange(self, setpoint, control, timeout):
        # надсилає "SP,u", чекає PV; None: тайм-аут або некоректні дані
        if not self.is_open():
            raise ConnectionError(self.get_status()[1] if self._lost.is_set() else "порт не відкрито")

        if self._need_sync and not self._sync(timeout):
            # двигун досі мовчить: запит не надсилається, бар'єр ще раз
            self._timeout(timeout, "немає відповіді")
            self._send_barrier()
            return None

        while not self.rx.empty():  # старі відповіді відкидаються; зроблено з ШІ
            self.rx.get_nowait()

        try:
            self._send(f"{setpoint:.4f},{control:.4f}")
        except (serial.SerialException, OSError) as exc:
            self._set(self.ERROR, f"помилка запису: {exc}")
            raise ConnectionError(str(exc))

        deadline = time.monotonic() + timeout
        line = self._get_line(deadline)
        while line is not None and line.startswith(PROBE_PREFIX):
            line = self._get_line(deadline)  # зайва відповідь на повторний "?"
        if line is None:
            self._timeout(timeout, "немає відповіді")
            if self.device_info:  # бар'єр лише для двигуна, що відповідає на "?"
                self._send_barrier()
            return None

        try:
            value = float(line)
            if not math.isfinite(value):  # зроблено з ШІ
                raise ValueError
        except ValueError:
            self.bad_lines += 1
            self._set(self.ERROR, f"некоректні дані: {line[:30]!r} (усього {self.bad_lines})")
            return None

        self._set(self.OK, self._port_text())
        return value
