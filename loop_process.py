# Цикл керування в окремому процесі: графіки у вікні його не гальмують.
# Моделювання і COM-порт: на час роботи порт відкриває процес керування, а вікно його звільняє
import multiprocessing as mp
import time

from control_loop import ControlLoop, DataBuffer, CHANNELS, buffer_size
from serial_link import SerialLink
from csv_logger import RunRecord

SEND_PERIOD = 0.02  # як часто процес керування надсилає нові точки і статус порту, с
REPLY_TIMEOUT = 5.0  # скільки чекати відповіді на команду, с


def _child_main(conn, p, mode, kind, port):
    # точка входу процесу керування; зроблено з ШІ
    link = None
    try:
        if mode == "real":  # порт відкривається тут з тими самими налаштуваннями; зроблено з ШІ
            link = SerialLink(port["settings"])
            link.device_info = port["device_info"]
            if not link.connect(port["name"], port["baudrate"], probe=False):
                conn.send(("done", False, f"Зв'язок втрачено: {link.get_status()[1]}", None))
                return
        loop = ControlLoop(p, mode, kind, link)
    except Exception as exc:
        if link is not None:
            link.disconnect()
        conn.send(("done", False, f"Помилка: {exc}", None))
        return
    loop.data.new = []  # складати нові точки для вікна
    loop.start()
    last_status = None

    def flush():
        nonlocal last_status
        rows = loop.data.take_new()
        if rows:  # з поточним модельним часом: вікно бачить, наскільки графік відстає
            conn.send(("data", rows, loop.steps * loop.dt))
        if link is not None and link.get_status() != last_status:
            last_status = link.get_status()
            conn.send(("status", *last_status))

    while loop.is_alive():
        while conn.poll():
            cmd, *args = conn.recv()
            if cmd == "stop":
                loop.stop()
            elif cmd == "pause":
                loop.pause()
                loop.idle.wait(1.0)  # цикл справді став на паузу
                flush()  # усі точки до паузи
                conn.send(("paused", loop.nn_gains(), loop.steps * loop.dt))  # з моментом паузи
            elif cmd == "resume":
                loop.resume()
            elif cmd == "apply":
                loop.apply(*args)
                conn.send(("applied", loop.nn_gains(), loop.t_end))
        flush()
        time.sleep(SEND_PERIOD)
    flush()
    if link is not None:
        link.disconnect()  # порт вільний до того, як вікно дізнається про кінець
    conn.send(("done", loop.finished, loop.error, loop.t_end))


class LoopProcess:
    # у процесі вікна замість ControlLoop: ті самі методи, а рахунок і обмін у дочірньому процесі

    def __init__(self, p, mode, kind, port=None):
        # port: {"name", "baudrate", "settings", "device_info"} для реального об'єкта
        self.mode, self.kind = mode, kind
        self.port = port
        self.names = [name for name, _ in CHANNELS[kind]]
        self.record = RunRecord(mode, CHANNELS[kind], p, port)  # уся історія для CSV і JSON; зроблено з ШІ
        self._p = dict(p)  # параметри, що діють зараз: з ними порівнюються зміни на паузі
        self._pause_t = 0.0  # модельний час останньої паузи
        _, maxlen = buffer_size(p, p["dt"] if mode == "sim" else p["dt_real"])
        self.data = DataBuffer(len(self.names), maxlen)  # копія даних для графіків
        self.t_end = p.get("time") if isinstance(p.get("time"), float) and p["time"] > 0 else None
        self.finished = False
        self.error = None
        # статус порту, поки ним користується процес керування
        self.link_status = (SerialLink.OK, f"{port['name']}: обмін у процесі керування") if port else None
        self._done = False
        self._gains = None
        self._paused = False
        self._t_now = None  # модельний час процесу керування з останнього повідомлення
        self._t_now_at = 0.0  # коли воно прийшло
        # канал зв'язку і дочірній процес; зроблено з ШІ
        self._conn, child_conn = mp.Pipe()
        self._proc = mp.Process(target=_child_main, args=(child_conn, dict(p), mode, kind, port), daemon=True)

    def start(self):
        self._proc.start()  # зроблено з ШІ

    def holds_port(self):
        # порт зараз у процесі керування
        return self.port is not None and not self._done

    def take_port(self):
        # параметри порту для повторного підключення вікна, один раз після завершення
        port, self.port = (self.port, None) if self._done else (None, self.port)
        return port

    def _handle(self, msg):
        kind = msg[0]
        if kind == "data":
            for row in msg[1]:
                self.data.add(*row)
            self.record.add(msg[1])
            self._t_now, self._t_now_at = msg[2], time.perf_counter()
        elif kind == "status":
            self.link_status = (msg[1], msg[2])
        elif kind == "done":
            _, self.finished, self.error, t_end = msg
            self.t_end = t_end if t_end is not None else self.t_end
            self._done = True
            self.record.finish(self.finished, self.error)
        return kind

    def lag(self, t_shown):
        # наскільки модельний час t_shown на графіку позаду процесу керування, с (грубо)
        if self._t_now is None or t_shown is None or self._done:
            return 0.0
        since = 0.0 if self._paused else time.perf_counter() - self._t_now_at  # цикл іде в реальному часі
        return self._t_now + since - t_shown

    def poll(self):
        # прийняти все, що надіслав процес керування
        try:
            while self._conn.poll():
                self._handle(self._conn.recv())
        except (EOFError, OSError):
            self._lost()

    def _lost(self):
        if not self._done:
            self.error = self.error or "Процес керування несподівано завершився"
            self._done = True
            self.record.finish(False, self.error)

    def _request(self, msg, reply):
        # команда й очікування відповіді; точки, що надійшли тим часом, ідуть у буфер
        if self._done:
            return None
        try:
            self._conn.send(msg)
            deadline = time.perf_counter() + REPLY_TIMEOUT
            while time.perf_counter() < deadline:
                if self._conn.poll(0.05):
                    m = self._conn.recv()
                    if self._handle(m) == reply:
                        return m
                    if self._done:
                        return None
        except (EOFError, OSError):
            self._lost()
        return None

    # керування з GUI
    def pause(self):
        m = self._request(("pause",), "paused")
        self._paused = True
        if m is not None:
            self._gains, self._pause_t = m[1], m[2]

    def resume(self):
        if not self._done:
            self._paused = False
            self._t_now_at = time.perf_counter()  # пауза не рахується у відставання
            self._conn.send(("resume",))

    def apply(self, v, nn_gains=None):
        m = self._request(("apply", v, nn_gains), "applied")
        if m is None:
            return
        self._gains, self.t_end = m[1], m[2]
        # що змінилось на паузі — у JSON; зроблено з ШІ
        # поля Kp_nn.. на паузі показують поточні коефіцієнти НМ: змінені лише ті, що в nn_gains
        changed = {k: x for k, x in v.items() if self._p.get(k) != x and k not in ("Kp_nn", "Ki_nn", "Kd_nn")}
        if nn_gains is not None:
            changed.update(zip(("Kp_nn", "Ki_nn", "Kd_nn"), nn_gains))
        if changed:
            self.record.change(self._pause_t, changed)
        self._p.update(v)

    def nn_gains(self):
        return self._gains

    def stop(self):
        if not self._done and self._proc.is_alive():
            try:
                self._conn.send(("stop",))
            except OSError:
                pass

    def join(self, timeout=None):
        # дочитати останні точки, дочекатися завершення процесу
        deadline = time.perf_counter() + (timeout if timeout is not None else 1e9)
        try:
            while not self._done and time.perf_counter() < deadline:
                if self._conn.poll(0.05):
                    self._handle(self._conn.recv())
                elif not self._proc.is_alive():
                    break
        except (EOFError, OSError):
            pass
        self._proc.join(max(0.0, deadline - time.perf_counter()))
        if self._proc.is_alive():
            self._proc.terminate()  # не відповів вчасно; порт звільнить система
            self._proc.join(1.0)
        self._lost()  # якщо не надіслав «done»: завершився аварійно або примусово

    def is_alive(self):
        self.poll()
        if not self._done and not self._proc.is_alive():
            self.poll()
            self._lost()
        return not self._done
