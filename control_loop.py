# Цикл керування у фоновому потоці процесу керування (loop_process.py): моделювання або COM-порт
import threading
import time
from collections import deque

import numpy as np

from pid_models import FixedPIDController
from plant_emulator import Engine

BUFFER_S = 120.0  # історія для графіків, с (вікно можна збільшити до неї)
CATCH_UP_CHUNK = 200  # найбільше кроків моделювання за один захід

# регулятори у кожному варіанті: (назва, тип)
CHANNELS = {"nn": [("ПІД з НМ", "nn")],
            "fixed": [("Фіксований ПІД", "fixed")],
            "compare": [("ПІД з НМ", "nn"), ("Фіксований ПІД", "fixed")]}


def buffer_size(p, dt):
    # (запис кожні скільки кроків, довжина буфера): точка кожні ~10 мс
    record_every = max(1, int(round(0.01 / dt)))
    return record_every, int(max(p["window"], BUFFER_S) / (dt * record_every)) + 1


class RealtimeError(Exception):
    # цикл не встиг за реальним часом
    pass


class DataBuffer:
    # буфер даних для графіків

    def __init__(self, n_channels, maxlen):
        self.lock = threading.Lock()
        self.t = deque(maxlen=maxlen)
        self.sp = deque(maxlen=maxlen)
        self.ai_time = deque(maxlen=maxlen)
        self.pv = [deque(maxlen=maxlen) for _ in range(n_channels)]
        self.u = [deque(maxlen=maxlen) for _ in range(n_channels)]
        self.gains = [deque(maxlen=maxlen) for _ in range(n_channels)]
        self.mse = [deque(maxlen=maxlen) for _ in range(n_channels)]
        self.new = None  # список: нові точки ще й складаються для передачі в процес вікна

    def add(self, t, sp, pvs, us, gains, ai_time, mses):
        with self.lock:
            if self.new is not None:
                self.new.append((t, sp, pvs, us, gains, ai_time, mses))
            self.t.append(t)
            self.sp.append(sp)
            self.ai_time.append(ai_time)
            for c in range(len(self.pv)):
                self.pv[c].append(pvs[c])
                self.u[c].append(us[c])
                self.gains[c].append(gains[c])
                self.mse[c].append(mses[c])

    def take_new(self):
        # точки, додані після минулого виклику
        with self.lock:
            rows, self.new = self.new, []
        return rows

    def snapshot(self):
        with self.lock:
            return {"t": np.array(self.t), "sp": np.array(self.sp), "ai_time": np.array(self.ai_time),
                    "pv": [np.array(d) for d in self.pv], "u": [np.array(d) for d in self.u],
                    "gains": [np.array(d).reshape(-1, 3) for d in self.gains],
                    "mse": [np.array(d) for d in self.mse]}


class ControlLoop(threading.Thread):

    def __init__(self, p, mode, kind, link=None):
        super().__init__(daemon=True)
        if mode == "real" and len(CHANNELS[kind]) != 1:  # COM-порт: лише НМ або фіксований
            raise ValueError("COM-порт: один регулятор")
        self.p, self.mode, self.kind, self.link = dict(p), mode, kind, link
        self.dt = p["dt"] if mode == "sim" else p["dt_real"]
        self.SP = p["SP"]
        self.realtime = bool(p.get("realtime", False))  # строга синхронізація: відставання понад допуск = помилка
        self.names = [name for name, _ in CHANNELS[kind]]

        self.record_every, maxlen = buffer_size(p, self.dt)
        self.data = DataBuffer(len(self.names), maxlen)

        self.channels = []  # створюються в run()
        self.steps = 0
        self.sq_err = [0.0] * len(self.names)  # для MSE
        self._ai_acc = 0.0  # сума часу НМ між записами
        self.error = None
        self.finished = False  # зупинка за часом
        self._set_end(p.get("time"))
        self.lock = threading.Lock()  # крок і зміна параметрів не одночасно
        self._stop = threading.Event()
        self._pause = threading.Event()
        self.idle = threading.Event()  # цикл на паузі

    def _set_end(self, t_end):
        # час автозупинки, 0 без неї
        self.t_end = t_end if isinstance(t_end, float) and t_end > 0 else None
        self.n_end = int(round(self.t_end / self.dt)) if self.t_end else None

    def _time_is_up(self):
        if self.n_end is not None and self.steps >= self.n_end:
            self.finished = True
            self._stop.set()
            return True
        return False

    # команди від процесу керування (loop_process._child_main)
    def stop(self):
        self._stop.set()

    def pause(self):
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def paused(self):
        return self._pause.is_set()

    def nn_gains(self):
        # коефіцієнти ПІД з НМ або None
        with self.lock:
            for ch in self.channels:
                if not isinstance(ch["ctrl"], FixedPIDController):
                    return ch["ctrl"].gains()
        return None

    def apply(self, v, nn_gains=None):
        # nn_gains: нові Kp, Ki, Kd НМ або None
        with self.lock:
            self.p.update(v)
            self.SP = v["SP"]
            self._set_end(v.get("time"))
            K_min = [v["Kp_min"], v["Ki_min"], v["Kd_min"]]
            K_max = [v["Kp_max"], v["Ki_max"], v["Kd_max"]]
            for ch in self.channels:
                ctrl = ch["ctrl"]
                ctrl.set_lim(v["lim"])
                if isinstance(ctrl, FixedPIDController):
                    ctrl.set_gains(v["Kp"], v["Ki"], v["Kd"])
                else:
                    ctrl.set_training(v["lr"], v["momentum"])
                    ctrl.plant_sign = np.sign(v["K"]) or 1.0
                    bounds_changed = not (np.allclose(K_min, ctrl.K_min) and np.allclose(K_max, ctrl.K_max))
                    if nn_gains is not None or bounds_changed:
                        ctrl.set_gains(*(nn_gains if nn_gains is not None else ctrl.gains()), K_min, K_max)
                if ch["engine"] is not None:
                    ch["engine"].update_coefficients(v["K"], v["T1"], v["T2"], self.dt)  # стан двигуна зберігається

    # створення регуляторів
    def _make_controller(self, kind):
        p = self.p
        if kind == "fixed":
            return FixedPIDController(p["Kp"], p["Ki"], p["Kd"], p["lim"], self.dt)
        from neural_pid import NeuralPIDController  # PyTorch лише коли потрібен
        return NeuralPIDController(p["Kp_nn"], p["Ki_nn"], p["Kd_nn"], p["lim"], self.dt,
                                   [p["Kp_min"], p["Ki_min"], p["Kd_min"]],
                                   [p["Kp_max"], p["Ki_max"], p["Kd_max"]],
                                   p["hidden"], p["lr"], p["momentum"], p["seed"],
                                   plant_sign=np.sign(p["K"]) or 1.0)

    def _record(self, SP, pvs, us):
        ai = self._ai_acc / self.record_every  # середній час НМ між записами
        self._ai_acc = 0.0
        mses = [s / self.steps for s in self.sq_err]
        self.data.add(self.steps * self.dt, SP, pvs, us, [ch["ctrl"].gains() for ch in self.channels], ai, mses)

    def _check_lag(self, due, now):
        # due: коли крок мав відбутися; у строгому режимі відставання понад допуск зупиняє цикл
        lag = now - due
        tol = self.p.get("rt_tol", 20.0) / 1000
        if self.realtime and lag > tol:
            raise RealtimeError(f"ПІД відстає від реального часу на {lag * 1000:.1f} мс "
                                f"(допуск {tol * 1000:g} мс), крок {self.steps + 1}, "
                                f"t = {(self.steps + 1) * self.dt:.3f} с")

    def _wait_paused(self):
        start = time.perf_counter()
        self.idle.set()
        while self._pause.is_set() and not self._stop.is_set():
            time.sleep(0.02)
        self.idle.clear()
        return time.perf_counter() - start

    # потік
    def run(self):
        try:
            p = self.p
            channels = []
            for name, kind in CHANNELS[self.kind]:
                engine = Engine(p["K"], p["T1"], p["T2"], self.dt) if self.mode == "sim" else None
                channels.append({"name": name, "ctrl": self._make_controller(kind), "engine": engine, "pv": 0.0})
            with self.lock:
                self.channels = channels
            if self.mode == "sim":
                self._run_sim()
            else:
                self._run_real()
        except RealtimeError as exc:
            self.error = str(exc)
        except ConnectionError as exc:
            self.error = f"Зв'язок втрачено: {exc}"
        except Exception as exc:
            self.error = f"Помилка: {exc}"
        finally:
            self.idle.clear()

    def _sim_step(self):
        SP = self.SP
        pvs, us = [], []
        for c, ch in enumerate(self.channels):
            u = ch["ctrl"].step(SP, ch["pv"])
            ch["pv"] = ch["engine"].compute(u)
            self.sq_err[c] += (SP - ch["pv"]) ** 2
            pvs.append(ch["pv"])
            us.append(u)
        self._ai_acc += max(ch["ctrl"].ai_time for ch in self.channels)
        self.steps += 1
        if self.steps % self.record_every == 0:
            self._record(SP, pvs, us)

    def _run_sim(self):
        # модельний час = реальний
        start = time.perf_counter()
        done = 0
        while not self._stop.is_set():
            if self._pause.is_set():
                start += self._wait_paused()
                continue
            behind = int((time.perf_counter() - start) / self.dt) - done
            # кроки не відкидаються: відставання доганяється частинами, щоб не тримати замок довго
            todo = min(behind, CATCH_UP_CHUNK)
            with self.lock:
                for i in range(todo):
                    if self._time_is_up():
                        break
                    if self.realtime:  # крок done+i мав відбутися в момент start + (done+i+1)·dt
                        self._check_lag(start + (done + i + 1) * self.dt, time.perf_counter())
                    self._sim_step()
            done += todo
            if behind > todo:
                time.sleep(0)  # з відставанням без сну, лише віддати GIL
            elif self.realtime:  # точно до наступного кроку
                time.sleep(max(0.0, start + (done + 1) * self.dt - time.perf_counter()))
            else:
                time.sleep(0.005)

    def _run_real(self):
        # обмін з об'єктом кожні dt_real
        ch = self.channels[0]
        timeout = self.p["timeout"]
        u = 0.0  # перший обмін лише зчитує PV
        next_t = time.perf_counter()
        try:
            while not self._stop.is_set():
                if self._time_is_up():
                    break
                if self._pause.is_set():
                    self._wait_paused()
                    next_t = time.perf_counter()
                    continue
                self._check_lag(next_t, time.perf_counter())
                with self.lock:
                    SP = self.SP
                    pv = self.link.exchange(SP, u, timeout)  # надсилається "SP,u"; None: тайм-аут або некоректні дані
                    if pv is None and self.realtime:  # крок без PV був би пропущений
                        raise RealtimeError(f"Немає відповіді об'єкта на кроці {self.steps + 1} "
                                            f"(t = {(self.steps + 1) * self.dt:.3f} с): крок пропущено")
                    if pv is not None:
                        ch["pv"] = pv
                        self.steps += 1
                        self.sq_err[0] += (SP - pv) ** 2
                        if self.steps % self.record_every == 0:
                            self._record(SP, [pv], [u])
                        u = ch["ctrl"].step(SP, pv)
                        self._ai_acc += ch["ctrl"].ai_time
                    # при None те саме керування ще раз; зроблено з ШІ

                next_t += self.dt
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif not self.realtime:  # без синхронізації розклад зсувається; у строгому режимі _check_lag
                    next_t = time.perf_counter()  # зроблено з ШІ
        finally:
            if self.link.is_open():  # при зупинці нульове керування; зроблено з ШІ
                try:
                    self.link.exchange(self.SP, 0.0, 0.2)
                except ConnectionError:
                    pass
