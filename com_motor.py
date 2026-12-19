# Двигун постійного струму, що працює лише через COM-порт
# Протокол як у serial_link.py: запит "SP,u" (просто "u" теж приймається), відповідь "PV"
# Запуск: python com_motor.py, параметри: --help
# параметри через --help зроблено ШІ
import argparse
import math
import random
import sys
import time

import serial

from pid_models import load_defaults
from plant_emulator import Engine
from serial_link import (DRIVER_DEFAULTS, FLOW_NAMES, NEWLINES, describe_port, driver_settings, frame_text,
                         open_serial, scan_ports)


class Motor:
    
    def __init__(self, K, T1, T2, dt, umax=None):
        self.K, self.T1, self.T2, self.umax = K, T1, T2, umax
        self.dt = dt
        self.engine = Engine(K, T1, T2, dt)
        self.t = 0.0

    def step(self, u, dt, load=0.0):
        if self.umax is not None:
            u = max(-self.umax, min(self.umax, u))
        if dt != self.dt:  # крок змінився (--realtime): нові коефіцієнти, стан зберігається
            self.engine.update_coefficients(self.K, self.T1, self.T2, dt)
            self.dt = dt
        self.t += dt
        return self.engine.compute(u - load)


def choose_port(p, args):
    if args.port:
        return args.port
    ports = scan_ports()
    by_name = {q["device"]: q for q in ports}
    # вибір порту: пара порту програми, кінець B, emulator_port, вручну
    prog = by_name.get(str(p["port"]))
    if prog and prog["pair"] and not by_name[prog["pair"]]["busy"]:
        print(f"Порт: {prog['pair']}")
        return prog["pair"]
    for q in ports:
        if q["end"] == "B" and q["pair"] and not q["busy"]:
            print(f"Порт: {q['device']}, програма: {q['pair']}")
            return q["device"]
    emu = by_name.get(str(p["emulator_port"]))
    if emu and not emu["busy"]:
        return emu["device"]
    free = [q for q in ports if not q["busy"]]
    if not free:
        sys.exit("Вільних портів немає")
    print("Вільні порти:")
    for n, q in enumerate(free, 1):
        print(f"  {n}. {describe_port(q)}")
    answer = input("Номер порту для двигуна: ").strip()
    try:
        return free[int(answer) - 1]["device"]
    except (ValueError, IndexError):
        sys.exit("Некоректний вибір.")


def open_port(port, baud, settings):
    # чекає, доки порт відкриється
    warned = False
    while True:
        try:
            return open_serial(port, baud, settings, timeout=0.5, write_timeout=None)
        except (serial.SerialException, OSError) as exc:
            if not warned:
                print(f"Не вдалося відкрити {port}: {exc}")
                warned = True
            time.sleep(1.0)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = load_defaults()
    ap = argparse.ArgumentParser(description="Двигун постійного струму, що працює лише через COM-порт")
    ap.add_argument("--list", action="store_true", help="показати знайдені порти і вийти")
    ap.add_argument("--port", help="порт двигуна")
    ap.add_argument("--baud", type=int, default=int(p["baudrate"]))
    drv = driver_settings(p)  # має збігатися з «Параметрами драйвера» в PID3.py
    ap.add_argument("--bytesize", type=int, choices=[5, 6, 7, 8], default=drv["bytesize"], help="біти даних")
    ap.add_argument("--parity", choices=list("NEOMS"), default=drv["parity"], help="парність")
    ap.add_argument("--stopbits", type=float, choices=[1, 1.5, 2], default=drv["stopbits"], help="стоп-біти")
    ap.add_argument("--flow", choices=list(FLOW_NAMES), default=drv["flow"], help="керування потоком")
    ap.add_argument("--newline", choices=list(NEWLINES), default=drv["newline"], help="кінець рядка відповіді")
    ap.add_argument("--K", type=float, default=p["K"], help="коефіцієнт передачі")
    ap.add_argument("--T1", type=float, default=p["T1"], help="перша стала часу, с")
    ap.add_argument("--T2", type=float, default=p["T2"], help="друга стала часу, с")
    ap.add_argument("--dt", type=float, default=p["dt_real"], help="крок моделі на один запит, с")
    ap.add_argument("--realtime", action="store_true", help="крок = реальний час між запитами")
    ap.add_argument("--umax", type=float, default=None, help="обмеження керування на двигуні")
    ap.add_argument("--load", type=float, default=0.0, help="навантаження (віднімається від керування)")
    ap.add_argument("--load-at", type=float, default=0.0, help="час початку навантаження, с")
    ap.add_argument("--noise", type=float, default=0.0, help="СКВ шуму вимірювання")
    ap.add_argument("--bad-every", type=int, default=0, help="кожна N-та відповідь некоректна")
    ap.add_argument("--drop-every", type=int, default=0, help="кожна N-та відповідь не надсилається")
    args = ap.parse_args()

    if args.list:
        ports = scan_ports()
        print("\n".join(describe_port(q) for q in ports) if ports else "COM-портів не знайдено.")
        return

    motor = Motor(args.K, args.T1, args.T2, args.dt, args.umax)
    port = choose_port(p, args)
    settings = dict(DRIVER_DEFAULTS, bytesize=args.bytesize, parity=args.parity, flow=args.flow,
                    newline=args.newline, stopbits=int(args.stopbits) if args.stopbits != 1.5 else 1.5)
    nl = NEWLINES[args.newline].encode("ascii")
    ser = open_port(port, args.baud, settings)
    info = f"com_motor K={args.K:g} T1={args.T1:g} T2={args.T2:g}"
    print(f"Двигун: {port}, {args.baud} бод, {frame_text(settings)}, кінець рядка {args.newline}")

    n, last_rx, last_print, n_print = 0, None, time.monotonic(), 0
    u = pv = 0.0
    buf = b""
    try:
        while True:
            try:
                data = ser.read(ser.in_waiting or 1)
            except (serial.SerialException, OSError) as exc:
                print(f"\nЗв'язок через {port} втрачено: {exc}")
                try:
                    ser.close()
                except (serial.SerialException, OSError):
                    pass
                ser = open_port(port, args.baud, settings)
                buf = b""
                print(f"Порт {port} знову відкрито.")
                continue

            now = time.monotonic()
            if now - last_print >= 1.0 and n:
                rate = (n - n_print) / (now - last_print)
                print(f"\rt = {motor.t:7.2f} с  u = {u:8.2f}  PV = {pv:8.2f}  "
                      f"{rate:5.0f} запитів/с", end="", flush=True)
                last_print, n_print = now, n
            if not data:  # 0,5 с без запитів
                last_rx = None
                continue

            buf += data.replace(b"\r", b"\n")  # будь-який кінець рядка
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("ascii", errors="replace").strip()
                if not text:
                    continue
                if text == "?":
                    ser.write(f"MOTOR,{info}".encode("ascii") + nl)
                    continue
                try:
                    values = text.split(",")
                    if len(values) not in (1, 2):
                        raise ValueError
                    u = float(values[-1])  # у "SP,u" двигуну потрібне лише u, SP ігнорується
                    if not math.isfinite(u):
                        raise ValueError
                except ValueError:
                    print(f"\nНекоректний запит: {text[:40]!r}")
                    continue

                dt = args.dt
                if args.realtime and last_rx is not None:
                    dt = min(max(now - last_rx, 1e-4), 0.1)
                last_rx = now

                load = args.load if motor.t >= args.load_at else 0.0
                pv = motor.step(u, dt, load) + (random.gauss(0.0, args.noise) if args.noise else 0.0)
                n += 1

                if args.drop_every and n % args.drop_every == 0:
                    continue
                if args.bad_every and n % args.bad_every == 0:
                    ser.write(b"#ERR" + nl)
                    continue
                ser.write(f"{pv:.6f}".encode("ascii") + nl)
    except KeyboardInterrupt:
        print("\nДвигун зупинено.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
