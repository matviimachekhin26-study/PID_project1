# Двигун постійного струму, що працює лише через COM-порт
# Протокол як у serial_link.py
# Запуск: python com_motor.py, параметри: --help
import argparse
import math
import random
import sys
import time

import serial

from pid_models import load_defaults
from serial_link import describe_port, os_port_name, scan_ports


class DCMotor:
    def __init__(self, K, Te, Tm, friction=0.0, umax=None):
        self.K, self.Te, self.Tm, self.friction, self.umax = K, Te, Tm, friction, umax
        self.reset()

    def reset(self):
        self.i = 0.0  # струм
        self.x = 0.0  # швидкість
        self.t = 0.0  # модельний час, с

    def step(self, u, dt, load=0.0):
        if self.umax is not None:
            u = max(-self.umax, min(self.umax, u))
        # підкроки для стійкості; зроблено з ШІ
        n = max(1, math.ceil(dt / (min(self.Te, self.Tm) / 20)))
        h = dt / n
        for _ in range(n):
            di = (u - self.x - self.i) / self.Te
            dx = (self.i - load - self.friction * self.x) / self.Tm
            self.i += h * di
            self.x += h * dx
        self.t += dt
        return self.K * self.x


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


def open_port(port, baud):
    # чекає, доки порт відкриється
    warned = False
    while True:
        try:
            return serial.Serial(os_port_name(port), baud, timeout=0.5)
        except (serial.SerialException, OSError) as exc:
            if not warned:
                print(f"Не вдалося відкрити {port}: {exc}")
                warned = True
            time.sleep(1.0)


def main():
    for stream in (sys.stdout, sys.stderr):  # UTF-8 у консолі
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = load_defaults()
    ap = argparse.ArgumentParser(description="Двигун постійного струму, що працює лише через COM-порт")
    ap.add_argument("--list", action="store_true", help="показати знайдені порти і вийти")
    ap.add_argument("--port", help="порт двигуна")
    ap.add_argument("--baud", type=int, default=int(p["baudrate"]))
    ap.add_argument("--K", type=float, default=p["K"], help="коефіцієнт передачі")
    ap.add_argument("--Te", type=float, default=p["T2"], help="електрична стала часу, с")
    ap.add_argument("--Tm", type=float, default=p["T1"], help="механічна стала часу, с")
    ap.add_argument("--dt", type=float, default=p["dt_real"], help="крок моделі на один запит, с")
    ap.add_argument("--realtime", action="store_true", help="крок = реальний час між запитами")
    ap.add_argument("--friction", type=float, default=0.0, help="в'язке тертя")
    ap.add_argument("--umax", type=float, default=None, help="обмеження напруги на двигуні")
    ap.add_argument("--load", type=float, default=0.0, help="момент навантаження")
    ap.add_argument("--load-at", type=float, default=0.0, help="час початку навантаження, с")
    ap.add_argument("--noise", type=float, default=0.0, help="СКВ шуму вимірювання")
    ap.add_argument("--bad-every", type=int, default=0, help="кожна N-та відповідь некоректна")
    ap.add_argument("--drop-every", type=int, default=0, help="кожна N-та відповідь не надсилається")
    args = ap.parse_args()

    if args.list:
        ports = scan_ports()
        print("\n".join(describe_port(q) for q in ports) if ports else "COM-портів не знайдено.")
        return

    motor = DCMotor(args.K, args.Te, args.Tm, args.friction, args.umax)
    port = choose_port(p, args)
    ser = open_port(port, args.baud)
    info = f"com_motor K={args.K:g} Te={args.Te:g} Tm={args.Tm:g}"
    print(f"Двигун: {port}, {args.baud} бод")

    n, last_rx, last_print, n_print = 0, None, time.monotonic(), 0
    sp = u = pv = 0.0
    try:
        while True:
            try:
                line = ser.readline()
            except (serial.SerialException, OSError) as exc:
                print(f"\nЗв'язок через {port} втрачено: {exc}")
                try:
                    ser.close()
                except (serial.SerialException, OSError):
                    pass
                ser = open_port(port, args.baud)
                print(f"Порт {port} знову відкрито.")
                continue

            now = time.monotonic()
            if now - last_print >= 1.0 and n:
                rate = (n - n_print) / (now - last_print)
                print(f"\rt = {motor.t:7.2f} с  SP = {sp:8.2f}  u = {u:8.2f}  PV = {pv:8.2f}  "
                      f"i = {motor.i:7.3f}  {rate:5.0f} запитів/с", end="", flush=True)
                last_print, n_print = now, n
            if not line:
                last_rx = None
                continue

            text = line.decode("ascii", errors="replace").strip()
            if text == "?":
                ser.write(f"MOTOR,{info}\n".encode("ascii"))
                continue
            try:
                sp, u = map(float, text.split(","))
                if not (math.isfinite(sp) and math.isfinite(u)):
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
                ser.write(b"#ERR\n")
                continue
            ser.write(f"{pv:.6f}\n".encode("ascii"))
    except KeyboardInterrupt:
        print("\nДвигун зупинено.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
