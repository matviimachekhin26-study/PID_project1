# Випробування без вікна: сценарій зі зміною уставки на ходу, запис CSV і порівняльні SVG. Написано з допомогою ШІ.
# Той самий процес керування, що й у PID4.py (loop_process.py), лише команди дає скрипт.
# Запуск: python experiments.py [--port CNCA0] [--time 10] [--sp2-at 5] [--sp2 50]
import argparse
import os
import sys
import time

from pid_models import load_defaults
from csv_logger import RESULTS_DIR
from loop_process import LoopProcess
from serial_link import SerialLink
import compare_csv


def run(p, mode, kind, port=None, sp2=None, sp2_at=None, folder=RESULTS_DIR):
    # один запуск; CSV і JSON зберігаються після завершення; повертає (шлях CSV, помилка або None)
    loop = LoopProcess(p, mode, kind, port)
    loop.start()
    changed = sp2 is None
    while loop.is_alive():
        if not changed and len(loop.data.t) and loop.data.t[-1] >= sp2_at:
            loop.pause()  # зміна уставки «на ходу»: як кнопки Пауза → Застосувати → Продовжити у вікні
            loop.apply(dict(p, SP=sp2))
            loop.resume()
            changed = True
        time.sleep(0.02)
    loop.join(2.0)
    path = os.path.join(folder, loop.record.default_name() + ".csv")
    loop.record.save_csv(path)
    loop.record.save_json(os.path.splitext(path)[0] + ".json")
    return path, loop.error


def probe_port(name, p):
    # параметри порту для процесу керування; двигун має відповісти на "?"
    link = SerialLink(p)
    if not link.connect(name, p["baudrate"]) or not link.device_info:
        msg = link.get_status()[1]
        link.disconnect()
        sys.exit(f"Двигун на {name} не відповідає: {msg}")
    port = {"name": name, "baudrate": link.ser.baudrate, "settings": dict(link.settings),
            "device_info": link.device_info}
    link.disconnect()
    return port


def rest_motor(port, p, tol=0.05, limit=20.0):
    # двигун у спокій перед запуском: нульове керування, доки PV не стане ≈ 0
    # (емулятор рахує час лише за запитами, тож без цього стартує зі стану минулого запуску)
    link = SerialLink(port["settings"])
    link.device_info = port["device_info"]
    if not link.connect(port["name"], port["baudrate"], probe=False):
        sys.exit(f"Порт {port['name']}: {link.get_status()[1]}")
    pv, deadline = None, time.monotonic() + limit
    try:
        while time.monotonic() < deadline:
            pv = link.exchange(0.0, 0.0, p["timeout"])
            if pv is not None and abs(pv) < tol:
                break
            time.sleep(p["dt_real"])
    finally:
        link.disconnect()
    return pv


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Випробування ПІД з НМ і фіксованого ПІД, результати в results/")
    ap.add_argument("--port", help="порт програми (напр. CNCA0); без нього лише моделювання")
    ap.add_argument("--time", type=float, default=10.0, help="тривалість кожного запуску, с")
    ap.add_argument("--sp2-at", type=float, default=5.0, help="коли змінити уставку, с")
    ap.add_argument("--sp2", type=float, default=50.0, help="нова уставка")
    ap.add_argument("--realtime", action="store_true", help="строга синхронізація з реальним часом")
    args = ap.parse_args()

    p = load_defaults()
    p.update(time=args.time, realtime=args.realtime, rt_tol=100.0)
    runs = [("sim", "compare", None)]
    if args.port:
        port = probe_port(args.port, p)
        print(f"Двигун: {port['name']}, {port['device_info']}")
        runs += [("real", "nn", port), ("real", "fixed", port)]

    paths = []
    for mode, kind, port in runs:
        if port is not None:
            pv0 = rest_motor(port, p)
            print(f"Двигун у спокої: PV = {pv0:.3f}" if pv0 is not None else "Двигун не відповів у спокої")
        print(f"Запуск: {mode} / {kind}, {args.time:g} с, SP {p['SP']:g} → {args.sp2:g} на {args.sp2_at:g} с ...")
        path, error = run(p, mode, kind, port, args.sp2, args.sp2_at)
        print(f"  {os.path.relpath(path)}" + (f"  ПОМИЛКА: {error}" if error else ""))
        paths.append(path)
        time.sleep(1.0)  # різні імена файлів (секунди в імені)

    stamp = os.path.basename(paths[0])[:15]
    out = os.path.join(os.path.dirname(paths[0]), f"compare_{stamp}_sim.svg")
    compare_csv.main([paths[0], "-o", out, "--md", "--labels", "Моделювання",
                      "--title", "Моделювання: ПІД з НМ і фіксований ПІД"])
    if len(paths) > 1:
        out = os.path.join(os.path.dirname(paths[0]), f"compare_{stamp}_real.svg")
        compare_csv.main(paths[1:] + ["-o", out, "--md", "--labels", "ПІД з НМ", "Фіксований ПІД",
                                      "--title", "Двигун через COM-порт: ПІД з НМ і фіксований ПІД"])


if __name__ == "__main__":
    main()
