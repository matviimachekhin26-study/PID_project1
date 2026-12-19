# Порівняльні графіки кількох експериментів із CSV у SVG (кожна точка, ширина за тривалістю) і таблиця показників. Написано з допомогою ШІ.
# Запуск: python compare_csv.py results/a.csv results/b.csv [-o out.svg] [--labels A B] [--md]
import argparse
import math
import os
import sys
from datetime import datetime

import numpy as np
import matplotlib
from matplotlib.figure import Figure  # без pyplot: можна викликати й з вікна програми, бекенд не змінюється

from csv_logger import RESULTS_DIR, read_csv

NAMES = {"nn": "ПІД з НМ", "fixed": "Фіксований ПІД"}


def step_metrics(t, sp, pv, band=0.02):
    # показники першої сходинки (до першої зміни SP): перерегулювання, час наростання 10–90 %, час встановлення ±2 %
    change = np.flatnonzero(np.diff(sp) != 0)
    end = change[0] + 1 if len(change) else len(t)
    t, pv, target = t[:end], pv[:end], sp[0]
    m = {"overshoot_pct": math.nan, "rise_s": math.nan, "settling_s": math.nan}
    if len(t) < 2 or target == pv[0]:
        return m
    y = (pv - pv[0]) / (target - pv[0])  # частка шляху від початкового PV до уставки
    m["overshoot_pct"] = max(0.0, (y.max() - 1.0) * 100)
    i10, i90 = np.flatnonzero(y >= 0.1), np.flatnonzero(y >= 0.9)
    if len(i10) and len(i90):
        m["rise_s"] = t[i90[0]] - t[i10[0]]
    outside = np.flatnonzero(np.abs(y - 1.0) > band)
    if len(outside) == 0:
        m["settling_s"] = t[0]
    elif outside[-1] < len(t) - 1:  # після останнього виходу за межі сигнал у них до кінця сходинки
        m["settling_s"] = t[outside[-1] + 1]
    return m


def series(paths, labels):
    # (підпис, стовпчики) для кожного регулятора кожного файлу
    out = []
    for i, path in enumerate(paths):
        stem = labels[i] if labels else os.path.splitext(os.path.basename(path))[0]
        data = read_csv(path)
        for kind, cols in data.items():
            arr = {k: np.asarray(v, dtype=float) for k, v in cols.items() if k not in ("mode", "controller")}
            arr["mode"] = cols["mode"][0] if cols["mode"] else ""
            name = f"{stem}: {NAMES.get(kind, kind)}" if len(data) > 1 or not labels else stem
            out.append((name, kind, arr))
    return out


def record_series(record, label):
    # (підпис, стовпчики) прямо з історії запуску в пам'яті: ті самі числа, що й у CSV, без читання файлу назад
    rows = record.rows
    t = np.fromiter((r[0] for r in rows), float, len(rows))
    sp = np.fromiter((r[1] for r in rows), float, len(rows))
    out = []
    for c, kind in enumerate(record.kinds):
        pv = np.fromiter((r[2][c] for r in rows), float, len(rows))
        arr = {"t_s": t, "sp": sp, "pv": pv, "error": sp - pv,
               "u": np.fromiter((r[3][c] for r in rows), float, len(rows)),
               "mse": np.fromiter((r[6][c] for r in rows), float, len(rows)), "mode": record.mode}
        for g, key in enumerate(("kp", "ki", "kd")):
            arr[key] = np.fromiter((r[4][c][g] for r in rows), float, len(rows))
        name = f"{label}: {NAMES.get(kind, kind)}" if len(record.kinds) > 1 else label
        out.append((name, kind, arr))
    return out


def metrics_table(items, md=False):
    head = ["Експеримент", "Режим", "Перерегулювання, %", "Наростання, с", "Встановлення ±2 %, с",
            "IAE", "MSE (кінець)"]
    rows = []
    for name, _, a in items:
        m = step_metrics(a["t_s"], a["sp"], a["pv"])
        dt = np.diff(a["t_s"], prepend=0.0)
        iae = float(np.nansum(np.abs(a["error"]) * dt))
        rows.append([name, a["mode"], f"{m['overshoot_pct']:.1f}", f"{m['rise_s']:.3f}", f"{m['settling_s']:.3f}",
                     f"{iae:.2f}", f"{a['mse'][-1]:.2f}"])
    if md:
        lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
    else:
        widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
        lines = ["  ".join(str(x).ljust(w) for x, w in zip(r, widths)) for r in [head] + rows]
    return "\n".join(lines).replace("nan", "—")


# ═══════════════════════════════════════════════════════════════════════════════════════════
# МАСШТАБ SVG — МІНЯТИ ТУТ (і більше ніде).
# SVG тягнеться в ширину за тривалістю запуску: скільки секунд запуску припадає на дюйм ширини.
# 2 с/дюйм ≈ як у вікні програми (вікно 20 с на ~10 дюймів графіка). Менше число — ширший і
# детальніший файл. 25 хв ≈ 750 дюймів (~19 м), 6 год ≈ 10 800 дюймів (~270 м).
# УВАГА: межі ширини в SVG немає, але кожна точка пишеться у файл: ~50 МБ на годину запуску на
# регулятор. Графік на 6 год (ліміт історії) — до ~600 МБ, а порівняння двох таких CSV — до ~1,2 ГБ;
# його створення може тривати декілька хвилин (здебільшого читання CSV), і весь цей час вікно
# програми зависає. Браузер такі файли ледве відкриває або не відкриває зовсім.
SVG_SECONDS_PER_INCH = 2.0
# ═══════════════════════════════════════════════════════════════════════════════════════════
SVG_MIN_WIDTH_IN = 13.0  # короткі запуски не стискаються вужче за звичайний графік
SVG_EXTRA_IN = 3.0  # ліворуч від графіків: підписи осей і легенди


def _span(items):
    t0 = min(a["t_s"][0] for _, _, a in items if len(a["t_s"]))
    t1 = max(a["t_s"][-1] for _, _, a in items if len(a["t_s"]))
    return t0, t1


def _draw(fig, items, title, wide):
    # графіки PV/SP, u, коефіцієнти НМ і похибка; wide: легенди і заголовки ліворуч, бо праворуч кінець далеко
    has_nn = any(kind == "nn" for _, kind, _ in items)
    n = 4 if has_nn else 3
    axes = fig.subplots(n, 1, sharex=True)
    ax_pv, ax_u = axes[0], axes[1]
    ax_k = axes[2] if has_nn else None
    ax_e = axes[-1]
    colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    sp_drawn = set()
    for i, (name, kind, a) in enumerate(items):
        c = colors[i % len(colors)]
        t = a["t_s"]
        key = (tuple(t[:: max(1, len(t) // 50)]), tuple(a["sp"][:: max(1, len(t) // 50)]))
        if key not in sp_drawn:  # однакову уставку малювати один раз
            ax_pv.plot(t, a["sp"], "--", color="0.35", lw=1, label="SP" if not sp_drawn else None)
            sp_drawn.add(key)
        ax_pv.plot(t, a["pv"], color=c, label=name)
        ax_u.plot(t, a["u"], color=c, lw=1, label=name)
        ax_e.plot(t, a["error"], color=c, lw=1, label=name)
        if ax_k is not None and kind == "nn":
            for g, ls in (("kp", "-"), ("ki", "--"), ("kd", ":")):
                ax_k.plot(t, a[g], color=c, ls=ls, label=f"{g.capitalize()}, {name}")
    loc = "left" if wide else "center"
    ax_pv.set_title(title or "Вихід об'єкта PV і уставка SP", loc=loc)
    ax_u.set_title("Сигнал керування u", loc=loc)
    ax_e.set_title("Похибка SP − PV", loc=loc)
    ax_e.set_xlabel("Час, с", loc="left" if wide else "center")
    if ax_k is not None:
        ax_k.set_title("Коефіцієнти ПІД з НМ (— Kp, -- Ki, ··· Kd)", loc=loc)
    t0, t1 = _span(items)
    for ax in axes:
        ax.grid(True, alpha=0.4)
        if wide:  # легенда зліва від осі: її видно з першого екрана
            ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(-0.06 * 13 / fig.get_figwidth(), 1.0),
                      borderaxespad=0)
            ax.tick_params(labelright=True, right=True)  # шкала Y і в кінці
        else:
            ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    if wide:
        ax_e.set_xlim(t0, t1)


def plot(items, path, title=None, every_point=False):
    # every_point (лише SVG): кожна точка без проріджування, ширина за тривалістю (SVG_SECONDS_PER_INCH)
    has_nn = any(kind == "nn" for _, kind, _ in items)
    height = 2.6 * (4 if has_nn else 3) + 0.6
    if every_point and path.lower().endswith(".svg"):
        t0, t1 = _span(items)
        width = max(SVG_MIN_WIDTH_IN, (t1 - t0) / SVG_SECONDS_PER_INCH + SVG_EXTRA_IN)
        with matplotlib.rc_context({"path.simplify": False, "svg.fonttype": "none"}):  # текст лишається текстом
            fig = Figure(figsize=(width, height), layout="constrained")
            _draw(fig, items, title, wide=True)
            fig.savefig(path)
        return
    fig = Figure(figsize=(13, height), layout="constrained")
    _draw(fig, items, title, wide=False)
    fig.savefig(path, dpi=150)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Порівняння експериментів із CSV: графіки в SVG і показники")
    ap.add_argument("csv", nargs="+", help="CSV-файли експериментів (results/*.csv)")
    ap.add_argument("-o", "--out", help="SVG-файл (типово results/compare_<час>.svg); .png — стиснутий огляд")
    ap.add_argument("--labels", nargs="+", help="підписи експериментів замість імен файлів")
    ap.add_argument("--title", help="заголовок верхнього графіка")
    ap.add_argument("--md", action="store_true", help="таблиця показників у Markdown")
    args = ap.parse_args(argv)
    if args.labels and len(args.labels) != len(args.csv):
        ap.error("--labels: стільки ж підписів, скільки файлів")
    items = series(args.csv, args.labels)
    out = args.out or os.path.join(RESULTS_DIR, f"compare_{datetime.now():%Y%m%d_%H%M%S}.svg")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    plot(items, out, args.title, every_point=out.lower().endswith(".svg"))
    print(metrics_table(items, args.md))
    print(f"\nФайл: {out}")


if __name__ == "__main__":
    main()
