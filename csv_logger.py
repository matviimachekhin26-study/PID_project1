# Записи запуску: часові ряди в пам'яті, збереження в CSV і параметрів у JSON на вимогу. Написано з допомогою ШІ.
# Один рядок CSV: момент часу для одного регулятора (у «Порівнянні» по два рядки на момент)
import csv
import json
import math
import os
from collections import deque
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ═══════════════════════════════════════════════════════════════════════════════════════════
# ВІКНО ІСТОРІЇ ЗАПУСКУ — МІНЯТИ ТУТ (і більше ніде).
# Скільки останніх годин запуску тримати в пам'яті. З цього вікна беруться CSV, JSON і SVG
# (SVG — векторний, у ньому кожна точка вікна). Старіші точки відкидаються.
#
# УВАГА: 6 годин — це і так уже дуже багато, взято з запасом «від душі»: лабораторні запуски
# тривають хвилини. 6 год — це ~1 ГБ пам'яті, CSV до ~280 МБ і SVG до ~600 МБ (порівняння двох
# таких CSV — до ~1,2 ГБ). Графік (SVG) на 6 год може створюватися декілька хвилин, і весь цей
# час вікно програми зависає. Більше значення — ще довші фризи при записі у файл і порівнянні,
# а також нестача пам'яті.
HISTORY_HOURS = 6
# ═══════════════════════════════════════════════════════════════════════════════════════════
HISTORY_S = HISTORY_HOURS * 3600.0

COLUMNS = ["t_s", "mode", "controller", "sp", "pv", "error", "u", "kp", "ki", "kd", "mse", "nn_time_ms"]

# параметри запуску, що зберігаються в JSON
PARAM_KEYS = ["K", "T1", "T2", "dt", "dt_real", "SP", "lim", "time", "Kp", "Ki", "Kd", "Kp_nn", "Ki_nn", "Kd_nn",
              "Kp_min", "Kp_max", "Ki_min", "Ki_max", "Kd_min", "Kd_max", "hidden", "lr", "momentum", "seed",
              "realtime", "rt_tol", "baudrate", "timeout"]


def _num(x, fmt=".6g"):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


class RunRecord:
    # уся історія одного запуску (не обмежена буфером графіків) і що з ним відбувалось

    def __init__(self, mode, channels, p, port=None, history_s=HISTORY_S):
        # channels: [(назва, тип "nn"/"fixed")] як у CHANNELS
        self.mode = mode
        self.kinds = [kind for _, kind in channels]
        self.rows = deque()  # кортежі DataBuffer.add (t, sp, pvs, us, gains, ai_time, mses)
        self.history_s = history_s
        self.dropped = 0  # скільки найстаріших точок відкинуто через ліміт
        self.started = datetime.now()
        self.meta = {"started": self.started.isoformat(timespec="seconds"), "mode": mode,
                     "controllers": [name for name, _ in channels],
                     "params": {k: p[k] for k in PARAM_KEYS if k in p}, "changes": []}
        if port:
            self.meta["port"] = {"name": port["name"], "baudrate": port["baudrate"],
                                 "device": port.get("device_info", "")}

    def default_name(self):
        # РРРРММДД_ГГХХСС_<режим>_<регулятор> за часом пуску
        kind = "compare" if len(self.kinds) > 1 else self.kinds[0]
        return f"{self.started:%Y%m%d_%H%M%S}_{self.mode}_{kind}"

    def add(self, rows):
        self.rows.extend(rows)
        if not self.rows:
            return
        oldest = self.rows[-1][0] - self.history_s  # ковзне вікно: керування не зупиняється, пам'ять не росте
        while self.rows[0][0] < oldest:
            self.rows.popleft()
            self.dropped += 1

    def change(self, t, values):
        # зміна параметрів на паузі: що і коли
        self.meta["changes"].append({"t_s": round(t, 6), "values": values})

    def finish(self, finished, error):
        self.meta.update(finished=datetime.now().isoformat(timespec="seconds"), stopped_by_time=finished,
                         error=error)

    def save_csv(self, path):
        _makedirs(path)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for t, sp, pvs, us, gains, ai_time, mses in self.rows:
                for c, kind in enumerate(self.kinds):
                    kp, ki, kd = gains[c]
                    w.writerow([format(t, ".6f"), self.mode, kind, _num(sp), _num(pvs[c]), _num(sp - pvs[c]),
                                _num(us[c]), _num(kp), _num(ki), _num(kd), _num(mses[c]),
                                _num(ai_time * 1000) if kind == "nn" else ""])
        return len(self.rows) * len(self.kinds)

    def save_json(self, path):
        # параметри, зміни на паузі, підсумок; дані — у CSV
        _makedirs(path)
        meta = dict(self.meta, points=len(self.rows), history_limit_s=self.history_s, dropped_points=self.dropped,
                    t_start_s=round(self.rows[0][0], 6) if self.rows else 0.0,
                    t_end_s=round(self.rows[-1][0], 6) if self.rows else 0.0,
                    saved=datetime.now().isoformat(timespec="seconds"))
        meta.setdefault("finished", None)  # ще триває (збережено на паузі)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


def _makedirs(path):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)


def read_csv(path):
    # CSV експерименту → {регулятор: {стовпчик: список значень}}
    data = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [k for k in COLUMNS if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{os.path.basename(path)}: це не CSV запуску, немає стовпчиків {', '.join(missing)}")
        for row in reader:
            cols = data.setdefault(row["controller"], {k: [] for k in COLUMNS})
            for k in COLUMNS:
                v = row[k]
                cols[k].append(v if k in ("mode", "controller") else (float(v) if v != "" else math.nan))
    return data
