# Етап 4
import math
import os
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.transforms import offset_copy
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from pid_models import load_defaults
from serial_link import (SerialLink, describe_port, driver_settings, DRIVER_DEFAULTS, PARITY_NAMES, FLOW_NAMES)
from control_loop import CHANNELS, BUFFER_S
from loop_process import LoopProcess
from csv_logger import RESULTS_DIR, HISTORY_HOURS
import compare_csv

MODES = {"Моделювання": "sim", "Реальний об'єкт": "real"}
KINDS = {"ПІД з НМ": "nn", "Фіксований ПІД": "fixed", "Порівняння": "compare"}
STATUS_COLORS = {SerialLink.OFF: "gray40", SerialLink.OK: "green4",
                 SerialLink.ERROR: "red3", SerialLink.TIMEOUT: "dark orange"}
LINE_COLORS = {"ПІД з НМ": "tab:blue", "Фіксований ПІД": "tab:orange"}
GAIN_COLORS = ["tab:green", "tab:purple", "tab:brown"]

# параметри НМ для кнопки скидання (оптимальні з етапу 2)
AI_KEYS = ["hidden", "lr", "momentum", "seed", "Kp_min", "Kp_max", "Ki_min", "Ki_max", "Kd_min", "Kd_max",
           "Kp_nn", "Ki_nn", "Kd_nn"]
SIM_KEYS = ["K", "T1", "T2", "dt", "SP", "lim", "time", "rt_tol"]  # кнопка «Скинути моделювання»
INT_KEYS = {"hidden", "seed"}
MAX_HIDDEN = 1000  # більше нейронів не встигає за кроком і марно займає пам'ять
START_ONLY = {"dt", "hidden", "seed"}  # змінюються лише перед пуском

# групи полів: (ключ, підпис)
SIM_FIELDS = [("K", "K"), ("T1", "T1, с"), ("T2", "T2, с"), ("dt", "dt, с"), ("SP", "Уставка SP"), ("lim", "lim"),
              ("time", "Час, с")]  # 0 або порожньо: без автозупинки
AI_FIELDS = [("hidden", "Нейронів"), ("lr", "lr"), ("momentum", "momentum"), ("seed", "seed")]
LABELS = dict(SIM_FIELDS + AI_FIELDS + [("rt_tol", "Допуск, мс"), ("Kp", "Kp фікс."), ("Ki", "Ki фікс."), ("Kd", "Kd фікс."),
                                        ("Kp_nn", "Kp НМ"), ("Ki_nn", "Ki НМ"), ("Kd_nn", "Kd НМ"),
                                        ("Kp_min", "Kp min"), ("Kp_max", "Kp max"), ("Ki_min", "Ki min"),
                                        ("Ki_max", "Ki max"), ("Kd_min", "Kd min"), ("Kd_max", "Kd max")])


REFRESH_S = 0.1  # період оновлення вікна, с
PLOT_LAG_LIMIT = 0.5  # графік відстає більше: проміжні кадри пропускаються, одразу повне перемальовування, с
PANEL_WRAP = 185  # ширина тексту у вузькій лівій колонці, px
NEWLINE_NAMES = {"LF": "LF (\\n)", "CRLF": "CRLF (\\r\\n)", "CR": "CR (\\r)"}

# графіки в розділі масштабу: (ключ, підпис)
SCALE_ROWS = [("pv", "Вихід PV"), ("u", "Керування u"), ("k", "Коефіцієнти"), ("t", "Час НМ, мс"),
              ("mse", "MSE"), ("x", "Час, с")]

# тексти спливаючих підказок біля заголовків розділів
INFO = {
    "mode": "Моделювання: об'єкт K/((T1·s+1)(T2·s+1)) рахується в програмі в реальному часі.\n"
            "Реальний об'єкт: регулятор керує двигуном через COM-порт.",
    "kind": "ПІД з НМ: нейромережа на кожному кроці підлаштовує Kp, Ki, Kd у заданих межах.\n"
            "Фіксований ПІД: коефіцієнти сталі.\n"
            "Порівняння: обидва регулятори одночасно на однакових моделях (лише моделювання).",
    "port": "Зв'язок з двигуном.\n"
            "Підключити: відкрити порт і перевірити відповідь двигуна.\n"
            "Знайти двигун: перебрати вільні порти.\n"
            "Драйвер: формат кадру, керування потоком, кінець рядка, тайм-аути.\n"
            "Протокол: програма надсилає \"SP,u\", двигун відповідає PV.",
    "sim": "K, T1, T2: модель об'єкта; dt: крок розрахунку.\n"
           "SP: уставка; lim: обмеження керування ±lim.\n"
           "Час: автозупинка, порожньо означає без неї.\n"
           "SP, lim і Час діють і для реального об'єкта.\n"
           "Синхронізація з реальним часом: кожен крок у свій момент dt; якщо цикл відстає більше "
           "за допуск (або об'єкт не відповів), керування зупиняється з помилкою. Кроки не пропускаються "
           "в жодному режимі; без синхронізації відставання просто доганяється.\n"
           "«Скинути моделювання»: усі поля розділу і синхронізація як у .pid3_defaults "
           "(на паузі dt і синхронізація не змінюються).",
    "ai": "Нейронів: розмір прихованого шару; lr: швидкість навчання;\n"
          "momentum: інерція оновлень; seed: початкові ваги.\n"
          "Межі: діапазон, у якому НМ змінює Kp, Ki, Kd.",
    "nn_gains": "Стартові Kp, Ki, Kd для НМ. На паузі тут поточні значення; "
                "змінені застосовуються кнопкою «Застосувати» або «Продовжити».",
    "fixed": "Сталі коефіцієнти звичайного ПІД. На паузі їх можна змінити й застосувати.",
    "scale": "Межі осей. Змінюються на паузі або до пуску, діють одразу.\n"
             "Авто: межі за даними з запасом; змінюються, коли дані виходять за край.\n"
             "Введене min або max вимикає Авто для цього графіка.\n"
             f"Вікно: ширина осі часу в Авто для звичайного розміру вікна; на ширшому графіку "
             f"пропорційно більше. Вісь зсувається стрибками на 25% (історія до {BUFFER_S:g} с).\n"
             "Лупа й переміщення на панелі графіка теж переносять межі сюди.",
    # вікно «Збереження і порівняння»; написано з допомогою ШІ
    "save": "CSV, JSON і SVG: на паузі й після зупинки, поки запуск на екрані.\n"
            "CSV: уся історія з першої точки, а не лише видима на графіку\n"
            f"(у пам'яті до {HISTORY_HOURS:g} год; у довшому запуску — останні {HISTORY_HOURS:g} год).\n"
            "JSON: параметри запуску, зміни на паузі (що і коли), підсумок.\n"
            "SVG: увесь запуск, кожна точка, як у CSV; відкривається браузером.\n"
            "Тягнеться в ширину за тривалістю (сталий масштаб, ~2 с на дюйм):\n"
            "гортайте вбік, збільшуйте Ctrl+колесо. ~60 МБ на годину на регулятор.\n"
            f"УВАГА: SVG запуску на {HISTORY_HOURS:g} год (до ~600 МБ) може створюватися\n"
            "декілька хвилин, і весь цей час вікно не відповідає. Керування\n"
            "не страждає (зберігати можна лише на паузі або після стопу).\n"
            "Файли пропонуються в теці results з ім'ям за часом пуску.",
    "compare": "Обрати по черзі два CSV, збережені цією програмою.\n"
               "PV і SP, u, коефіцієнти НМ і похибка накладаються на спільні осі.\n"
               "Результат — SVG з кожною точкою, завширшки за тривалістю запуску;\n"
               "відкривається браузером, гортається вбік і збільшується.\n"
               "Після збереження показуються перерегулювання, наростання,\n"
               "встановлення і IAE кожного регулятора.\n"
               f"УВАГА: порівняння CSV на {HISTORY_HOURS:g} год може створюватися декілька хвилин\n"
               "(найдовше — читання CSV), і весь цей час вікно не відповідає;\n"
               "SVG виходить до ~1,2 ГБ і в браузері може не відкритися.",
    "frame": "Має збігатися з налаштуваннями пристрою.\n"
             "Біти даних, парність, стоп-біти: формат одного символу (типово 8N1).",
    "flow": "Керування потоком: хто і як призупиняє передачу.\n"
            "RTS/CTS, DSR/DTR: апаратне, лініями порту; XON/XOFF: програмне, символами.\n"
            "DTR, RTS: стан ліній після відкриття, якщо ними не керує потік.",
    "exchange": "Кінець рядка: чим закінчується кожне повідомлення (прийом розуміє будь-який).\n"
                "Період обміну: як часто надсилається u.\n"
                "Тайм-аут відповіді: скільки чекати PV; тайм-аут запису: скільки чекати відправлення.",
}


def fmt(key, value):
    if key == "time":
        return f"{value:g}" if isinstance(value, float) and value > 0 else ""
    return f"{int(value)}" if key in INT_KEYS else f"{value:g}"


def parse_float(text):
    value = float(text.strip().replace(",", "."))
    if not math.isfinite(value):  # nan і inf; зроблено з ШІ
        raise ValueError("потрібне скінченне число")
    return value


class InfoTip:
    # значок ⓘ: підказка при наведенні або натисканні

    def __init__(self, parent, text):
        self.text = text
        self.tip = None
        self._job = None
        bg = ttk.Style().lookup("TFrame", "background") or None
        self.label = tk.Label(parent, text="ⓘ", fg="#1f6fb2", bg=bg, cursor="question_arrow",
                              font=("Segoe UI", 10, "bold"), padx=0, pady=0, bd=0)
        self.label.bind("<Enter>", self._schedule)
        self.label.bind("<Leave>", self.hide)
        self.label.bind("<Button-1>", self.show)

    def _schedule(self, _event=None):
        self._cancel()
        self._job = self.label.after(300, self.show)

    def _cancel(self):
        if self._job is not None:
            self.label.after_cancel(self._job)
            self._job = None

    def show(self, _event=None):
        self._cancel()
        if self.tip is not None:
            return
        self.tip = tk.Toplevel(self.label)
        self.tip.wm_overrideredirect(True)
        self.tip.attributes("-topmost", True)
        tk.Label(self.tip, text=self.text, justify=tk.LEFT, wraplength=330, bg="#ffffe8", fg="black",
                 relief=tk.SOLID, bd=1, padx=8, pady=6).pack()
        x = self.label.winfo_rootx() + self.label.winfo_width() + 6
        y = self.label.winfo_rooty()
        self.tip.update_idletasks()
        y = min(y, self.label.winfo_screenheight() - self.tip.winfo_height() - 50)  # не нижче екрана
        self.tip.geometry(f"+{x}+{y}")

    def hide(self, _event=None):
        self._cancel()
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class Toolbar(NavigationToolbar2Tk):
    # панель matplotlib; «Додому» вмикає Авто для всіх графіків
    toolitems = [item for item in NavigationToolbar2Tk.toolitems if item[0] != "Subplots"]

    def __init__(self, canvas, window, on_home):
        self.on_home = on_home
        super().__init__(canvas, window, pack_toolbar=False)

    def home(self, *args):
        self.on_home()


def section(parent, title, info, padding=6):
    # розділ із заголовком і значком ⓘ справа від назви
    box = ttk.LabelFrame(parent, padding=padding)
    head = ttk.Frame(box)
    ttk.Label(head, text=title, style="TLabelframe.Label").pack(side=tk.LEFT)
    InfoTip(head, info).label.pack(side=tk.LEFT, padx=(4, 0))
    box.configure(labelwidget=head)
    return box


class App(tk.Tk):

    def __init__(self, p):
        super().__init__()
        self.title("Адаптивний ПІД-регулятор з нейромережею")
        self.geometry("1450x880")
        self.p = p
        p.setdefault("realtime", True)  # строга синхронізація з реальним часом (типово в .pid3_defaults)
        p.setdefault("rt_tol", 20.0)  # допустиме відставання, мс
        self.defaults = dict(p)  # для кнопки скидання НМ
        self.link = SerialLink(driver_settings(p))
        self.driver_win = None  # вікно параметрів драйвера
        self.files_win = None  # вікно збереження і порівняння
        self.scale = {}  # розділ масштабу: ключ графіка -> змінні
        self._syncing = False  # поля масштабу змінює програма, а не людина
        self._fresh = set()  # графіки, для яких Авто щойно ввімкнено: межі без запасу з минулого
        self._bg = None  # фон для blitting: усе, крім ліній
        self._ref_w = None  # ширина графіка в пікселях при звичайному розмірі вікна
        self.panel_visible = True  # ліва панель показана
        self.loop = None
        self._shown_t = None  # модельний час найновішої точки на графіку
        self.plot_catchups = 0  # скільки разів графік наздоганяв
        self.info_notes = []  # рядки під даними: зупинка, помилка, збережені файли
        self.vars = {}
        self.entry_widgets = {}
        self.state = "stopped"  # stopped / running / paused
        self.snapshot = {}  # поля в момент паузи
        self.search_thread = None  # пошук двигуна
        self.start_after_search = False  # пуск після пошуку
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        left = self.left_panel = ttk.Frame(self, padding=(8, 8, 8, 8))
        left.pack(side=tk.LEFT, fill=tk.Y)
        cols = ttk.Frame(left)
        cols.pack(side=tk.TOP, fill=tk.X)
        col_a = self.col_a = ttk.Frame(cols, padding=(0, 0, 4, 0))
        col_a.pack(side=tk.LEFT, fill=tk.Y)
        col_b = ttk.Frame(cols, padding=(4, 0, 0, 0))
        col_b.pack(side=tk.LEFT, fill=tk.Y)
        right = self.right_panel = ttk.Frame(self, padding=(0, 8, 8, 8))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_run_panel(col_a)
        self._build_settings_panel(col_b)
        self.vars["dt"].trace_add("write", lambda *_: self._update_dt_line())
        # розкладка constrained: поля підганяються при кожній зміні розміру
        self.fig = Figure(figsize=(8, 6), dpi=100, layout="constrained")
        self.fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.02)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        bottom = self.bottom = ttk.Frame(right)  # під графіками: масштаб (і пуск, якщо панель схована)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        self._build_scale_panel(bottom)
        self._build_run_buttons()
        self._place_run_buttons()
        bar = ttk.Frame(right)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.panel_btn = ttk.Button(bar, text="◀ Сховати панель", command=self.toggle_panel)
        self.panel_btn.pack(side=tk.LEFT, padx=(0, 8))
        # панель matplotlib: лупа, переміщення, скидання
        self.toolbar = Toolbar(self.canvas, bar, on_home=self.scale_all_auto)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_plot_press)
        self.canvas.mpl_connect("button_release_event", self._on_plot_release)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("resize_event", lambda _e: self.after_idle(self._after_resize))
        self._setup_axes(KINDS[self.kind_var.get()], self.p["lim"])
        self._next_refresh = time.perf_counter() + REFRESH_S
        self._refresh_job = self.after(int(REFRESH_S * 1000), self._refresh)
        self._measure_job = self.after(500, self._measure_ref)

    def _measure_ref(self):
        # ширина графіка у звичайному вікні, коли розкладка вже усталилася
        self.update_idletasks()
        self.canvas.draw()
        self._ref_w = self.ax_pv.bbox.width

    # режим, регулятор, COM-порт, пуск
    def _build_run_panel(self, parent):
        box = section(parent, "Режим", INFO["mode"])
        box.pack(fill=tk.X, pady=4)
        self.mode_var = tk.StringVar(value="Моделювання")
        self.radios = []
        for name in MODES:
            self.radios.append(ttk.Radiobutton(box, text=name, value=name, variable=self.mode_var,
                                               command=self._mode_changed))
            self.radios[-1].pack(anchor=tk.W)

        box = section(parent, "Регулятор", INFO["kind"])
        box.pack(fill=tk.X, pady=4)
        self.kind_var = tk.StringVar(value="ПІД з НМ")
        self.kind_radios = {}
        for name in KINDS:
            self.kind_radios[name] = ttk.Radiobutton(box, text=name, value=name, variable=self.kind_var,
                                                     command=self._kind_changed)
            self.kind_radios[name].pack(anchor=tk.W)
            self.radios.append(self.kind_radios[name])
        self.kind_hint = ttk.Label(box, text="", wraplength=PANEL_WRAP, foreground="gray30")
        self.kind_hint.pack(anchor=tk.W)

        box = section(parent, "COM-порт", INFO["port"])
        box.pack(fill=tk.X, pady=4)
        # усе в один стовпчик, щоб колонка була вузькою
        ttk.Label(box, text="Порт").grid(row=0, column=0, sticky=tk.W)
        self.port_var = tk.StringVar(value=str(self.p["port"]))
        # випадний список на 140 px ширший за поле: довгі підписи портів видно повністю
        ttk.Style().configure("Port.TCombobox", postoffset=(0, 0, 140, 0))
        self.port_box = ttk.Combobox(box, textvariable=self.port_var, width=24, style="Port.TCombobox")
        self.port_box.grid(row=1, column=0, sticky=tk.EW)
        ttk.Label(box, text="Швидкість, бод").grid(row=2, column=0, sticky=tk.W, pady=(4, 0))
        self.baud_var = tk.StringVar(value=f"{int(self.p['baudrate'])}")
        ttk.Combobox(box, textvariable=self.baud_var, width=24,
                     values=["9600", "19200", "38400", "57600", "115200"]).grid(row=3, column=0, sticky=tk.EW)
        self.port_buttons = [
            ttk.Button(box, text="Підключити", command=self.connect),
            ttk.Button(box, text="Відключити", command=self.disconnect),
            ttk.Button(box, text="Знайти двигун", command=self.search_motor),
            ttk.Button(box, text="Драйвер…", command=self.open_driver_dialog),
            ttk.Button(box, text="Оновити список", command=self.refresh_ports)]
        for row, btn in enumerate(self.port_buttons, start=4):
            btn.grid(row=row, column=0, sticky=tk.EW, pady=(6 if row == 4 else 2, 0))
        self.status_label = tk.Label(box, text=SerialLink.OFF, fg=STATUS_COLORS[SerialLink.OFF],
                                     font=("TkDefaultFont", 11, "bold"))
        self.status_label.grid(row=9, column=0, sticky=tk.W, pady=(6, 0))
        self.status_msg = ttk.Label(box, text="", wraplength=PANEL_WRAP, foreground="gray30")
        self.status_msg.grid(row=10, column=0, sticky=tk.W)
        self.scan_msg = ttk.Label(box, text="", wraplength=PANEL_WRAP, foreground="gray30")
        self.scan_msg.grid(row=11, column=0, sticky=tk.W, pady=(4, 0))
        box.columnconfigure(0, weight=1)
        self.refresh_ports()

        self.info_var = tk.StringVar(value="Зупинено")
        self.info_label = ttk.Label(parent, textvariable=self.info_var, justify=tk.LEFT, wraplength=PANEL_WRAP)
        self.info_label.pack(anchor=tk.W, pady=(6, 0))
        self._apply_mode_rules()

    # налаштування
    def _entry(self, parent, key, row, col, width=7):
        var = tk.StringVar(value=fmt(key, self.p.get(key, "")))
        entry = ttk.Entry(parent, textvariable=var, width=width)
        entry.grid(row=row, column=col, padx=(4, 8), pady=1)
        self.vars[key] = var
        self.entry_widgets[key] = entry

    def _pairs(self, parent, fields):
        # по два поля в рядку
        for i, (key, label) in enumerate(fields):
            row, col = divmod(i, 2)
            ttk.Label(parent, text=label).grid(row=row, column=2 * col, sticky=tk.W)
            self._entry(parent, key, row, 2 * col + 1)
        return (len(fields) + 1) // 2

    def _gain_row(self, parent, keys):
        # Kp, Ki, Kd в рядок
        for col, (key, name) in enumerate(zip(keys, ["Kp", "Ki", "Kd"])):
            ttk.Label(parent, text=name).grid(row=0, column=col)
            self._entry(parent, key, 1, col)

    def _build_settings_panel(self, parent):
        box = section(parent, "Моделювання", INFO["sim"])
        box.pack(fill=tk.X, pady=4)
        rows = self._pairs(box, SIM_FIELDS)
        self.realtime_var = tk.BooleanVar(value=bool(self.p["realtime"]))
        self.realtime_check = ttk.Checkbutton(box, text="Синхронізація з реальним часом",
                                              variable=self.realtime_var)
        self.realtime_check.grid(row=rows, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        ttk.Label(box, text=LABELS["rt_tol"]).grid(row=rows + 1, column=0, sticky=tk.W)
        self._entry(box, "rt_tol", rows + 1, 1)
        self.sim_reset_btn = ttk.Button(parent, text="Скинути моделювання", command=self.reset_sim)
        self.sim_reset_btn.pack(fill=tk.X, pady=(2, 6))

        box = section(parent, "Налаштування НМ", INFO["ai"])
        box.pack(fill=tk.X, pady=4)
        rows = self._pairs(box, AI_FIELDS)
        ttk.Label(box, text="Межі").grid(row=rows, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(box, text="min").grid(row=rows, column=1, pady=(6, 0))
        ttk.Label(box, text="max").grid(row=rows, column=3, pady=(6, 0))
        for i, g in enumerate(["Kp", "Ki", "Kd"]):
            ttk.Label(box, text=g).grid(row=rows + 1 + i, column=0, sticky=tk.W)
            self._entry(box, f"{g}_min", rows + 1 + i, 1)
            self._entry(box, f"{g}_max", rows + 1 + i, 3)

        box = section(parent, "ПІД з НМ, коефіцієнти", INFO["nn_gains"])
        box.pack(fill=tk.X, pady=4)
        self._gain_row(box, ["Kp_nn", "Ki_nn", "Kd_nn"])

        self.reset_btn = ttk.Button(parent, text="Скинути НМ", command=self.reset_ai)
        self.reset_btn.pack(fill=tk.X, pady=(2, 6))

        box = section(parent, "Фіксований ПІД", INFO["fixed"])
        box.pack(fill=tk.X, pady=4)
        self._gain_row(box, ["Kp", "Ki", "Kd"])

        self.apply_btn = ttk.Button(parent, text="Застосувати",
                                    command=self.apply_changes, state=tk.DISABLED)
        self.apply_btn.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(parent, text="dt, нейрони, seed: лише до пуску",
                  foreground="gray30").pack(anchor=tk.W, pady=(4, 0))

    # графіки
    def _setup_axes(self, kind, lim):
        # кількість графіків: НМ 4, фіксований 3, порівняння 4
        names = [name for name, _ in CHANNELS[kind]]
        self.plot_lim = lim
        self.fig.clear()
        has_k = kind in ("nn", "compare")
        ratios = [3, 2, 3, 2] if has_k else [3, 2, 2]
        gs = self.fig.add_gridspec(len(ratios), 1, height_ratios=ratios)
        self.ax_pv = self.fig.add_subplot(gs[0])
        self.ax_u = self.fig.add_subplot(gs[1], sharex=self.ax_pv)
        self.ax_k = self.fig.add_subplot(gs[2], sharex=self.ax_pv) if has_k else None
        self.ax_mse = self.fig.add_subplot(gs[-1], sharex=self.ax_pv)
        self.ax_t = self.ax_k.twinx() if has_k else None

        self.sp_line, = self.ax_pv.plot([], [], "r--", label="SP")
        self.pv_lines, self.u_lines, self.mse_lines = [], [], []
        for name in names:
            color = LINE_COLORS[name]
            self.pv_lines.append(self.ax_pv.plot([], [], color=color, label=f"PV, {name}")[0])
            self.u_lines.append(self.ax_u.plot([], [], color=color, lw=1.3, label=f"u, {name}")[0])
            self.mse_lines.append(self.ax_mse.plot([], [], color=color, label=f"MSE, {name}")[0])
        for sign in (1, -1):
            self.ax_u.axhline(sign * lim, color="k", ls=":", lw=1, label="±lim" if sign > 0 else None)
        self.ax_u.set_ylim(-1.15 * lim, 1.15 * lim)

        self.gain_lines = {}  # лінії Kp, Ki, Kd по каналах
        if has_k:
            for c, name in enumerate(names):
                fixed = name == "Фіксований ПІД"
                style = dict(ls="--", marker="o", ms=4, markevery=50) if fixed else dict(ls="-")
                suffix = "фікс." if fixed else "НМ"
                self.gain_lines[c] = [self.ax_k.plot([], [], color=col, label=f"{g} {suffix}", **style)[0]
                                      for g, col in zip(["Kp", "Ki", "Kd"], GAIN_COLORS)]
            self.time_line, = self.ax_t.plot([], [], color="0.55", lw=1, alpha=0.8, label="час НМ")
            # крок керування для порівняння з часом НМ
            dt_ms = self._step_dt() * 1000
            self.dt_line = self.ax_t.axhline(dt_ms, color="tab:red", ls="--", lw=1.2, label=f"dt = {dt_ms:g} мс")
            self.ax_t.set_ylabel("час НМ, мс")
            self.ax_k.set_title("Коефіцієнти ПІД і час роботи НМ на кроці")
            self.ax_k.set_ylabel("Значення")
            self._k_legend()

        # лінії даних малюються окремо від фону (blitting)
        self.anim_lines = [self.sp_line] + self.pv_lines + self.u_lines + self.mse_lines
        self.anim_lines += [line for lines in self.gain_lines.values() for line in lines]
        if has_k:
            self.anim_lines.append(self.time_line)
        for line in self.anim_lines:
            line.set_animated(True)
        self._bg = None

        self.ax_pv.set_title("Вихід системи")
        self.ax_u.set_title("Сигнал керування")
        self.ax_mse.set_title("MSE від початку роботи (логарифмічна шкала)")
        self.ax_mse.set_yscale("log")
        self.ax_mse.set_ylim(1, 1e4)  # додатні межі для log-шкали
        self.ax_pv.set_xlim(0, self._window())
        self.ax_pv.set_ylim(*self._limits([], include=(0.0, self.p["SP"])))
        if has_k:
            k_top = max(self.p[f"{g}{s}"] for g in ("Kp", "Ki", "Kd") for s in ("", "_max"))
            self.ax_k.set_ylim(0, 1.15 * k_top)
            self.ax_t.set_ylim(0, 1.5 * dt_ms)
        self.ax_mse.set_xlabel("Час (с)")
        for ax in (self.ax_pv, self.ax_u, self.ax_k, self.ax_mse):
            if ax is not None:
                ax.grid(True)
                if ax is not self.ax_k:
                    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), borderaxespad=0, fontsize=8,
                              bbox_transform=offset_copy(ax.transAxes, fig=self.fig, x=48, y=0, units="points"))
        for ax in (self.ax_pv, self.ax_u, self.ax_k, self.ax_t):
            if ax is not None:
                ax.ticklabel_format(useOffset=False)  # без зсуву осі
        self.ax_mse.ticklabel_format(axis="x", useOffset=False)
        # межі без даних: для режиму Авто до першої точки
        self.home_lims = {key: ax.get_ylim() for key, ax in self._scale_axes().items() if ax is not None}
        self._update_scale_state()
        self._fresh = set(self.scale)
        self._apply_limits(None)
        self.toolbar.update()  # нова домашня точка
        self.canvas.draw_idle()

    def _apply_mode_rules(self):
        # через COM-порт лише один регулятор
        real = MODES[self.mode_var.get()] == "real"
        if real and KINDS[self.kind_var.get()] == "compare":
            self.kind_var.set("ПІД з НМ")
            self._kind_changed()
        if self.state == "stopped":
            self.kind_radios["Порівняння"].config(state=tk.DISABLED if real else tk.NORMAL)
        self.kind_hint.config(text="COM-порт: один регулятор" if real else "")

    def _mode_changed(self):
        self._apply_mode_rules()
        self._update_dt_line()

    def _k_legend(self):
        # спільна легенда коефіцієнтів і часу НМ, праворуч від осі часу НМ (зсув у пунктах)
        h1, l1 = self.ax_k.get_legend_handles_labels()
        h2, l2 = self.ax_t.get_legend_handles_labels()
        self.ax_k.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1, 1), borderaxespad=0, fontsize=8,
                         bbox_transform=offset_copy(self.ax_k.transAxes, fig=self.fig, x=48, y=0, units="points"))

    def _step_dt(self):
        # крок керування: dt моделювання або період обміну з COM-портом
        if MODES[self.mode_var.get()] == "real":
            return self.p["dt_real"]
        try:
            dt = parse_float(self.vars["dt"].get())
        except ValueError:
            return self.p["dt"]
        return dt if dt > 0 else self.p["dt"]

    def _update_dt_line(self):
        # нове значення dt до пуску (режим або період обміну змінено)
        if self.ax_t is None or self.state != "stopped":
            return
        dt_ms = self._step_dt() * 1000
        self.dt_line.set_ydata([dt_ms, dt_ms])
        self.dt_line.set_label(f"dt = {dt_ms:g} мс")
        self._k_legend()
        self.home_lims["t"] = (0.0, 1.5 * dt_ms)
        self._fresh.add("t")
        self._scale_changed()

    def _kind_changed(self):
        if self.state == "stopped":
            try:
                lim = float(self.vars["lim"].get().replace(",", "."))
            except ValueError:
                lim = self.p["lim"]
            self.loop = None  # дані минулого запуску мають інші канали
            self._setup_axes(KINDS[self.kind_var.get()], lim)

    # дії кнопок
    def _read_entries(self):
        values = {}
        for key, var in self.vars.items():
            text = var.get().strip().replace(",", ".")  # зроблено з ШІ
            if key == "time" and text == "":
                values[key] = 0.0
                continue
            try:
                values[key] = int(text) if key in INT_KEYS else float(text)
            except ValueError:
                raise ValueError(f"{LABELS[key]}: потрібне {'ціле ' if key in INT_KEYS else ''}число")
            if not math.isfinite(values[key]):  # nan, inf, 1e400 проходили б перевірки «> 0»; зроблено з ШІ
                raise ValueError(f"{LABELS[key]}: потрібне скінченне число")
        # граничні значення, знайдені тестуванням (tests/test_params.py); зроблено з ШІ
        if not 0 <= values["seed"] < 2 ** 63:
            raise ValueError(f"{LABELS['seed']}: ціле від 0 до 2^63−1")
        if values["hidden"] > MAX_HIDDEN:
            raise ValueError(f"{LABELS['hidden']}: не більше {MAX_HIDDEN}")
        if not 0 <= values["momentum"] < 1:
            raise ValueError(f"{LABELS['momentum']}: потрібно 0 ≤ momentum < 1")
        if values["time"] < 0:
            raise ValueError("Час не може бути від'ємним")
        if values["rt_tol"] < 0:
            raise ValueError("Допуск не може бути від'ємним")
        values["realtime"] = self.realtime_var.get()
        for key in ("T1", "T2", "dt", "lim", "lr", "hidden"):
            if values[key] <= 0:
                raise ValueError(f"{LABELS[key]} має бути більше нуля")
        for g in ("Kp", "Ki", "Kd"):
            lo, hi = values[f"{g}_min"], values[f"{g}_max"]
            if not 0 <= lo < hi:
                raise ValueError(f"Межі {g}: потрібно 0 ≤ min < max")
            if not lo <= values[f"{g}_nn"] <= hi:
                raise ValueError(f"Стартовий {g} НМ поза межами {lo:g}..{hi:g}")
        return values

    def _ai_changed(self):
        for key in AI_KEYS:
            value = self.defaults[key]
            try:
                if float(self.vars[key].get().replace(",", ".")) != value:
                    return True
            except ValueError:
                return True
        return False

    def reset_ai(self):
        for key in AI_KEYS:
            self.vars[key].set(fmt(key, self.defaults[key]))

    def _update_reset_buttons(self):
        # кнопка скидання доступна, коли не йде запуск і є що скидати
        idle = self.state != "running"
        self.reset_btn.config(state=tk.NORMAL if idle and self._ai_changed() else tk.DISABLED)
        self.sim_reset_btn.config(state=tk.NORMAL if idle and self._sim_changed() else tk.DISABLED)

    def _sim_keys(self):
        # поля моделювання, які зараз можна змінити: на паузі dt лише показується
        return [k for k in SIM_KEYS if self.state == "stopped" or k not in START_ONLY]

    def _sim_changed(self):
        for key in self._sim_keys():
            text = self.vars[key].get().strip().replace(",", ".")
            try:
                if (float(text) if text else 0.0) != self.defaults[key]:
                    return True
            except ValueError:
                return True
        return self.state == "stopped" and self.realtime_var.get() != bool(self.defaults["realtime"])

    def reset_sim(self):
        # базові параметри моделювання з .pid3_defaults
        for key in self._sim_keys():
            self.vars[key].set(fmt(key, self.defaults[key]))
        if self.state == "stopped":  # синхронізація змінюється лише до пуску
            self.realtime_var.set(bool(self.defaults["realtime"]))

    def _set_state(self, state):
        # кнопки й поля залежно від стану
        self.state = state
        self.start_btn.config(text="Продовжити" if state == "paused" else "Пуск",
                              state=tk.DISABLED if state == "running" else tk.NORMAL)
        self.pause_btn.config(state=tk.NORMAL if state == "running" else tk.DISABLED)
        self.stop_btn.config(state=tk.DISABLED if state == "stopped" else tk.NORMAL)
        self.apply_btn.config(state=tk.NORMAL if state == "paused" else tk.DISABLED)
        for key, entry in self.entry_widgets.items():
            editable = state == "stopped" or (state == "paused" and key not in START_ONLY)
            entry.config(state=tk.NORMAL if editable else tk.DISABLED)
        for radio in self.radios + [self.realtime_check]:  # синхронізація теж лише до пуску
            radio.config(state=tk.NORMAL if state == "stopped" else tk.DISABLED)
        self._update_scale_state()
        if state == "stopped":
            self._apply_mode_rules()

    def start(self):
        if self.state == "paused":
            self.resume()
            return
        if self.state != "stopped":
            return
        try:
            values = self._read_entries()
        except ValueError as exc:
            messagebox.showerror("Некоректні параметри", str(exc))
            return
        mode, kind = MODES[self.mode_var.get()], KINDS[self.kind_var.get()]
        if mode == "real" and kind == "compare":
            messagebox.showerror("Порівняння", "Порівняння лише в моделюванні")
            return
        if self.search_thread is not None:
            return  # пошук ще триває
        if mode == "real" and not self.link.is_open():
            self.start_after_search = True  # не підключено, спершу пошук
            self.search_motor()
            return

        p = dict(self.p)
        p.update(values)
        # цикл керування паралельно вікну в окремому процесі; зроблено з ШІ
        port = None
        if mode == "real":  # порт переходить у процес керування, після зупинки вікно підключається знову
            port = {"name": self.link.port_name, "baudrate": self.link.ser.baudrate,
                    "settings": dict(self.link.settings), "device_info": self.link.device_info}
            self.link.disconnect()
        self.loop = LoopProcess(p, mode, kind, port)
        self._shown_t, self.plot_catchups = None, 0
        self.info_notes = []
        self._setup_axes(kind, p["lim"])
        self.loop.start()
        self._set_state("running")

    def pause(self):
        if self.state != "running":
            return
        self.loop.pause()
        gains = self.loop.nn_gains()
        if gains is not None:  # поточні коефіцієнти НМ в поля
            for key, value in zip(["Kp_nn", "Ki_nn", "Kd_nn"], gains):
                self.vars[key].set(f"{value:.4g}")
        self.snapshot = {key: var.get() for key, var in self.vars.items()}
        self._set_state("paused")
        self._update_plots(self.loop.data.snapshot())

    def resume(self):
        if self.state != "paused" or not self.apply_changes():
            return
        self.loop.resume()
        self._set_state("running")

    def stop(self, reconnect=True):
        if self.loop is not None:
            self.loop.stop()
            self.loop.join(timeout=3.0)
            port = self.loop.take_port()
            if port is not None and reconnect:  # порт повертається вікну; зроблено з ШІ
                self.link.connect(port["name"], port["baudrate"], probe=False)
                self.refresh_ports()
        self._set_state("stopped")

    def apply_changes(self):
        # параметри з полів у цикл
        if self.state != "paused":
            return False
        try:
            values = self._read_entries()
        except ValueError as exc:
            messagebox.showerror("Некоректні параметри", str(exc))
            return False
        for key in START_ONLY | {"realtime"}:
            values.pop(key, None)
        changed = any(self.vars[k].get() != self.snapshot.get(k) for k in ("Kp_nn", "Ki_nn", "Kd_nn"))
        nn_gains = (values["Kp_nn"], values["Ki_nn"], values["Kd_nn"]) if changed else None
        self.loop.apply(values, nn_gains)

        if values["lim"] != self.plot_lim:  # нові лінії ±lim
            self._setup_axes(self.loop.kind, values["lim"])
            self._update_plots(self.loop.data.snapshot())
        gains = self.loop.nn_gains()
        if gains is not None:
            for key, value in zip(["Kp_nn", "Ki_nn", "Kd_nn"], gains):
                self.vars[key].set(f"{value:.4g}")
        self.snapshot = {key: var.get() for key, var in self.vars.items()}
        return True

    def refresh_ports(self):
        # сканування портів
        if self.search_thread is not None:
            return
        try:
            ports = self.link.scan()
        except Exception as exc:
            ports = []
            self.scan_msg.config(text=f"Помилка сканування: {exc}")
        else:
            free = sum(1 for p in ports if not p["busy"])
            pairs = sum(1 for p in ports if p["com0com"])
            self.scan_msg.config(text=f"Портів: {len(ports)}, вільних {free}, com0com {pairs}"
                                 if ports else "Портів не знайдено")
        self.port_box["values"] = [describe_port(p) for p in ports]

        # вибір порту: поточний, базовий, перший вільний
        current = self._port_name()
        names = [p["device"] for p in ports]
        if current in names:
            choice = current
        elif str(self.p["port"]) in names:
            choice = str(self.p["port"])
        else:
            free = [p for p in ports if not p["busy"]]
            free.sort(key=lambda p: p["end"] != "A")  # кінець A для програми
            choice = free[0]["device"] if free else (names[0] if names else current)
        for p in ports:
            if p["device"] == choice:
                self.port_var.set(describe_port(p))
                break
        else:
            self.port_var.set(choice)

    def _port_name(self):
        # ім'я порту з підпису
        text = self.port_var.get().strip()
        return text.split()[0] if text else ""

    # пошук двигуна
    def search_motor(self):
        if self.search_thread is not None:
            return
        if self.loop is not None and self.state != "stopped" and self.loop.mode == "real":
            messagebox.showerror("COM-порт", "Спершу зупиніть роботу")
            self.start_after_search = False
            return
        for btn in self.port_buttons:
            btn.config(state=tk.DISABLED)
        self.config(cursor="watch")
        baud = self.baud_var.get()
        self.search_result = None
        self.search_thread = threading.Thread(target=self._search_worker, args=(baud,), daemon=True)
        self.search_thread.start()
        self.after(100, self._search_poll)

    def _search_worker(self, baud):
        try:
            self.search_result = self.link.autoconnect(baud)
        except Exception as exc:
            self.link._set(SerialLink.ERROR, f"помилка пошуку: {exc}")

    def _search_poll(self):
        if self.search_thread.is_alive():
            self.after(100, self._search_poll)
            return
        self.search_thread = None
        self.config(cursor="")
        for btn in self.port_buttons:
            btn.config(state=tk.NORMAL)
        start, self.start_after_search = self.start_after_search, False
        self.refresh_ports()
        if self.search_result is None:
            messagebox.showerror("Пошук двигуна", self.link.get_status()[1])
        elif start:
            self.start()

    def connect(self):
        if self.search_thread is not None:
            return
        port = self._port_name()
        if not port:
            messagebox.showerror("COM-порт", "Оберіть порт")
            return
        if self.loop is not None and self.state != "stopped" and self.loop.mode == "real":
            messagebox.showerror("COM-порт", "Спершу зупиніть роботу")
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            ok = self.link.connect(port, self.baud_var.get())
        finally:
            self.config(cursor="")
        if not ok:
            messagebox.showerror("COM-порт", self.link.get_status()[1])
        elif not self.link.device_info:
            messagebox.showwarning("COM-порт", self.link.get_status()[1])
        self.refresh_ports()

    def toggle_panel(self):
        # ліва панель ховається, графіки займають усю ширину
        self.panel_visible = not self.panel_visible
        if not self.panel_visible:
            self.left_panel.pack_forget()
            self.right_panel.config(padding=(8, 8, 8, 8))
            self.panel_btn.config(text="▶ Показати панель")
        else:
            self.left_panel.pack(side=tk.LEFT, fill=tk.Y, before=self.right_panel)
            self.right_panel.config(padding=(0, 8, 8, 8))
            self.panel_btn.config(text="◀ Сховати панель")
        self._place_run_buttons()

    # вікно параметрів драйвера COM-порту
    def open_driver_dialog(self):
        if self.driver_win is not None and self.driver_win.winfo_exists():
            self.driver_win.lift()
            return
        win = self.driver_win = tk.Toplevel(self)
        win.title("Параметри драйвера COM-порту")
        win.transient(self)
        win.resizable(False, False)
        body = ttk.Frame(win, padding=8)
        body.pack(fill=tk.BOTH)
        s = self.link.settings
        dv = self.driver_vars = {}

        def combo(box, row, label, key, names, value):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, pady=1)
            dv[key] = tk.StringVar(value=names[value])
            cb = ttk.Combobox(box, textvariable=dv[key], values=list(names.values()), state="readonly", width=22)
            cb.grid(row=row, column=1, sticky=tk.W, padx=(8, 0), pady=1)
            return cb

        def entry(box, row, label, key, value):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, pady=1)
            dv[key] = tk.StringVar(value=f"{value:g}")
            ttk.Entry(box, textvariable=dv[key], width=10).grid(row=row, column=1, sticky=tk.W, padx=(8, 0), pady=1)

        box = section(body, "Формат кадру", INFO["frame"])
        box.pack(fill=tk.X, pady=4)
        combo(box, 0, "Біти даних", "bytesize", {n: str(n) for n in (5, 6, 7, 8)}, s["bytesize"])
        combo(box, 1, "Парність", "parity", PARITY_NAMES, s["parity"])
        combo(box, 2, "Стоп-біти", "stopbits", {1: "1", 1.5: "1.5", 2: "2"}, s["stopbits"])

        box = section(body, "Керування потоком", INFO["flow"])
        box.pack(fill=tk.X, pady=4)
        flow_cb = combo(box, 0, "Потік", "flow", FLOW_NAMES, s["flow"])
        dv["dtr"], dv["rts"] = tk.BooleanVar(value=s["dtr"]), tk.BooleanVar(value=s["rts"])
        dtr_cb = ttk.Checkbutton(box, text="DTR увімкнено", variable=dv["dtr"])
        dtr_cb.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))
        rts_cb = ttk.Checkbutton(box, text="RTS увімкнено", variable=dv["rts"])
        rts_cb.grid(row=2, column=0, columnspan=2, sticky=tk.W)

        def flow_changed(_event=None):
            # лінією, якою керує потік, вручну не керують
            flow = self._driver_key("flow", FLOW_NAMES)
            dtr_cb.config(state=tk.DISABLED if flow == "dsrdtr" else tk.NORMAL)
            rts_cb.config(state=tk.DISABLED if flow == "rtscts" else tk.NORMAL)
        flow_cb.bind("<<ComboboxSelected>>", flow_changed)
        flow_changed()

        box = section(body, "Обмін", INFO["exchange"])
        box.pack(fill=tk.X, pady=4)
        combo(box, 0, "Кінець рядка", "newline", NEWLINE_NAMES, s["newline"])
        entry(box, 1, "Період обміну, с", "dt_real", self.p["dt_real"])
        entry(box, 2, "Тайм-аут відповіді, с", "timeout", self.p["timeout"])
        entry(box, 3, "Тайм-аут запису, с", "write_timeout", s["write_timeout"])

        buttons = ttk.Frame(body)
        buttons.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(buttons, text="Типові", command=self._driver_defaults).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Скасувати", command=win.destroy).pack(side=tk.RIGHT)
        ttk.Button(buttons, text="Застосувати", command=self._driver_apply).pack(side=tk.RIGHT, padx=(0, 4))
        self._driver_flow_changed = flow_changed

    def _driver_key(self, key, names):
        # ключ за підписом у списку
        text = self.driver_vars[key].get()
        return next(k for k, v in names.items() if v == text)

    def _driver_defaults(self):
        d, dv = DRIVER_DEFAULTS, self.driver_vars
        dv["bytesize"].set(str(d["bytesize"]))
        dv["parity"].set(PARITY_NAMES[d["parity"]])
        dv["stopbits"].set(f"{d['stopbits']:g}")
        dv["flow"].set(FLOW_NAMES[d["flow"]])
        dv["dtr"].set(d["dtr"])
        dv["rts"].set(d["rts"])
        dv["newline"].set(NEWLINE_NAMES[d["newline"]])
        dv["write_timeout"].set(f"{d['write_timeout']:g}")
        for key in ("dt_real", "timeout"):
            dv[key].set(f"{self.defaults[key]:g}")
        self._driver_flow_changed()

    def _driver_apply(self):
        dv = self.driver_vars
        try:
            times = {key: parse_float(dv[key].get()) for key in ("dt_real", "timeout", "write_timeout")}
        except ValueError:
            messagebox.showerror("Параметри драйвера", "Періоди й тайм-аути мають бути числами", parent=self.driver_win)
            return
        if min(times.values()) <= 0:
            messagebox.showerror("Параметри драйвера", "Періоди й тайм-аути мають бути більше нуля",
                                 parent=self.driver_win)
            return
        if self.loop is not None and self.state != "stopped" and self.loop.mode == "real":
            messagebox.showerror("Параметри драйвера", "Спершу зупиніть роботу", parent=self.driver_win)
            return
        if self.search_thread is not None:
            return
        stopbits = float(dv["stopbits"].get())
        self.link.settings = driver_settings({
            "bytesize": int(dv["bytesize"].get()), "parity": self._driver_key("parity", PARITY_NAMES),
            "stopbits": stopbits, "flow": self._driver_key("flow", FLOW_NAMES),
            "dtr": dv["dtr"].get(), "rts": dv["rts"].get(),
            "newline": self._driver_key("newline", NEWLINE_NAMES), "write_timeout": times["write_timeout"]})
        self.p["dt_real"], self.p["timeout"] = times["dt_real"], times["timeout"]
        self._update_dt_line()
        self.driver_win.destroy()
        if self.link.is_open():  # нові параметри діють після перепідключення
            self.connect()

    def disconnect(self):
        if self.search_thread is not None:
            return
        if self.loop is not None and self.state != "stopped" and self.loop.mode == "real":
            self.stop(reconnect=False)
        self.link.disconnect()

    def on_close(self):
        self.stop(reconnect=False)
        self.link.disconnect()
        for job in (self._refresh_job, self._measure_job):  # заплановане не викликається після закриття; зроблено з ШІ
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
        self.destroy()

    # оновлення кожні 100 мс
    def _refresh(self):
        status, message = self.link.get_status()
        if self.loop is not None:
            self.loop.poll()  # нові точки й статус порту з процесу керування
            if self.loop.holds_port():
                status, message = self.loop.link_status
        self.status_label.config(text=status, fg=STATUS_COLORS.get(status, "black"))
        self.status_msg.config(text=message)
        self._update_reset_buttons()
        self._update_files_window()  # CSV/JSON: пауза або стоп; зроблено з ШІ

        if self.loop is not None:
            if self.state != "paused":
                # груба синхронізація: графік відстав більше за межу — черга вже прийнята (poll),
                # проміжні кадри пропускаються, одразу повне перемальовування на останню точку
                behind = self.state == "running" and self.loop.lag(self._shown_t) > PLOT_LAG_LIMIT
                if behind:
                    self.plot_catchups += 1
                self._update_plots(self.loop.data.snapshot(), force=behind)
            if not self.loop.is_alive() and self.state != "stopped":
                self.stop()  # цикл зупинився сам
                if self.loop.finished:
                    self.info_notes.insert(0, f"Зупинка: {self.loop.t_end:g} с")
                    self._update_plots(self.loop.data.snapshot())
                elif self.loop.error:
                    self.info_notes.insert(0, self.loop.error)
                    self.info_var.set("\n".join(self.info_notes))  # якщо точок немає взагалі
                    self._update_plots(self.loop.data.snapshot())
                    messagebox.showerror("Цикл керування зупинено", self.loop.error)

        # фіксований розклад: час малювання не додається до періоду; пропущені кадри не доганяються
        now = time.perf_counter()
        self._next_refresh += REFRESH_S
        if self._next_refresh < now:
            self._next_refresh = now
        self._refresh_job = self.after(max(1, int((self._next_refresh - now) * 1000)), self._refresh)

    # розділ «Масштаб графіків»: змінюється лише на паузі або до пуску
    def _build_run_buttons(self):
        # дочірні до вікна, щоб переносити між лівою панеллю і низом графіків
        box = self.run_box = ttk.Frame(self)
        self.start_btn = ttk.Button(box, text="Пуск", command=self.start, width=13)
        self.pause_btn = ttk.Button(box, text="Пауза", command=self.pause, state=tk.DISABLED, width=13)
        self.stop_btn = ttk.Button(box, text="Стоп", command=self.stop, state=tk.DISABLED, width=13)
        for btn in (self.start_btn, self.pause_btn, self.stop_btn):
            btn.pack(fill=tk.X, pady=2)
        # збереження і порівняння — в окремому вікні; написано з допомогою ШІ
        self.files_btn = ttk.Button(box, text="Збереження…", command=self.open_files_window, width=13)
        self.files_btn.pack(fill=tk.X, pady=(8, 2))

    def open_files_window(self):
        # вікно «Збереження і порівняння»: CSV, JSON, SVG поточного запуску і порівняння двох CSV
        if self.files_win is not None and self.files_win.winfo_exists():
            self.files_win.lift()
            return
        win = self.files_win = tk.Toplevel(self)
        win.title("Збереження і порівняння")
        win.transient(self)
        win.resizable(False, False)
        body = ttk.Frame(win, padding=8)
        body.pack(fill=tk.BOTH)

        def row(box, r, text, command, hint, **kw):
            btn = ttk.Button(box, text=text, command=command, width=16, **kw)
            btn.grid(row=r, column=0, sticky=tk.EW, pady=2)
            ttk.Label(box, text=hint, foreground="gray30").grid(row=r, column=1, sticky=tk.W, padx=(8, 0))
            return btn

        box = section(body, "Поточний запуск", INFO["save"])
        box.pack(fill=tk.X, pady=4)
        self.run_label = ttk.Label(box, text="")
        self.run_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))
        self.csv_btn = row(box, 1, "Зберегти CSV", self.save_csv,
                           "усі точки: час, SP, PV, похибка, u, Kp, Ki, Kd", state=tk.DISABLED)
        self.json_btn = row(box, 2, "Зберегти JSON", self.save_json,
                            "параметри запуску і зміни на паузі", state=tk.DISABLED)
        self.svg_btn = row(box, 3, "Зберегти SVG", self.save_svg,
                           "увесь запуск, кожна точка (можна збільшувати)", state=tk.DISABLED)

        box = section(body, "Порівняння", INFO["compare"])
        box.pack(fill=tk.X, pady=4)
        row(box, 0, "Порівняти CSV…", self.compare_csv_files, "два CSV → спільний графік SVG і показники")

        ttk.Button(body, text="Закрити", command=win.destroy).pack(anchor=tk.E, pady=(6, 0))
        self._update_files_window()

    def _update_files_window(self):
        # стан кнопок і підпис запуску; викликається з _refresh
        if self.files_win is None or not self.files_win.winfo_exists():
            return
        can = self._can_save_run()
        for btn in (self.csv_btn, self.json_btn, self.svg_btn):
            btn.config(state=tk.NORMAL if can else tk.DISABLED)
        rows = len(self.loop.record.rows) if self.loop is not None else 0
        if not rows:
            text = "Запуску на екрані немає"
        else:
            state = {"running": "іде: зберегти можна на паузі або після стопу",
                     "paused": "пауза", "stopped": "зупинено"}[self.state]
            text = f"{self.loop.record.default_name()}: {rows} точок, {state}"
            if self.loop.record.dropped:  # ліміт історії (csv_logger.HISTORY_S)
                text += f"\nЗбережуться лише останні {self.loop.record.history_s / 3600:g} год"
        self.run_label.config(text=text)

    def _dialog_parent(self):
        # діалоги над вікном збереження, якщо воно відкрите
        return self.files_win if self.files_win is not None and self.files_win.winfo_exists() else self

    def _can_save_run(self):
        # є запуск на екрані, він на паузі або зупинений і має точки
        return (self.loop is not None and self.state in ("paused", "stopped")
                and len(self.loop.record.rows) > 0)

    def _ask_path(self, ext, title):
        # діалог збереження в results/, ім'я за часом пуску запуску
        os.makedirs(RESULTS_DIR, exist_ok=True)
        if self.loop is not None:
            name = self.loop.record.default_name()
        else:
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{MODES[self.mode_var.get()]}_{KINDS[self.kind_var.get()]}"
        return filedialog.asksaveasfilename(parent=self._dialog_parent(), title=title, initialdir=RESULTS_DIR,
                                            initialfile=name + ext, defaultextension=ext,
                                            filetypes=[(ext[1:].upper(), "*" + ext)])

    def _saved(self, kind, path):
        self.info_notes.append(f"{kind}: {os.path.basename(path)}")
        self.info_var.set(self.info_var.get() + f"\n{self.info_notes[-1]}")

    def save_csv(self):
        if not self._can_save_run():
            return
        path = self._ask_path(".csv", "Зберегти CSV")
        if not path:
            return
        try:
            self.loop.record.save_csv(path)
        except OSError as exc:
            messagebox.showerror("Зберегти CSV", str(exc), parent=self._dialog_parent())
            return
        self._saved("CSV", path)

    def save_json(self):
        if not self._can_save_run():
            return
        path = self._ask_path(".json", "Зберегти JSON")
        if not path:
            return
        try:
            self.loop.record.save_json(path)
        except OSError as exc:
            messagebox.showerror("Зберегти JSON", str(exc), parent=self._dialog_parent())
            return
        self._saved("JSON", path)

    def compare_csv_files(self):
        # два CSV запусків → спільний графік у SVG (кожна точка) і таблиця показників; написано з допомогою ШІ
        # УВАГА: виконується у вікні програми. Два CSV по 6 год читаються ~30–80 с, SVG пишеться ще
        # ~12–25 с (заміри), а при нестачі пам'яті (пік ~170 МБ на годину на регулятор) — декілька
        # хвилин; весь цей час вікно зависає.
        os.makedirs(RESULTS_DIR, exist_ok=True)
        paths = []
        for n in (1, 2):
            path = filedialog.askopenfilename(parent=self._dialog_parent(), title=f"Порівняти CSV: файл {n} з 2",
                                              initialdir=os.path.dirname(paths[0]) if paths else RESULTS_DIR,
                                              filetypes=[("CSV", "*.csv")])
            if not path:
                return
            paths.append(path)
        stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        out = filedialog.asksaveasfilename(parent=self._dialog_parent(), title="Зберегти порівняння (SVG)", initialdir=RESULTS_DIR,
                                           initialfile=f"compare_{stems[0]}_vs_{stems[1]}.svg",
                                           defaultextension=".svg", filetypes=[("SVG", "*.svg")])
        if not out:
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            items = compare_csv.series(paths, None)
            compare_csv.plot(items, out, "Порівняння: " + " і ".join(stems), every_point=True)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            messagebox.showerror("Порівняти CSV", str(exc), parent=self._dialog_parent())
            return
        finally:
            self.config(cursor="")
        self._saved("Порівняння", out)
        if messagebox.askyesno("Порівняти CSV", f"Збережено: {os.path.basename(out)}\n\n{self._metrics_text(items)}"
                               "\n\nВідкрити SVG?", parent=self._dialog_parent()):
            os.startfile(out)  # програма для SVG за замовчуванням (зазвичай браузер)

    @staticmethod
    def _metrics_text(items):
        # показники кожного регулятора у вигляді коротких рядків для вікна повідомлення
        lines = []
        for name, _, a in items:
            m = compare_csv.step_metrics(a["t_s"], a["sp"], a["pv"])
            iae = float(np.nansum(np.abs(a["error"]) * np.diff(a["t_s"], prepend=0.0)))
            fmt = lambda x, d: "—" if np.isnan(x) else f"{x:.{d}f}"
            lines.append(f"{name}\n   перерегулювання {fmt(m['overshoot_pct'], 1)} %, наростання "
                         f"{fmt(m['rise_s'], 3)} с, встановлення {fmt(m['settling_s'], 3)} с, IAE {iae:.2f}")
        return "\n".join(lines)

    def save_svg(self):
        # увесь запуск з історії (ті самі дані, що в CSV), кожна точка; написано з допомогою ШІ
        # УВАГА: виконується у вікні програми — SVG запуску на 6 год (ліміт csv_logger.HISTORY_HOURS)
        # пишеться десятки секунд, а на повільнішому ПК чи при нестачі пам'яті — декілька хвилин;
        # весь цей час вікно зависає (Windows може показати «Не відповідає»).
        if not self._can_save_run():
            return
        path = self._ask_path(".svg", "Зберегти SVG")
        if not path:
            return
        record = self.loop.record
        self.config(cursor="watch")  # від секунд до кількох хвилин (див. УВАГА вище)
        self.update_idletasks()
        try:
            items = compare_csv.record_series(record, record.default_name())
            compare_csv.plot(items, path, every_point=True)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Зберегти SVG", str(exc), parent=self._dialog_parent())
            return
        finally:
            self.config(cursor="")
        self._saved("SVG", path)

    def _place_run_buttons(self):
        # з панеллю: ліворуч під COM-портом; без неї: під графіками перед масштабом
        self.run_box.pack_forget()
        if self.panel_visible:
            self.run_box.pack(in_=self.col_a, side=tk.TOP, fill=tk.X, pady=(6, 0), before=self.info_label)
        else:
            self.run_box.pack(in_=self.bottom, side=tk.LEFT, fill=tk.Y, padx=(0, 8), pady=(10, 0),
                              before=self.scale_box)
        self.run_box.lift()  # над рамками, створеними раніше

    def _build_scale_panel(self, parent):
        box = self.scale_box = section(parent, "Масштаб графіків", INFO["scale"], padding=(6, 2, 6, 4))
        box.pack(side=tk.LEFT, anchor=tk.N)
        for r, text in enumerate(["", "Авто", "min", "max"]):
            ttk.Label(box, text=text, foreground="gray30").grid(row=r, column=0, sticky=tk.W, padx=(0, 6))
        for c, (key, title) in enumerate(SCALE_ROWS, start=1):
            auto = tk.BooleanVar(value=True)
            lo, hi = tk.StringVar(), tk.StringVar()
            ttk.Label(box, text=title).grid(row=0, column=c, padx=3)
            check = ttk.Checkbutton(box, variable=auto, command=lambda k=key: self._auto_toggled(k))
            check.grid(row=1, column=c)
            entries = [ttk.Entry(box, textvariable=var, width=9) for var in (lo, hi)]
            for r, entry in enumerate(entries, start=2):
                entry.grid(row=r, column=c, padx=3, pady=1)
            for var in (lo, hi):
                var.trace_add("write", lambda *_, k=key: self._scale_edited(k))
            self.scale[key] = {"auto": auto, "min": lo, "max": hi, "entries": entries,
                               "widgets": [check] + entries}
        col = len(SCALE_ROWS) + 1
        ttk.Separator(box, orient=tk.VERTICAL).grid(row=0, column=col, rowspan=4, sticky=tk.NS, padx=6)
        ttk.Label(box, text="Вікно, с").grid(row=0, column=col + 1, sticky=tk.W)
        self.window_var = tk.StringVar(value=f"{self.p['window']:g}")
        window_entry = ttk.Entry(box, textvariable=self.window_var, width=9)
        window_entry.grid(row=1, column=col + 1, sticky=tk.W)
        self.window_var.trace_add("write", lambda *_: self._scale_changed())
        all_btn = ttk.Button(box, text="Усе авто", command=self.scale_all_auto)
        all_btn.grid(row=2, column=col + 1, rowspan=2, sticky=tk.EW)
        self.scale_extra = [window_entry, all_btn]

    def _update_scale_state(self):
        # під час роботи масштаб і лупа недоступні
        editable = self.state != "running"
        for key, row in self.scale.items():
            ok = editable and (key not in ("k", "t") or self.ax_k is not None)
            for widget in row["widgets"]:
                widget.config(state=tk.NORMAL if ok else tk.DISABLED)
        for widget in self.scale_extra:
            widget.config(state=tk.NORMAL if editable else tk.DISABLED)
        if not editable:  # вимкнути активну лупу чи переміщення
            mode = getattr(self.toolbar.mode, "name", "")
            if mode == "PAN":
                self.toolbar.pan()
            elif mode == "ZOOM":
                self.toolbar.zoom()
        for name, button in self.toolbar._buttons.items():
            if name != "Save":  # зберегти картинку можна завжди
                button.config(state=tk.NORMAL if editable else tk.DISABLED)

    def _window(self):
        # ширина осі часу в режимі Авто
        try:
            w = parse_float(self.window_var.get())
        except ValueError:
            return self.p["window"]
        return w if w > 0 else self.p["window"]

    def _time_window(self):
        # «Вікно, с» задано для звичайного розміру; на ширшому графіку видно пропорційно більше часу
        w = self._window()
        if self._ref_w:
            w *= self.ax_pv.bbox.width / self._ref_w
            w = max(round(w) if w >= 5 else round(w, 1), 0.1)  # округлення: без дрібних змін від розкладки
        return w

    def _after_resize(self):
        # під час роботи межі оновить наступний кадр
        if self.state != "running":
            self._scale_changed()

    def _scale_axes(self):
        return {"pv": self.ax_pv, "u": self.ax_u, "k": self.ax_k, "t": self.ax_t, "mse": self.ax_mse}

    def _scale_edited(self, key):
        if self._syncing:
            return
        self.scale[key]["auto"].set(False)  # введене значення вимикає Авто
        self._scale_changed()

    def _scale_changed(self):
        # перемалювати з новими межами
        if self.loop is not None:
            self._update_plots(self.loop.data.snapshot())
        else:
            self._apply_limits(None)
            self.canvas.draw_idle()

    def _auto_toggled(self, key):
        if self.scale[key]["auto"].get():
            self._fresh.add(key)
        self._scale_changed()

    def scale_all_auto(self):
        if self.state == "running":
            return
        for row in self.scale.values():
            row["auto"].set(True)
        self._fresh = set(self.scale)
        self._scale_changed()

    def _manual(self, key):
        # межі з полів; None, поки введено не повністю
        row = self.scale[key]
        try:
            lo, hi = parse_float(row["min"].get()), parse_float(row["max"].get())
        except ValueError:
            return None
        if not lo < hi or (key == "mse" and lo <= 0):  # log-шкала лише додатна
            return None
        return lo, hi

    @staticmethod
    def _limits(arrays, include=(), pad=0.08, min_span=1.0):
        # межі осі за даними
        lo = min([a.min() for a in arrays if len(a)] + list(include))
        hi = max([a.max() for a in arrays if len(a)] + list(include))
        span = max(hi - lo, min_span)
        return lo - pad * span, hi + pad * span

    def _auto_limits(self, key, d, shown):
        # межі за даними в показаному проміжку часу
        if key == "pv":
            sp = d["sp"][shown]
            return self._limits([sp] + [pv[shown] for pv in d["pv"]], include=(0.0,),
                                min_span=0.1 * max(abs(sp).max(), 1.0))
        if key == "u":
            u_max = max([self.plot_lim] + [abs(u[shown]).max() for u in d["u"]])
            return -1.15 * u_max, 1.15 * u_max
        if key == "k":
            return 0.0, max(max(d["gains"][c][shown].max() for c in self.gain_lines), 0.1) * 1.15
        if key == "t":  # лінія dt завжди в межах
            # 95-й перцентиль: поодинокі сплески (розігрів PyTorch) не стискають графік
            top = np.percentile(d["ai_time"][shown], 95) * 1000
            return 0.0, max(top, self.dt_line.get_ydata()[0], 0.01) * 1.2
        mse = [m[shown] for m in d["mse"]]
        mse = [m[m > 0] for m in mse]  # зроблено з ШІ
        if not any(len(m) for m in mse):
            return None
        return min(m.min() for m in mse if len(m)) / 2, max(m.max() for m in mse if len(m)) * 2

    @staticmethod
    def _sticky(cur, ideal, log=False, floor0=False):
        # межі Авто з запасом: змінюються, лише коли дані виходять за край
        # або займають менше половини осі; так фон рідко перемальовується
        f = np.log10 if log else float
        ilo, ihi = f(ideal[0]), f(ideal[1])
        span = ihi - ilo
        if cur is not None:
            clo, chi = f(cur[0]), f(cur[1])
            if clo <= ilo and ihi <= chi and chi - clo <= 2 * span:
                return cur
        margin = 0.15 * span
        lo = ilo if floor0 and ideal[0] == 0 else ilo - margin
        hi = ihi + margin
        return (10 ** lo, 10 ** hi) if log else (lo, hi)

    def _apply_limits(self, d):
        # межі осей: Авто за даними або з полів; True, якщо щось змінилося
        axes = self._scale_axes()
        before = [self.ax_pv.get_xlim()] + [ax.get_ylim() for ax in axes.values() if ax is not None]
        t = d["t"] if d is not None and len(d["t"]) else None
        if self.scale["x"]["auto"].get():
            # вісь часу зсувається стрибками на 25% вікна
            window = self._time_window()
            end = t[-1] if t is not None else 0.0
            step = 0.25 * window
            right = window + step * max(0, np.ceil((end - window) / step))
            self.ax_pv.set_xlim(right - window, right)
        else:
            self.ax_pv.set_xlim(*(self._manual("x") or self.ax_pv.get_xlim()))
        lims = {"x": self.ax_pv.get_xlim()}
        shown = None
        if t is not None:
            shown = (t >= lims["x"][0]) & (t <= lims["x"][1])
            if not shown.any():
                shown = None
        for key, ax in axes.items():
            if ax is None:
                continue
            if self.scale[key]["auto"].get():
                ideal = self._auto_limits(key, d, shown) if shown is not None else None
                if ideal is None:
                    lim = self.home_lims[key]
                else:
                    cur = None if key in self._fresh else ax.get_ylim()
                    lim = self._sticky(cur, ideal, log=key == "mse", floor0=key in ("k", "t"))
                    self._fresh.discard(key)
            else:
                lim = self._manual(key) or ax.get_ylim()
            ax.set_ylim(*lim)
            lims[key] = ax.get_ylim()
        self._show_limits(lims)
        after = [self.ax_pv.get_xlim()] + [ax.get_ylim() for ax in axes.values() if ax is not None]
        return not np.allclose(before, after)

    def _show_limits(self, lims):
        # межі в режимі Авто видно в полях
        try:
            focus = self.focus_get()
        except KeyError:
            focus = None
        self._syncing = True
        try:
            for key, values in lims.items():
                row = self.scale[key]
                if not row["auto"].get():
                    continue
                for var, entry, value in zip((row["min"], row["max"]), row["entries"], values):
                    text = f"{value:.4g}"
                    if entry is not focus and var.get() != text:
                        var.set(text)
        finally:
            self._syncing = False

    def _on_plot_press(self, event):
        self._press_xy = (event.x, event.y)

    def _on_plot_release(self, _event):
        # після лупи або переміщення межі переносяться в поля
        if self.toolbar.mode and getattr(self, "_press_xy", None):
            self.after_idle(self._take_view, *self._press_xy)

    def _take_view(self, x, y):
        self._syncing = True
        try:
            for key, ax in [("x", self.ax_pv)] + list(self._scale_axes().items()):
                if ax is None or (key != "x" and not ax.bbox.contains(x, y)):
                    continue
                lo, hi = ax.get_xlim() if key == "x" else ax.get_ylim()
                row = self.scale[key]
                row["auto"].set(False)
                row["min"].set(f"{lo:.6g}")
                row["max"].set(f"{hi:.6g}")
        finally:
            self._syncing = False
        self._scale_changed()

    def _on_draw(self, _event):
        # після повного малювання: запам'ятати фон і домалювати лінії
        if self.canvas.is_saving():  # збереження картинки малює в іншому масштабі
            self._bg = None
            return
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        for line in self.anim_lines:
            line.axes.draw_artist(line)

    def _blit(self):
        # лише лінії поверх збереженого фону
        self.canvas.restore_region(self._bg)
        for line in self.anim_lines:
            line.axes.draw_artist(line)
        self.canvas.blit(self.fig.bbox)

    def _update_plots(self, d, force=False):
        # force: повне малювання одразу, а не в простої вікна
        t = d["t"]
        changed = self._apply_limits(d)
        if len(t):
            if self.state == "running":
                # під час роботи лише точки показаного проміжку (і по одній за краями)
                x0, x1 = self.ax_pv.get_xlim()
                sl = slice(max(int(np.searchsorted(t, x0)) - 1, 0), int(np.searchsorted(t, x1, "right")) + 1)
            else:
                sl = slice(None)  # на паузі й після зупинки вся історія: лупа й переміщення бачать усе
            ts = t[sl]
            self.sp_line.set_data(ts, d["sp"][sl])
            for c in range(len(self.pv_lines)):
                self.pv_lines[c].set_data(ts, d["pv"][c][sl])
                self.u_lines[c].set_data(ts, d["u"][c][sl])
                self.mse_lines[c].set_data(ts, d["mse"][c][sl])
            for c, lines in self.gain_lines.items():
                for j in range(3):
                    lines[j].set_data(ts, d["gains"][c][sl, j])
            if self.ax_k is not None:
                self.time_line.set_data(ts, d["ai_time"][sl] * 1000)
        if force:
            self.canvas.draw()  # повне малювання зараз; фон оновиться в _on_draw
        elif changed or self._bg is None:
            self.canvas.draw_idle()  # межі змінилися: повне малювання, фон оновиться
        else:
            self._blit()
        if len(t) == 0:
            return
        self._shown_t = t[-1]

        lines = [f"Час: {t[-1]:.2f} с" + ("   (пауза)" if self.state == "paused" else "")]
        if self.plot_catchups:
            lines.append(f"Графік наздоганяв: {self.plot_catchups} раз(и)")
        for c, name in enumerate(self.loop.names):
            lines.append(f"{name}: PV = {d['pv'][c][-1]:.2f}, u = {d['u'][c][-1]:.2f}, MSE = {d['mse'][c][-1]:.2f}")
            if c in self.gain_lines and name == "ПІД з НМ":
                kp, ki, kd = d["gains"][c][-1]
                lines.append(f"   Kp = {kp:.2f}, Ki = {ki:.2f}, Kd = {kd:.3f}")
        if self.ax_k is not None:
            lines.append(f"Час роботи НМ на кроці: {d['ai_time'][-100:].mean() * 1000:.3f} мс")
        self.info_var.set("\n".join(lines + self.info_notes))


def main():
    p = load_defaults()
    App(p).mainloop()


if __name__ == "__main__":
    main()
