# Етап 3. GUI для ПІД з ШІ, фіксованого ПІД і їх порівняння
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from pid_models import load_defaults
from serial_link import SerialLink, describe_port
from control_loop import ControlLoop, CHANNELS

MODES = {"Моделювання": "sim", "Реальний об'єкт": "real"}
KINDS = {"ПІД з ШІ": "nn", "Фіксований ПІД": "fixed", "Порівняння": "compare"}
STATUS_COLORS = {SerialLink.OFF: "gray40", SerialLink.OK: "green4",
                 SerialLink.ERROR: "red3", SerialLink.TIMEOUT: "dark orange"}
LINE_COLORS = {"ПІД з ШІ": "tab:blue", "Фіксований ПІД": "tab:orange"}
GAIN_COLORS = ["tab:green", "tab:purple", "tab:brown"]

# параметри ШІ для кнопки скидання (оптимальні з етапу 2)
AI_KEYS = ["hidden", "lr", "momentum", "seed", "Kp_min", "Kp_max", "Ki_min", "Ki_max", "Kd_min", "Kd_max",
           "Kp_nn", "Ki_nn", "Kd_nn"]
INT_KEYS = {"hidden", "seed"}
START_ONLY = {"dt", "hidden", "seed"}  # змінюються лише перед пуском

# групи полів: (ключ, підпис)
SIM_FIELDS = [("K", "K"), ("T1", "T1, с"), ("T2", "T2, с"), ("dt", "dt, с"), ("SP", "Уставка SP"), ("lim", "lim"),
              ("time", "Час, с")]  # 0 або порожньо: без автозупинки
AI_FIELDS = [("hidden", "Нейронів"), ("lr", "lr"), ("momentum", "momentum"), ("seed", "seed")]
LABELS = dict(SIM_FIELDS + AI_FIELDS + [("Kp", "Kp фікс."), ("Ki", "Ki фікс."), ("Kd", "Kd фікс."),
                                        ("Kp_nn", "Kp ШІ"), ("Ki_nn", "Ki ШІ"), ("Kd_nn", "Kd ШІ"),
                                        ("Kp_min", "Kp min"), ("Kp_max", "Kp max"), ("Ki_min", "Ki min"),
                                        ("Ki_max", "Ki max"), ("Kd_min", "Kd min"), ("Kd_max", "Kd max")])


def fmt(key, value):
    if key == "time":
        return f"{value:g}" if isinstance(value, float) and value > 0 else ""
    return f"{int(value)}" if key in INT_KEYS else f"{value:g}"


class App(tk.Tk):

    def __init__(self, p):
        super().__init__()
        self.title("Адаптивний ПІД-регулятор з нейромережею")
        self.geometry("1450x840")
        self.p = p
        self.defaults = dict(p)  # для кнопки скидання ШІ
        self.link = SerialLink()
        self.loop = None
        self.vars = {}
        self.entry_widgets = {}
        self.state = "stopped"  # stopped / running / paused
        self.snapshot = {}  # поля в момент паузи
        self.search_thread = None  # пошук двигуна
        self.start_after_search = False  # пуск після пошуку
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        col_a = ttk.Frame(self, padding=(8, 8, 4, 8))
        col_a.pack(side=tk.LEFT, fill=tk.Y)
        col_b = ttk.Frame(self, padding=(4, 8, 8, 8))
        col_b.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(self, padding=(0, 8, 8, 8))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_run_panel(col_a)
        self._build_settings_panel(col_b)
        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        bar = ttk.Frame(right)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        # панель matplotlib: лупа, переміщення, скидання
        self.toolbar = NavigationToolbar2Tk(self.canvas, bar, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT)
        self.autoscale_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Автомасштаб", variable=self.autoscale_var,
                        command=self._autoscale_toggled).pack(side=tk.RIGHT, padx=8)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_plot_press)
        self._setup_axes(KINDS[self.kind_var.get()], self.p["lim"])
        self.after(100, self._refresh)

    # режим, регулятор, COM-порт, пуск
    def _build_run_panel(self, parent):
        box = ttk.LabelFrame(parent, text="Режим", padding=6)
        box.pack(fill=tk.X, pady=4)
        self.mode_var = tk.StringVar(value="Моделювання")
        self.radios = []
        for name in MODES:
            self.radios.append(ttk.Radiobutton(box, text=name, value=name, variable=self.mode_var,
                                               command=self._mode_changed))
            self.radios[-1].pack(anchor=tk.W)

        box = ttk.LabelFrame(parent, text="Регулятор", padding=6)
        box.pack(fill=tk.X, pady=4)
        self.kind_var = tk.StringVar(value="ПІД з ШІ")
        self.kind_radios = {}
        for name in KINDS:
            self.kind_radios[name] = ttk.Radiobutton(box, text=name, value=name, variable=self.kind_var,
                                                     command=self._kind_changed)
            self.kind_radios[name].pack(anchor=tk.W)
            self.radios.append(self.kind_radios[name])
        self.kind_hint = ttk.Label(box, text="", wraplength=210, foreground="gray30")
        self.kind_hint.pack(anchor=tk.W)

        box = ttk.LabelFrame(parent, text="COM-порт", padding=6)
        box.pack(fill=tk.X, pady=4)
        ttk.Label(box, text="Порт").grid(row=0, column=0, sticky=tk.W)
        self.port_var = tk.StringVar(value=str(self.p["port"]))
        self.port_box = ttk.Combobox(box, textvariable=self.port_var, width=22)
        self.port_box.grid(row=0, column=1, padx=(6, 0))
        ttk.Button(box, text="Оновити", command=self.refresh_ports).grid(row=0, column=2, padx=(4, 0))
        self.scan_msg = ttk.Label(box, text="", wraplength=210, foreground="gray30")
        ttk.Label(box, text="Швидкість").grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        self.baud_var = tk.StringVar(value=f"{int(self.p['baudrate'])}")
        ttk.Combobox(box, textvariable=self.baud_var, width=10,
                     values=["9600", "19200", "38400", "57600", "115200"]).grid(row=1, column=1, padx=(6, 0), pady=(4, 0))
        self.port_buttons = [
            ttk.Button(box, text="Підключити", command=self.connect),
            ttk.Button(box, text="Відключити", command=self.disconnect),
            ttk.Button(box, text="Знайти двигун", command=self.search_motor)]
        self.port_buttons[0].grid(row=2, column=0, sticky=tk.EW, pady=(6, 0))
        self.port_buttons[1].grid(row=2, column=1, columnspan=2, sticky=tk.EW, padx=(6, 0), pady=(6, 0))
        self.port_buttons[2].grid(row=3, column=0, columnspan=3, sticky=tk.EW, pady=(4, 0))
        self.status_label = tk.Label(box, text=SerialLink.OFF, fg=STATUS_COLORS[SerialLink.OFF],
                                     font=("TkDefaultFont", 11, "bold"))
        self.status_label.grid(row=4, column=0, columnspan=3, sticky=tk.W, pady=(6, 0))
        self.status_msg = ttk.Label(box, text="", wraplength=210, foreground="gray30")
        self.status_msg.grid(row=5, column=0, columnspan=3, sticky=tk.W)
        self.scan_msg.grid(row=6, column=0, columnspan=3, sticky=tk.W, pady=(4, 0))
        self.refresh_ports()

        box = ttk.Frame(parent, padding=(0, 6))
        box.pack(fill=tk.X)
        self.start_btn = ttk.Button(box, text="Пуск", command=self.start)
        self.start_btn.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.pause_btn = ttk.Button(box, text="Пауза", command=self.pause, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        self.stop_btn = ttk.Button(box, text="Стоп", command=self.stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.info_var = tk.StringVar(value="Зупинено")
        ttk.Label(parent, textvariable=self.info_var, justify=tk.LEFT, wraplength=230).pack(anchor=tk.W, pady=(6, 0))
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
        box = ttk.LabelFrame(parent, text="Моделювання", padding=6)
        box.pack(fill=tk.X, pady=4)
        self._pairs(box, SIM_FIELDS)

        box = ttk.LabelFrame(parent, text="Налаштування ШІ", padding=6)
        box.pack(fill=tk.X, pady=4)
        rows = self._pairs(box, AI_FIELDS)
        ttk.Label(box, text="Межі").grid(row=rows, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(box, text="min").grid(row=rows, column=1, pady=(6, 0))
        ttk.Label(box, text="max").grid(row=rows, column=3, pady=(6, 0))
        for i, g in enumerate(["Kp", "Ki", "Kd"]):
            ttk.Label(box, text=g).grid(row=rows + 1 + i, column=0, sticky=tk.W)
            self._entry(box, f"{g}_min", rows + 1 + i, 1)
            self._entry(box, f"{g}_max", rows + 1 + i, 3)

        box = ttk.LabelFrame(parent, text="ПІД з ШІ, коефіцієнти", padding=6)
        box.pack(fill=tk.X, pady=4)
        self._gain_row(box, ["Kp_nn", "Ki_nn", "Kd_nn"])

        self.reset_btn = ttk.Button(parent, text="Скинути ШІ", command=self.reset_ai)
        self.reset_btn.pack(fill=tk.X, pady=(2, 6))

        box = ttk.LabelFrame(parent, text="Фіксований ПІД", padding=6)
        box.pack(fill=tk.X, pady=4)
        self._gain_row(box, ["Kp", "Ki", "Kd"])

        self.apply_btn = ttk.Button(parent, text="Застосувати",
                                    command=self.apply_changes, state=tk.DISABLED)
        self.apply_btn.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(parent, text="dt, нейрони, seed: лише до пуску",
                  foreground="gray30").pack(anchor=tk.W, pady=(4, 0))

    # графіки
    def _setup_axes(self, kind, lim):
        # кількість графіків: ШІ 4, фіксований 3, порівняння 4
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
                suffix = "фікс." if fixed else "ШІ"
                self.gain_lines[c] = [self.ax_k.plot([], [], color=col, label=f"{g} {suffix}", **style)[0]
                                      for g, col in zip(["Kp", "Ki", "Kd"], GAIN_COLORS)]
            self.time_line, = self.ax_t.plot([], [], color="0.55", lw=1, alpha=0.8, label="час ШІ")
            self.ax_t.set_ylabel("час ШІ, мс")
            self.ax_k.set_title("Коефіцієнти ПІД і час роботи ШІ на кроці")
            self.ax_k.set_ylabel("Значення")
            h1, l1 = self.ax_k.get_legend_handles_labels()
            h2, l2 = self.ax_t.get_legend_handles_labels()
            self.ax_k.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.12, 1), borderaxespad=0, fontsize=8)

        self.ax_pv.set_title("Вихід системи")
        self.ax_u.set_title("Сигнал керування")
        self.ax_mse.set_title("MSE від початку роботи (логарифмічна шкала)")
        self.ax_mse.set_yscale("log")
        self.ax_mse.set_ylim(1, 1e4)  # додатні межі для log-шкали
        self.ax_pv.set_xlim(0, self.p["window"])
        self.ax_mse.set_xlabel("Час (с)")
        for ax in (self.ax_pv, self.ax_u, self.ax_k, self.ax_mse):
            if ax is not None:
                ax.grid(True)
                if ax is not self.ax_k:
                    ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1), borderaxespad=0, fontsize=8)
        for ax in (self.ax_pv, self.ax_u, self.ax_k, self.ax_t):
            if ax is not None:
                ax.ticklabel_format(useOffset=False)  # без зсуву осі
        self.ax_mse.ticklabel_format(axis="x", useOffset=False)
        self.fig.tight_layout()
        self.toolbar.update()  # нова домашня точка
        self.canvas.draw_idle()

    def _apply_mode_rules(self):
        # через COM-порт лише один регулятор
        real = MODES[self.mode_var.get()] == "real"
        if real and KINDS[self.kind_var.get()] == "compare":
            self.kind_var.set("ПІД з ШІ")
            self._kind_changed()
        if self.state == "stopped":
            self.kind_radios["Порівняння"].config(state=tk.DISABLED if real else tk.NORMAL)
        self.kind_hint.config(text="COM-порт: один регулятор" if real else "")

    def _mode_changed(self):
        self._apply_mode_rules()

    def _kind_changed(self):
        if self.state == "stopped":
            try:
                lim = float(self.vars["lim"].get().replace(",", "."))
            except ValueError:
                lim = self.p["lim"]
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
        if values["time"] < 0:
            raise ValueError("Час не може бути від'ємним")
        for key in ("T1", "T2", "dt", "lim", "lr", "hidden"):
            if values[key] <= 0:
                raise ValueError(f"{LABELS[key]} має бути більше нуля")
        for g in ("Kp", "Ki", "Kd"):
            lo, hi = values[f"{g}_min"], values[f"{g}_max"]
            if not 0 <= lo < hi:
                raise ValueError(f"Межі {g}: потрібно 0 ≤ min < max")
            if not lo <= values[f"{g}_nn"] <= hi:
                raise ValueError(f"Стартовий {g} ШІ поза межами {lo:g}..{hi:g}")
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
        for radio in self.radios:
            radio.config(state=tk.NORMAL if state == "stopped" else tk.DISABLED)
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
        self.loop = ControlLoop(p, mode, kind, self.link)
        self.autoscale_var.set(True)
        self._setup_axes(kind, p["lim"])
        self.loop.start()
        self._set_state("running")

    def pause(self):
        if self.state != "running":
            return
        self.loop.pause()
        gains = self.loop.nn_gains()
        if gains is not None:  # поточні коефіцієнти ШІ в поля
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

    def stop(self):
        if self.loop is not None:
            self.loop.stop()
            self.loop.join(timeout=2.0)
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
        for key in START_ONLY:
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

    def disconnect(self):
        if self.search_thread is not None:
            return
        if self.loop is not None and self.state != "stopped" and self.loop.mode == "real":
            self.stop()
        self.link.disconnect()

    def on_close(self):
        self.stop()
        self.link.disconnect()
        self.destroy()

    # оновлення кожні 100 мс
    def _refresh(self):
        status, message = self.link.get_status()
        self.status_label.config(text=status, fg=STATUS_COLORS.get(status, "black"))
        self.status_msg.config(text=message)
        self.reset_btn.config(state=tk.NORMAL if self.state != "running" and self._ai_changed() else tk.DISABLED)

        if self.loop is not None:
            if self.state != "paused":
                self._update_plots(self.loop.data.snapshot())
            if not self.loop.is_alive() and self.state != "stopped":
                self.stop()  # цикл зупинився сам
                if self.loop.finished:
                    self._update_plots(self.loop.data.snapshot())
                    self.info_var.set(self.info_var.get() + f"\nЗупинка: {self.loop.t_end:g} с")
                elif self.loop.error:
                    self.info_var.set(self.loop.error)
                    messagebox.showerror("Цикл керування зупинено", self.loop.error)

        self.after(100, self._refresh)

    # масштабування графіків
    def _on_plot_press(self, event):
        # лупа або переміщення вимикають автомасштаб
        if self.toolbar.mode:
            self.autoscale_var.set(False)

    def _autoscale_toggled(self):
        if self.autoscale_var.get() and self.loop is not None:
            self._update_plots(self.loop.data.snapshot())

    @staticmethod
    def _limits(arrays, include=(), pad=0.08, min_span=1.0):
        # межі осі за даними
        lo = min([a.min() for a in arrays if len(a)] + list(include))
        hi = max([a.max() for a in arrays if len(a)] + list(include))
        span = max(hi - lo, min_span)
        return lo - pad * span, hi + pad * span

    def _autoscale(self, d):
        t = d["t"]
        window = self.loop.p["window"]
        self.ax_pv.set_xlim(max(0.0, t[-1] - window), max(window, t[-1]))
        shown = t >= t[-1] - window
        sp = d["sp"][shown]
        self.ax_pv.set_ylim(*self._limits([sp] + [pv[shown] for pv in d["pv"]], include=(0.0,),
                                          min_span=0.1 * max(abs(sp).max(), 1.0)))
        u_max = max([self.plot_lim] + [abs(u[shown]).max() for u in d["u"]])
        self.ax_u.set_ylim(-1.15 * u_max, 1.15 * u_max)
        if self.ax_k is not None:
            gains = [d["gains"][c][shown] for c in self.gain_lines]
            self.ax_k.set_ylim(0, max(max(g.max() for g in gains), 0.1) * 1.15)
            self.ax_t.set_ylim(0, max(d["ai_time"][shown].max() * 1000, 0.01) * 1.2)
        mse = [m[shown] for m in d["mse"]]
        mse = [m[m > 0] for m in mse]  # зроблено з ШІ
        if any(len(m) for m in mse):
            lo = min(m.min() for m in mse if len(m))
            hi = max(m.max() for m in mse if len(m))
            self.ax_mse.set_ylim(lo / 2, hi * 2)

    def _update_plots(self, d):
        t = d["t"]
        if len(t) == 0:
            return
        self.sp_line.set_data(t, d["sp"])
        for c in range(len(self.pv_lines)):
            self.pv_lines[c].set_data(t, d["pv"][c])
            self.u_lines[c].set_data(t, d["u"][c])
            self.mse_lines[c].set_data(t, d["mse"][c])
        for c, lines in self.gain_lines.items():
            for j in range(3):
                lines[j].set_data(t, d["gains"][c][:, j])
        if self.ax_k is not None:
            self.time_line.set_data(t, d["ai_time"] * 1000)
        if self.autoscale_var.get():
            self._autoscale(d)
        self.canvas.draw_idle()

        lines = [f"Час: {t[-1]:.2f} с" + ("   (пауза)" if self.state == "paused" else "")]
        for c, name in enumerate(self.loop.names):
            lines.append(f"{name}: PV = {d['pv'][c][-1]:.2f}, u = {d['u'][c][-1]:.2f}, MSE = {d['mse'][c][-1]:.2f}")
            if c in self.gain_lines and name == "ПІД з ШІ":
                kp, ki, kd = d["gains"][c][-1]
                lines.append(f"   Kp = {kp:.2f}, Ki = {ki:.2f}, Kd = {kd:.3f}")
        if self.ax_k is not None:
            lines.append(f"Час роботи ШІ на кроці: {d['ai_time'][-100:].mean() * 1000:.3f} мс")
        self.info_var.set("\n".join(lines))


def main():
    p = load_defaults()
    App(p).mainloop()


if __name__ == "__main__":
    main()
