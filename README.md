# PID_project1 — adaptive NN-PID controller for a second-order plant

> **Note.** This documentation was written with the help of AI (Claude Opus 5.5 in Claude Code) from the stage 4 report and the source code. Parts of the code written with AI are marked in the code with the comments «зроблено з ШІ» / «Написано з допомогою ШІ».

A desktop program (Python, Tkinter, Matplotlib, PyTorch) that controls a second-order plant `K / ((T1·s + 1)(T2·s + 1))` with:

- a **fixed discrete PID**, or
- a **PID whose gains Kp, Ki, Kd are produced online by a small neural network** (NN-PID), or
- both at once on two copies of the plant (**Compare** mode).

The plant is either **simulated** or a **real motor connected through a COM port** (ASCII protocol). Every run can be saved as CSV/JSON and compared with other runs in a wide SVG plot.

## Contents

1. [Quick start](#quick-start)
2. [Repository and branches](#repository-and-branches)
3. [Architecture](#architecture)
4. [Processes and threads](#processes-and-threads)
5. [Technical details](#technical-details)
6. [COM protocol and connecting a real motor](#com-protocol-and-connecting-a-real-motor)
7. [Where the NN-PID is most stable](#where-the-nn-pid-is-most-stable)
8. [Testing](#testing)
9. [Experiment results](#experiment-results)
10. [Known limitations](#known-limitations)
11. [Sources](#sources)

## Quick start

Tested with Python 3.14 on Windows 11.

```powershell
pip install -r requirements.txt     # numpy, matplotlib, torch, pyserial
python PID4.py                      # GUI
```

- **Simulation:** choose «Моделювання», a controller («ПІД з НМ», «Фіксований ПІД» or «Порівняння») and press «Пуск».
- **COM port:** set up a com0com pair as described in [COM0COM.md](COM0COM.md) (in Ukrainian), start the motor emulator `python com_motor.py` in a second console, then choose «Реальний об'єкт» → «Знайти двигун» (or just «Пуск», which searches first). «Порівняння» works only in simulation.
- **Change parameters on the fly:** «Пауза» → edit → «Застосувати» → «Продовжити».
- **Save and compare:** the «Збереження і порівняння» window has «Зберегти CSV / JSON / SVG» (active when paused or stopped) and «Порівняти CSV…».
- **Headless experiments:** `python experiments.py [--port CNCA0] [--time 10] [--sp2-at 5] [--sp2 50]` writes CSV, JSON and comparison SVGs to `results/`.
- **Compare saved runs from the console:** `python compare_csv.py results/a.csv results/b.csv -o out.svg --md`.

Default parameters live in `.pid3_defaults` (JSON, hidden on Windows); «Скинути моделювання» and «Скинути НМ» restore them.

## Repository and branches

**`main`** — current version (stage 4). To start use `PID4.py`. To connect the engine by COM port use the instructions in `COM0COM.md`.

**`old-files`** — do not touch ANYTHING. Earlier stages, kept for history:

| File | Description |
|---|---|
| `PID_example.py` | shitcode example PID for result comparison |
| `D_PID.py` | second-order discrete-time model in canonical form PID, but still simple engine |
| `Dinamic_PID.py` | inputs from `input.txt`; second-order discrete-time model in canonical form PID and engine |
| `input.txt` | input coefs: first 3 — K, T1, T2 of engine, next 4 — Kp, Ki, Kd and absolute output limit of PID, last one — Setpoint; start PV is 0 |
| `Artificial_idiot_PID.py` | inputs from `input.txt`; second-order discrete-time model in canonical form PID and engine; instructions are in the file |
| `PID2` | contains both static and AI PID; inputs from `PID2_input.txt` (instructions are in the file) |

**ver3 files** — stage 3 version of the project:

| File | Description |
|---|---|
| `PID3.py` | startup file |
| `COM0COM.md` | instruction on how to start the motor via com0com |
| `Project description (in ukrainian).pdf` | for understanding this version of the project |

### File tree (`main`)

```text
PID_project1/
├── PID4.py              GUI: parameters, live plots, COM panel, «Збереження і порівняння» window
├── loop_process.py      runs the control loop in a child process; Pipe messages; COM port hand-over
├── control_loop.py      ControlLoop thread: simulation or COM exchange, real-time sync, DataBuffer
├── neural_pid.py        GainNet (4 → tanh → 3 sigmoid) and NeuralPIDController with online SGD
├── pid_models.py        CanonicalPID (anti-windup), FixedPIDController, load_defaults()
├── plant_emulator.py    Engine: discrete K/((T1·s+1)(T2·s+1)), implicit Euler
├── serial_link.py       SerialLink: port scan, "?" probe, "SP,u" → "PV" exchange, reader thread
├── com_motor.py         stand-alone motor emulator for the other end of a COM pair
├── csv_logger.py        RunRecord: whole run in memory (last 6 h), CSV/JSON on demand
├── compare_csv.py       comparison SVG (every point, 2 s per inch) and step metrics; also a CLI
├── experiments.py       scripted experiments without the GUI (SP change on the fly)
├── .pid3_defaults       default parameters (JSON)
├── requirements.txt
├── COM0COM.md           com0com setup, driver settings, protocol (Ukrainian)
├── results/             CSV, JSON and SVG of the stage 4 experiments
├── tests/               unittest suite (37 tests) and fake_serial.py
└── __pycache__/         compiled Python files, created automatically (do not commit)
```

## Architecture

The program is split into layers. The GUI (`PID4.py`) and the experiment script (`experiments.py`) only send commands and show or save data. Control runs in a separate process (`loop_process.py` + `control_loop.py`). The link to the motor is isolated in `serial_link.py`; saving and plotting are in `csv_logger.py` and `compare_csv.py`. The controller and plant models from stages 1–2 sit at the bottom.

The section has two diagrams:

- the **overall block diagram** shows what runs where and which data flows between the parts;
- the **module dependency diagram** shows which file imports which.

### Overall block diagram

```mermaid
flowchart TB
    USER(["User"])

    subgraph WIN["Window process — PID4.py (Tkinter main thread)"]
        direction TB
        CFG["Settings panel<br/>Режим · Регулятор · Моделювання<br/>Налаштування НМ · ПІД з НМ · Фіксований ПІД<br/>input validation"]
        RUN["Run buttons<br/>Пуск · Пауза · Стоп · Застосувати"]
        COMP["COM-порт panel<br/>port list · Підключити · Знайти двигун · Драйвер…"]
        SLW["SerialLink, window side<br/>port scan · «?» probe · search thread"]
        LPX["LoopProcess<br/>window-side proxy of the control process"]
        BUF["DataBuffer copy<br/>last 120 s for the plots"]
        REC["RunRecord<br/>whole run, last 6 h"]
        PLOTS["Live plots every 100 ms, blitting<br/>PV, SP · u · Kp, Ki, Kd · MSE · NN time"]
        SAVEW["«Збереження і порівняння» window<br/>Зберегти CSV · JSON · SVG · Порівняти CSV…"]
    end

    subgraph CP["Control process — loop_process._child_main (multiprocessing, spawn)"]
        direction TB
        SRV["Main thread<br/>runs commands · sends new points every 20 ms"]
        subgraph CLOOP["ControlLoop thread — control_loop.py"]
            direction TB
            SCHED["Scheduler<br/>one step every dt: 1 ms simulation · 10 ms COM<br/>_check_lag: with sync on, lag over 20 ms stops the run"]
            NNC["NeuralPIDController<br/>GainNet 4 → tanh → 3 sigmoid<br/>online SGD every step"]
            FIX["FixedPIDController<br/>constant Kp, Ki, Kd"]
            CPID["CanonicalPID<br/>u within ±lim · anti-windup"]
            ENG["Engine, simulation mode<br/>K/((T1·s+1)(T2·s+1))"]
            DBC["DataBuffer<br/>one point every ~10 ms"]
        end
        SLC["SerialLink, control side<br/>_reader thread · «?» barrier after a timeout"]
    end

    PORT{{"COM port<br/>com0com pair or USB-UART"}}

    subgraph DEV["Motor side"]
        direction TB
        EMU["com_motor.py — motor emulator<br/>Motor + Engine · load · noise · bad or dropped replies"]
        FW["Microcontroller firmware<br/>drive = k_u·u · PV = k_pv·measured · SP·k_sp"]
        DRV["Motor driver<br/>PWM, H-bridge"]
        MOTOR["Motor"]
        SENS["Sensor<br/>encoder or tachometer"]
    end

    subgraph DISK["Files"]
        direction LR
        DEF[(".pid3_defaults<br/>default parameters")]
        RES[("results/<br/>CSV · JSON · SVG")]
    end

    subgraph TOOLS["Scripts without the GUI"]
        direction LR
        EXP["experiments.py<br/>scripted runs, SP change on the fly"]
        CMP["compare_csv.py<br/>comparison SVG · step metrics · CLI"]
    end

    USER -->|"parameters"| CFG
    USER -->|"buttons"| RUN
    USER -->|"port choice"| COMP
    PLOTS -->|"plots"| USER

    DEF -->|"load_defaults()"| CFG
    CFG -->|"checked parameters"| RUN
    RUN -->|"start · pause · apply · stop"| LPX
    COMP --> SLW
    SLW -->|"port settings, hand-over at «Пуск»"| LPX

    LPX <-->|"Pipe: commands down · data, status, done up"| SRV
    LPX --> BUF
    BUF --> PLOTS
    LPX --> REC
    REC --> SAVEW
    SAVEW -->|"CSV · JSON"| RES
    SAVEW -->|"current run or two CSV files"| CMP
    CMP -->|"SVG + step metrics"| RES

    SRV <-->|"Lock · Event"| SCHED
    SCHED -->|"SP, PV"| NNC
    SCHED -->|"SP, PV"| FIX
    NNC -->|"Kp, Ki, Kd"| CPID
    FIX -->|"Kp, Ki, Kd"| CPID
    CPID -->|"u, simulation"| ENG
    ENG -->|"PV"| SCHED
    CPID -->|"u, COM mode"| SLC
    SLC -->|"PV"| SCHED
    SCHED --> DBC
    DBC -->|"new points"| SRV

    SLW <-.->|"? → MOTOR,…"| PORT
    SLC <-.->|"SP,u → PV"| PORT
    PORT <-.-> EMU
    PORT <-.-> FW
    FW -->|"PWM"| DRV
    DRV --> MOTOR
    MOTOR --> SENS
    SENS -->|"measured output"| FW

    DEF --> EXP
    DEF --> EMU
    EXP -->|"same commands via LoopProcess"| SRV
    EXP -->|"CSV · JSON"| RES
    EXP --> CMP

    classDef hw fill:#fdebd0,stroke:#b9770e,color:#000
    classDef file fill:#d5f5e3,stroke:#1e8449,color:#000
    class PORT,EMU,FW,DRV,MOTOR,SENS hw
    class DEF,RES file
```

Solid arrows are calls and data inside the program; dotted arrows are the COM link. Orange blocks are outside the program (port, emulator, hardware), green blocks are files. In simulation mode `CanonicalPID` drives `Engine` directly and the COM part is not used; in COM mode `Engine` is replaced by the motor through `SerialLink`. In «Порівняння» mode both controllers run side by side, each with its own `Engine`.

### Module dependencies

```mermaid
flowchart TB
    subgraph ENTRY["Entry points"]
        PID4["PID4.py<br/>Tkinter GUI"]
        EXP["experiments.py<br/>headless experiments"]
        MOT["com_motor.py<br/>motor emulator (separate program)"]
    end

    subgraph PROC["Control process"]
        LP["loop_process.py<br/>LoopProcess · _child_main"]
        CL["control_loop.py<br/>ControlLoop · DataBuffer · RealtimeError"]
    end

    subgraph MODELS["Controllers and plant (stages 1–2)"]
        NN["neural_pid.py<br/>GainNet · NeuralPIDController"]
        PM["pid_models.py<br/>CanonicalPID · FixedPIDController · load_defaults"]
        PE["plant_emulator.py<br/>Engine"]
    end

    subgraph IO["I/O and storage"]
        SL["serial_link.py<br/>SerialLink · ASCII protocol"]
        CSV["csv_logger.py<br/>RunRecord · read_csv"]
        CMP["compare_csv.py<br/>SVG · step metrics · CLI"]
    end

    subgraph EXT["Outside the program"]
        DEF[(".pid3_defaults")]
        RES[("results/<br/>CSV · JSON · SVG")]
        COM{{"COM port<br/>com0com pair or USB-UART"}}
        MCU["Microcontroller + motor driver + motor"]
    end

    PID4 --> LP
    PID4 --> SL
    PID4 --> CMP
    PID4 --> CSV
    PID4 --> PM
    EXP --> LP
    EXP --> SL
    EXP --> CMP
    LP --> CL
    LP --> SL
    LP --> CSV
    CL --> PM
    CL --> PE
    CL -. "lazy import" .-> NN
    NN --> PM
    CMP --> CSV
    PM --> DEF
    CSV --> RES
    CMP --> RES
    SL <-.->|"SP,u → PV"| COM
    COM <-.-> MOT
    COM <-.-> MCU
    MOT --> PE
    MOT --> SL
    MOT --> PM
```

Arrows show which module imports or calls another. Tests in `tests/` import the modules directly ([Testing](#testing)).

- The window and the control loop are two different processes; `loop_process.py` connects them and starts the second one.
- `com_motor.py` imports nothing from the window: it is a separate program, linked to the rest only through the COM port.
- The modules at the bottom (`pid_models.py`, `plant_emulator.py`) import nothing from the project, so they can be tested on their own.

## Processes and threads

The control loop runs in its own process (`multiprocessing`, `spawn` on Windows), so drawing plots never delays control steps: every process has its own Python interpreter and GIL. Inside each process, threads do the waiting work.

```mermaid
flowchart LR
    subgraph WP["Window process — PID4.py"]
        direction TB
        GUI["Main thread<br/>Tkinter mainloop<br/>after(100 ms): loop.poll(), blitting"]
        SRCH["Thread: motor search<br/>(«Знайти двигун»)"]
        RDW["Thread: SerialLink._reader<br/>only while the window holds the port"]
    end

    subgraph CP["Control process — loop_process._child_main"]
        direction TB
        MAIN["Main thread<br/>serves the Pipe, sends new points every 20 ms"]
        CTRL["Thread: ControlLoop<br/>one step every dt<br/>1 ms simulation · 10 ms COM"]
        RDC["Thread: SerialLink._reader<br/>COM mode only"]
    end

    DEV["Motor side<br/>com_motor.py or MCU firmware"]

    GUI -->|"pause · resume · apply · stop"| MAIN
    MAIN -->|"data · status · paused · applied · done"| GUI
    MAIN <-->|"Lock · Event · DataBuffer.take_new()"| CTRL
    CTRL <-->|"queue.Queue"| RDC
    RDC <-.->|"COM: SP,u → PV"| DEV
    RDW <-.->|"? → MOTOR,…"| DEV
```

One run in COM mode, including the port hand-over (a COM port cannot be open in two processes):

```mermaid
sequenceDiagram
    participant W as Window (PID4.py)
    participant P as Control process (main thread)
    participant L as ControlLoop thread
    participant M as Motor (COM)

    W->>W: close own port, keep its settings
    W->>P: mp.Process(spawn): parameters + port settings
    P->>M: open port with the same settings
    P->>L: start()
    loop every dt_real (10 ms)
        L->>M: "SP,u"
        M-->>L: "PV"
        L->>L: NN learning step, PID step, record point
    end
    loop every 20 ms
        P-->>W: ("data", points, model time)
    end
    W->>P: ("pause",)
    P-->>W: ("paused", NN gains, time)
    W->>P: ("apply", parameters, NN gains)
    P-->>W: ("applied", NN gains, end time)
    W->>P: ("resume",)
    W->>P: ("stop",)
    L->>M: "SP,0" (zero control)
    P->>M: close port
    P-->>W: ("done", finished, error, end time)
    W->>M: reconnect (take_port)
```

In simulation mode the same processes are used, without the motor and reader threads.

## Technical details

### One control step

```mermaid
flowchart LR
    SP(["SP"]) --> E["e = SP − PV"]
    PVin(["PV"]) --> E
    E --> XIN["x = [e, de/dt, ∫e dt, SP] / SP"]
    XIN --> NET["GainNet<br/>4 → tanh(hidden) → 3 sigmoid"]
    NET --> G["Kp, Ki, Kd<br/>within [min, max]"]
    G --> PID["CanonicalPID<br/>u limited to ±lim, anti-windup"]
    E --> PID
    PID --> U(["u"])
    U --> PLANT["Engine (simulation)<br/>or COM → motor"]
    PLANT --> PVout(["new PV"])
    E -. "next step: SGD update of GainNet" .-> NET
```

### Models

| Part | Implementation |
|---|---|
| Plant (`plant_emulator.Engine`) | `K/((T1·s+1)(T2·s+1))` discretised with implicit Euler: α1 = dt/T1, α2 = dt/T2, D = (1+α1)(1+α2); `y[k] = b0·u[k] − a1·y[k−1] − a2·y[k−2]`, a1 = −(2+α1+α2)/D, a2 = 1/D, b0 = K·α1·α2/D. Stable for any dt > 0; symmetric in T1 and T2. Coefficients can change on the fly, the state is kept. |
| PID (`pid_models.CanonicalPID`) | Canonical (direct form II) discrete PID: b0 = Kp + Ki·dt + Kd/dt, b1 = −Kp − 2Kd/dt, b2 = Kd/dt, integrator a1 = −1. Output clamped to ±lim; anti-windup recomputes the internal state from the clamped output. Kd is 0 on the first step (no derivative kick). |
| NN (`neural_pid.GainNet`) | Inputs `[e, de/dt, ∫e dt, SP] / SP`; one hidden layer with tanh (default 5 neurons, at most 1000); 3 outputs `K_min + (K_max − K_min)·sigmoid(·)`, so gains never leave their bounds. Output bias is set so the network starts at Kp_nn, Ki_nn, Kd_nn. |
| NN learning | Online, one SGD step (lr, momentum) per control step, on the gains of the previous step: ∂J/∂[Kp, Ki, Kd] = −(e/SP)·sign(K)·φ/lim, φ = [e, ∫e dt, de/dt] of the previous step; φ = 0 while u is saturated. The plant Jacobian is approximated by sign(K). Data type float64. |

### Defaults (`.pid3_defaults`)

| Group | Values |
|---|---|
| Plant | K = 1, T1 = 0.2 s, T2 = 0.05 s, dt = 1 ms (simulation), dt_real = 10 ms (COM) |
| Task | SP = 100, lim = 100, run time 0 = unlimited |
| Fixed PID | Kp = 12, Ki = 4, Kd = 1 |
| NN-PID | start Kp = 6, Ki = 3, Kd = 0.5; bounds Kp 1…15, Ki 0.5…8, Kd 0.35…0.6; 5 neurons, lr = 0.02, momentum = 0, seed = 0 |
| COM | port COM5 (emulator COM6), 115200 baud, 8N1, LF, reply timeout 0.5 s |
| Timing | real-time sync on, tolerance 20 ms; plot window 20 s |

### Timing and synchronisation

- **Strict real-time sync.** Step *n* is due at `start + n·dt` (simulation) or `next_t += dt` (COM). `ControlLoop._check_lag` compares it with `time.perf_counter()`; a lag above the tolerance (20 ms by default) raises `RealtimeError` and stops the run with a message. Steps are never skipped. In COM mode with sync on, a step without a PV reply is also an error. The 20 ms tolerance was chosen from measurements: Windows sometimes does not run a Python thread for 15–70 ms, so 10 ms stopped most 10 s runs.
- **Without sync** the simulation catches up in chunks of 200 steps (`CATCH_UP_CHUNK`), and the COM schedule shifts instead of failing.
- **GUI** refreshes on a fixed 100 ms schedule (`REFRESH_S`) with Matplotlib blitting (cached background, only lines are redrawn). If the plot falls more than 0.5 s behind the control process (`PLOT_LAG_LIMIT`), intermediate frames are dropped and the plot is redrawn in full.
- **Inter-process messages** go through `multiprocessing.Pipe`: commands are tuples (`pause`, `resume`, `apply`, `stop`); the control process sends `data`, `status`, `paused`, `applied`, `done`. The window only reads what has arrived (`conn.poll()`) and waits at most 5 s for a reply (`REPLY_TIMEOUT`).
- **Thread safety** inside a process: `threading.Lock` around a step and parameter changes, `threading.Event` for pause/stop, `queue.Queue` for lines from the port. Only the main thread touches Tkinter widgets.
- **Lazy PyTorch import:** `neural_pid` is imported only in the control process and only when the NN-PID is used.

### Saving results

- `RunRecord` keeps the whole run in memory (`collections.deque`, last 6 hours, `HISTORY_HOURS`; about 0.5 KB per point, ~180 MB per hour). Files are written only on a button press, never during a run.
- **CSV** (`csv.writer`): one row per time point per controller. Columns: `t_s, mode, controller, sp, pv, error, u, kp, ki, kd, mse, nn_time_ms`. Name: `YYYYMMDD_HHMMSS_<mode>_<controller>.csv`. `read_csv()` checks the columns and rejects foreign files.
- **JSON**: run parameters, every change made on pause (what and when), start/stop time, stop reason, point count, and how much history was dropped if the 6 h limit was hit.
- **SVG** (`compare_csv.py`): a `matplotlib.figure.Figure` without pyplot; `path.simplify` is off, so every point is drawn; `svg.fonttype: none` keeps text as text. Width = duration / 2 s per inch (`SVG_SECONDS_PER_INCH`), at least 13 in. SVG was chosen over PNG/PDF because Matplotlib cannot draw rasters wider than 65 536 px and PDF pages are limited to 200 in.
- **Step metrics** for the first SP step: overshoot, rise time 10–90 %, settling time ±2 %, IAE, final MSE.

| Run | SVG width | Size | Build time |
|---|---|---|---|
| 10 s, Compare | 13 in (minimum) | 0.3 MB | < 1 s |
| 25 min, Compare | 753 in (~19 m) | 39 MB | ~4 s |
| 6 h, Compare | ~10 800 in | ~590 MB | up to a few minutes (the GUI warns about this) |

## COM protocol and connecting a real motor

### Protocol

ASCII, one line per message, LF by default; port settings are the same on both ends (default 115200 baud, 8 data bits, no parity, 1 stop bit, no flow control).

| Direction | Message | Meaning |
|---|---|---|
| program → motor | `SP,u` e.g. `50.0000,12.3456` | setpoint and control signal (a bare `u` is also accepted) |
| motor → program | `PV` e.g. `48.1234` | measured output, one reply per request |
| program → motor | `?` | probe |
| motor → program | `MOTOR,<description>` | probe answer |

After a timeout the program sends `?` as a barrier and drops late replies until `MOTOR,…` arrives, so an old PV is never taken for a new one. Non-numeric, NaN and infinite replies are rejected. On stop the program sends `u = 0`.

### A microcontroller is required

The project cannot be wired to a motor directly. A COM port (or USB-UART adapter) only carries text at signal levels: it cannot power a motor, generate PWM or read an encoder. Connect the motor **through a microcontroller** (Arduino, STM32, ESP32, …) whose firmware:

1. speaks the protocol above on its UART with the same port settings;
2. turns `u` into a drive command (PWM duty and direction for an H-bridge or motor driver);
3. measures the output (encoder, tachometer, current sensor…) and sends it back as `PV`;
4. replies well within one period `dt_real` (10 ms by default): with real-time sync on, a missing reply stops the run;
5. ideally stops the motor by itself when requests stop coming (watchdog), because after a link break the program cannot send `u = 0`.

`com_motor.py` does the same job in software and can serve as a reference for the firmware.

### Scaling multipliers in the firmware

The program works in its own units (SP = 100, |u| ≤ lim = 100). For the best result, the firmware should scale all three signals with multipliers:

| Signal | In the firmware | Example |
|---|---|---|
| control `u` | `drive = k_u · u` | PWM 0…255 at lim = 100 → `k_u = 2.55` |
| process value `PV` | `PV_sent = k_pv · measured` | 0…3000 rpm → 0…100 → `k_pv = 1/30` |
| setpoint `SP` | `SP_physical = k_sp · SP` | `k_sp = 1/k_pv`, if the firmware uses SP (display, local limits) |

The controller then sees a plant with gain `K_eff = k_pv · K_motor · k_u`, where `K_motor` is the steady-state measured output per unit of drive command (from an open-loop step). Choose `k_u` and `k_pv` so that:

- `K_eff` falls into the range where the NN-PID is most stable ([next section](#where-the-nn-pid-is-most-stable)); for the COM mode with dt_real = 10 ms that is roughly `1 ≤ K_eff ≤ 5·T1`;
- `K_eff · lim` is larger than the largest setpoint, otherwise SP cannot be reached with |u| ≤ lim;
- ±lim maps to the full safe drive range of the motor driver.

Multipliers change only the gain. The time constants T1 and T2 are physical properties of the motor and cannot be scaled this way. With the default NN settings, no tested gain was stable for plants faster than T1 ≈ 0.2 s at dt_real = 10 ms. Such a motor would need narrower NN gain bounds; this has not been tested.

## Where the NN-PID is most stable

Measured with a simulation sweep on 19.12.2026: 1728 runs, including fixed-PID runs for comparison. The NN-PID used the default settings from `.pid3_defaults`: start gains, gain bounds, 5 neurons, lr = 0.02, lim = 100.

- **Plant grid:** K ∈ {0.5, 1, 2, 5, 10, 20, 50}; T1, T2 ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2} s. The model is symmetric in T1 and T2, so T1 is the larger time constant.
- **Scenario:** SP = 100 for 10 s, then SP = 50 for 10 s (as in `experiments.py`, but longer).
- **Step:** dt = 1 ms (simulation mode) and dt = 10 ms (the COM-mode period, without port delays).
- **Network seeds:** 0, 1 and 2.
- **"Stable" means:** both steps settle into the ±2 % band within 9 s; overshoot ≤ 5 %; no sustained oscillation (peak-to-peak over the last 2 s ≤ 0.5 % of SP); final error ≤ 1 %. This must hold for all three seeds.

Each cell lists the values of **T2** (s) for which the NN-PID is stable; "—" means none, "unreachable" means K·lim < SP.

**Simulation, dt = 1 ms**

| K \ T1, s | ≤ 0.05 | 0.1 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| 0.5 | unreachable | unreachable | unreachable | unreachable | unreachable | unreachable |
| 1 | — | 0.01 | ≤ 0.2 | ≤ 0.05 | ≤ 0.05 | — (slow, u at lim) |
| 2 | — | — | ≤ 0.05; 0.2 | ≤ 0.1 | ≤ 0.1 | ≤ 0.1 |
| 5 | — | — | — | ≤ 0.05 | ≤ 0.1 | ≤ 0.1 |
| 10 | — | — | — | 0.01 | ≤ 0.05 | ≤ 0.1 |
| 20 | — | — | — | — | 0.01 | ≤ 0.05 |
| 50 | — | — | — | — | — | — |

**COM mode, dt = 10 ms**

| K \ T1, s | ≤ 0.05 | 0.1 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| 0.5 | unreachable | unreachable | unreachable | unreachable | unreachable | unreachable |
| 1 | — | — | ≤ 0.2 | ≤ 0.2 | ≤ 0.2 | — (slow, u at lim) |
| 2 | — | — | — | ≤ 0.2 | ≤ 0.2 | ≤ 0.1 |
| 5 | — | — | — | — | ≤ 0.1 | ≤ 0.1 |
| 10 | — | — | — | — | 0.05 | ≤ 0.1 |
| 20 | — | — | — | — | — | 0.05 |
| 50 | — | — | — | — | — | — |

**Rule of thumb** (with the default NN settings and SP/lim):

| Mode | The NN-PID is most stable when |
|---|---|
| Simulation, dt = 1 ms | 1 ≤ K ≤ 10·T1, 0.2 s ≤ T1 ≤ 2 s (≤ 1 s at K = 1), T2 ≤ 0.05 s |
| COM, dt = 10 ms | 1 ≤ K ≤ 5·T1, 0.2 s ≤ T1 ≤ 2 s (≤ 1 s at K = 1), T2 ≤ 0.1 s |

The safest zone, stable in both modes, is **T2 ≤ 0.05 s with either K = 1…2 and T1 = 0.5…1 s, or K = 2…5 and T1 = 1…2 s**. The default plant (K = 1, T1 = 0.2 s, T2 = 0.05 s) is stable in both modes. Outside these ranges:

- **Fast plant (T1 ≤ 0.1 s).** The only stable case is K = 1 with T2 = 0.01 s at dt = 1 ms. Most of these runs oscillate: 31 of 60 at 1 ms and 55 of 60 at 10 ms. Usually u chatters between ±lim; the other runs overshoot.
- **Large K with a small T2.** The NN-PID chatters as well. At dt = 10 ms this happens even with a slow T1, for example K = 10 with T1 = 1 s or K = 20 with T1 = 2 s, both at T2 ≤ 0.02 s.
- **Close time constants (T2 ≥ 0.2–0.5 s).** Overshoot above 20 % or a slowly decaying oscillation, almost always after the downward step 100 → 50.
- **K below SP/lim (below 1 with the defaults).** SP cannot be reached. At K = 1, u sits at lim in steady state, and with T1 = 2 s settling takes about 8 s.

The fixed PID (Kp = 12, Ki = 4, Kd = 1) was run on the same grid for comparison, with seed 0 for the NN-PID. The NN-PID was stable in **54 vs 42** grid cells at dt = 1 ms and in **44 vs 26** cells at dt = 10 ms. The seeds disagreed only in 13 boundary cells out of 360 that were checked with all three seeds.

## Testing

The test suite uses `unittest` and `unittest.mock`: 37 tests in 7 files. No hardware is needed: `tests/fake_serial.py` replaces the COM port (it answers like a healthy motor, stays silent, sends garbage or NaN, or breaks the link mid-run), and GUI windows are hidden.

```powershell
python -m unittest discover -s tests -v                    # all tests, with names
python -m unittest discover -s tests -p test_params.py     # one file
```

Run from the project folder (where `PID4.py` is), with the same packages as the program. One test runs `com_motor.py` on a real com0com pair and is skipped unless a second free pair is given:

```powershell
$env:PID_TEST_PORT = "CNCA1"
$env:PID_TEST_MOTOR_PORT = "CNCB1"
python -m unittest discover -s tests -v
```

```mermaid
flowchart LR
    subgraph TESTS["tests/"]
        TSP["test_sp_change.py · 4"]
        TLB["test_link_break.py · 5"]
        TPA["test_params.py · 7"]
        TSL["test_serial_link.py · 6"]
        TRT["test_realtime.py · 3"]
        TCE["test_csv_export.py · 7"]
        TGS["test_gui_save.py · 5"]
        FS["fake_serial.py<br/>FakeSerial"]
    end

    FS -. "mock.patch.object(serial_link, 'open_serial')" .-> SL["serial_link.py"]
    TSL --> SL
    TLB --> SL
    TLB --> CL["control_loop.py"]
    TLB -. "com0com only" .-> MOT["com_motor.py"]
    TRT --> CL
    TSP --> CL
    TSP --> LP["loop_process.py"]
    TPA --> GUI["PID4.py"]
    TPA --> PM["pid_models.py · plant_emulator.py · neural_pid.py"]
    TCE --> CSV["csv_logger.py"]
    TCE --> CMP["compare_csv.py"]
    TGS --> GUI
```

| File | What it checks | Tests |
|---|---|---|
| `test_sp_change.py` | SP change on the fly for both controllers, lim change, changes recorded in CSV and JSON | 4 |
| `test_link_break.py` | COM link break, silent motor (strict and relaxed sync), zero control after stop, killed emulator process on a real com0com pair | 5 |
| `test_params.py` | boundary and invalid inputs, output limit, plant stability, NN gains stay in bounds for extreme errors | 7 |
| `test_serial_link.py` | ASCII protocol, rejection of bad and non-finite replies, timeout and recovery | 6 |
| `test_realtime.py` | real-time sync: keeps up, lag over tolerance is an error, without sync it catches up | 3 |
| `test_csv_export.py` | CSV/JSON write and read-back, 6 h history limit, step metrics, SVG with every point and the right width | 7 |
| `test_gui_save.py` | save, compare and reset buttons in the real program window | 5 |

**Result** (19.12.2026, Python 3.14, Windows 11):

```text
Ran 37 tests in 40.686s

OK (skipped=1)
```

The skipped test is the com0com one. Lines like `invalid command name "…idle_draw"` during `test_gui_save.py` come from Matplotlib after a test window is closed and are harmless.

Boundary testing found and fixed six input-validation bugs: fields accepted `nan`, `inf` and `1e400`; a large seed crashed the start (now 0 … 2^63 − 1); a negative momentum crashed PyTorch (now 0 ≤ momentum < 1); the number of neurons was unlimited (now ≤ 1000); negative run time and negative lag tolerance are now rejected with an explanation.

## Experiment results

`experiments.py`, 10 s per run, SP = 100, changed to 50 at 5 s on the fly; default parameters. In simulation both controllers run at once («Порівняння»); in COM mode they run one after another through the com0com pair CNCA0 ↔ CNCB0 with `com_motor.py`. Metrics are for the first step 0 → 100.

| Mode | Controller | Overshoot, % | Rise 10–90 %, s | Settling ±2 %, s | IAE | MSE (end) |
|---|---|---|---|---|---|---|
| simulation | NN-PID | 0.0 | 0.60 | 1.89 | 38.04 | 161.57 |
| simulation | fixed PID | 0.0 | 0.47 | 4.31 | 47.12 | 161.90 |
| COM port | NN-PID | 0.0 | 0.72 | 3.50 | 53.61 | 176.86 |
| COM port | fixed PID | 0.0 | 0.48 | 4.31 | 48.36 | 169.63 |

In simulation the NN-PID settles more than twice as fast and has 19 % lower IAE. Through the COM port it still settles faster, but its IAE is higher: with a 10 ms step instead of 1 ms the network makes ten times fewer learning steps. The CSV, JSON and SVG files are in `results/`, together with `example_25min_compare.svg` (25 min of simulation, SP changed every 2.5 min, with load).

## Known limitations

- Connecting to a port runs in the GUI thread, so the window can freeze for up to ~1 s.
- A 6-hour comparison SVG takes up to a few minutes to build and is hard for a browser to open.
- The NN-PID has not been tested with plant parameters changing during a run.
- With the default NN settings, the NN-PID is not stable for fast plants (T1 ≤ 0.1 s) or for large K ([details](#where-the-nn-pid-is-most-stable)).

## Sources

1. Kumari K., Shankar G., Kumari S., Gupta S. Load Frequency Control using ANN-PID Controller. *1st IEEE International Conference on Power Electronics, Intelligent Control and Energy Systems (ICPEICES-2016)*. 2016.
2. Al-Waeli K. H., Ramli R., Haris S. M., Zulkoffli Z. B., Amiri M. S. Offline ANN-PID Controller Tuning on a Multi-Joints Lower Limb Exoskeleton for Gait Rehabilitation. *IEEE Access*. 2021.
3. Abood A. A., Tuaimah F. M., Maktoof A. H. Modeling of SVC Controller based on Adaptive PID Controller using Neural Networks. *International Journal of Computer Applications*. 2012. Vol. 59, No. 6. P. 9–16. DOI: [10.5120/9551-4007](https://doi.org/10.5120/9551-4007).
4. Python 3 Documentation: The Python Standard Library (multiprocessing, threading, queue, csv, json, unittest, unittest.mock, tkinter). <https://docs.python.org/3/library/>
5. PyTorch Documentation. <https://pytorch.org/docs/stable/>
6. Matplotlib Documentation. <https://matplotlib.org/stable/>
7. NumPy Documentation. <https://numpy.org/doc/stable/>
8. pySerial Documentation. <https://pyserial.readthedocs.io/>
9. com0com — Null-modem emulator. <https://com0com.sourceforge.net/>
10. Anthropic. Claude Opus 5.5 (large language model) in Claude Code: help with writing part of the code, the tests, the reports and this documentation. <https://www.anthropic.com/claude>
