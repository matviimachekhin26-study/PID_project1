# ПІД без нейромережі і базові значення
import json
import os


class CanonicalPID:
    def __init__(self, Kp, Ki, Kd, min_output, max_output, dt):
        self.a1 = -1.0
        self.a2 = 0.0

        self.update_coefficients(Kp, Ki, Kd, min_output, max_output, dt)

        self.w1 = 0.0
        self.w2 = 0.0

    def update_coefficients(self, Kp, Ki, Kd, min_output, max_output, dt):
        self.dt = dt
        self.max_output, self.min_output = max_output, min_output

        self.b0 = Kp + Ki * dt + Kd / dt
        self.b1 = -Kp - 2.0 * Kd / dt
        self.b2 = Kd / dt

    def compute(self, error):
        w0 = error - self.a1 * self.w1 - self.a2 * self.w2
        v = self.b0 * w0 + self.b1 * self.w1 + self.b2 * self.w2

        output = max(self.min_output, min(self.max_output, v))

        if self.b0 != 0:
            w0_sat = (output - self.b1 * self.w1 - self.b2 * self.w2) / self.b0
        else:
            w0_sat = w0

        self.w2 = self.w1
        self.w1 = w0_sat

        return output


class FixedPIDController:
    # ПІД з постійними коефіцієнтами

    def __init__(self, Kp, Ki, Kd, lim, dt):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.lim, self.dt = lim, dt
        self.pid = CanonicalPID(Kp, Ki, 0.0, -lim, lim, dt)  # на першому кроці Kd = 0
        self.k = 0
        self.ai_time = 0.0  # ШІ немає

    def gains(self):
        return self.Kp, self.Ki, self.Kd

    def set_gains(self, Kp, Ki, Kd):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        if self.k > 0:
            self.pid.update_coefficients(Kp, Ki, Kd, -self.lim, self.lim, self.dt)

    def set_lim(self, lim):
        self.lim = lim
        if self.k > 0:
            self.pid.update_coefficients(self.Kp, self.Ki, self.Kd, -lim, lim, self.dt)
        else:
            self.pid.update_coefficients(self.Kp, self.Ki, 0.0, -lim, lim, self.dt)

    def step(self, SP, PV):
        control = self.pid.compute(SP - PV)

        # Kd вмикається з другого кроку, аби не створювати стрибку похідної
        if self.k == 1:
            self.pid.update_coefficients(self.Kp, self.Ki, self.Kd, -self.lim, self.lim, self.dt)

        self.k += 1
        return control


DEFAULTS_FILE = ".pid3_defaults"


def load_defaults():
    # Базові значення зі службового файлу. Написано з допомогою ШІ.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULTS_FILE)
    if os.name == "nt":  # прихований файл у Windows
        try:
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(path, 0x02)
        except Exception:
            pass
    with open(path, encoding="utf-8") as f:
        return json.load(f)
