# ПІД з нейромережею (етап 2), покроково
import time
import numpy as np
import torch
import torch.nn as nn

from pid_models import CanonicalPID

torch.set_default_dtype(torch.float64)


class GainNet(nn.Module):
    def __init__(self, K_min, K_max, k_init, hidden):
        super().__init__()
        self.K_min = torch.tensor(K_min)
        self.k_range = torch.tensor(K_max - K_min)
        self.hidden = nn.Linear(4, hidden)
        self.out = nn.Linear(hidden, 3)

        with torch.no_grad():
            self.out.weight.mul_(0.1)
            frac = torch.tensor((k_init - K_min) / np.maximum(K_max - K_min, 1e-12))
            self.out.bias.copy_(torch.logit(frac.clamp(0.01, 0.99)))

    def set_output(self, gains, h, K_min, K_max):
        # нові межі; мережа видає саме `gains`, навчені ваги не змінюються
        with torch.no_grad():
            self.K_min = torch.tensor(K_min)
            self.k_range = torch.tensor(K_max - K_min)
            frac = torch.tensor((np.clip(gains, K_min, K_max) - K_min) / np.maximum(K_max - K_min, 1e-12))
            self.out.bias.copy_(torch.logit(frac.clamp(1e-4, 1 - 1e-4)) - self.out.weight @ h)

    def forward(self, x):
        h = torch.tanh(self.hidden(x))

        return self.K_min + self.k_range * torch.sigmoid(self.out(h))


class NeuralPIDController:
    # ПІД, коефіцієнти якого видає нейромережа

    def __init__(self, Kp, Ki, Kd, lim, dt, K_min, K_max, hidden, lr, momentum, seed, plant_sign=1.0):
        torch.manual_seed(int(seed))
        self.net = GainNet(np.array(K_min, dtype=float), np.array(K_max, dtype=float),
                           np.array([Kp, Ki, Kd], dtype=float), int(hidden))
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=lr, momentum=momentum)

        # на першій ітерації Kd є 0, аби не створювати стрибку похідної
        self.pid = CanonicalPID(Kp, Ki, 0.0, -lim, lim, dt)
        self.lim, self.dt, self.plant_sign = lim, dt, plant_sign

        self.k = 0
        self.prev_error = None
        self.i_error = 0.0
        self.prev_gains, self.prev_phi = None, None
        self.last_gains = (Kp, Ki, Kd)
        self.last_x = torch.zeros(4)
        self.K_min, self.K_max = np.array(K_min, dtype=float), np.array(K_max, dtype=float)
        self.ai_time = 0.0  # час НМ на кроці, с

    # зміна параметрів на паузі
    def set_lim(self, lim):
        self.lim = lim

    def set_training(self, lr, momentum):
        for group in self.optimizer.param_groups:
            group["lr"], group["momentum"] = lr, momentum

    def set_gains(self, Kp, Ki, Kd, K_min=None, K_max=None):
        # нові поточні коефіцієнти і межі
        if K_min is not None:
            self.K_min, self.K_max = np.array(K_min, dtype=float), np.array(K_max, dtype=float)
        gains = np.clip([Kp, Ki, Kd], self.K_min, self.K_max)
        with torch.no_grad():
            h = torch.tanh(self.net.hidden(self.last_x))
        self.net.set_output(gains, h, self.K_min, self.K_max)
        self.last_gains = tuple(gains.tolist())
        self.prev_gains = None  # один крок без навчання

    def gains(self):
        return self.last_gains

    def step(self, SP, PV):
        error = SP - PV
        scale = SP if SP != 0 else 1.0
        if self.prev_error is None:
            self.prev_error = error
        ai_start = time.perf_counter()

        # Крок навчання
        if self.k != 0 and self.prev_gains is not None:
            self.optimizer.zero_grad()
            self.prev_gains.backward(torch.tensor(-(error / scale) * self.plant_sign * self.prev_phi / self.lim))
            self.optimizer.step()

        # формування коефіцієнтів мережі
        d_error = (error - self.prev_error) / self.dt
        self.i_error += error * self.dt
        x = torch.tensor([error, d_error, self.i_error, SP]) / scale
        gains = self.net(x)
        self.last_x = x
        kp, ki, kd = gains.detach().tolist()
        self.ai_time = time.perf_counter() - ai_start

        # встановлення нових коефіцієнтів і крок регулятора
        self.pid.update_coefficients(kp, ki, kd if self.k > 0 else 0.0, -self.lim, self.lim, self.dt)
        control = self.pid.compute(error)

        # збереження необхідних даних для наступного кроку
        saturated = abs(control) >= self.lim
        self.prev_phi = np.zeros(3) if saturated else np.array([error, self.i_error, d_error])
        self.prev_gains = gains
        self.prev_error = error
        self.last_gains = (kp, ki, kd)
        self.k += 1

        return control
