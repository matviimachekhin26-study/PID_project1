import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
 
torch.set_default_dtype(torch.float64)
 
 
class Engine:
    def __init__(self, K, T1, T2, dt):
        self.update_coefficients(K, T1, T2, dt)
 
        self.w1 = 0.0
        self.w2 = 0.0
 
    def update_coefficients(self, K, T1, T2, dt):
        alpha1 = dt / T1
        alpha2 = dt / T2
 
        D = (1.0 + alpha1) * (1.0 + alpha2)
 
        self.a1 = -(2.0 + alpha1 + alpha2) / D
        self.a2 = 1.0 / D
 
        self.b0 = K * alpha1 * alpha2 / D
 
    def compute(self, control):
        power = self.b0 * control - self.a1 * self.w1 - self.a2 * self.w2
 
        self.w2 = self.w1
        self.w1 = power
 
        return power
 
 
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
 
    def forward(self, x):
        h = torch.tanh(self.hidden(x))

        return self.K_min + self.k_range * torch.sigmoid(self.out(h))
 
 
def read_params(path):
    #Читає рядки «назва = значення»; усе після # — коментар, порожні рядки пропускаються. Написано з допомогою ШІ.

    params = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"{path}, рядок {n}: очікується «назва = значення», отримано «{line}»")
            key, value = line.split("=", 1)
            params[key.strip()] = float(value)
    return params
 

# Ввід параметрів 
p = read_params("input.txt")

K, T1, T2 = p["K"], p["T1"], p["T2"]
dt, total_time, SP = p["dt"], p["total_time"], p["SP"]
Kp, Ki, Kd, lim = p["Kp"], p["Ki"], p["Kd"], p["lim"]
 
K_min = np.array([p["Kp_min"], p["Ki_min"], p["Kd_min"]])
K_max = np.array([p["Kp_max"], p["Ki_max"], p["Kd_max"]])
 
# Ініціалізація нейромережі
hidden = int(p["hidden"])
lr = p["lr"]
momentum = p["momentum"]
seed = int(p["seed"])

torch.manual_seed(seed)
net = GainNet(K_min, K_max, np.array([Kp, Ki, Kd]), hidden)
optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)

# Ініціалізація симуляції (на першій ітерації Kd є 0, аби не створювати стрибку похідної)
engine = Engine(K, T1, T2, dt)
pid = CanonicalPID(Kp, Ki, 0.0, -lim, lim, dt)

# Ініціалізація графіків
steps = int(round(total_time / dt))
tpoints = np.arange(steps) * dt

spoints = np.full(steps, SP)
ppoints = np.zeros(steps)
opoints = np.zeros(steps)
kpoints = np.zeros((steps, 3))
 
scale = SP if SP != 0 else 1.0
plant_sign = np.sign(K)
 
PV = 0.0
prev_error = SP - PV
d_error, i_error = 0, 0
prev_gains, prev_phi = None, None
 
for i in range(steps):
    error = SP - PV

    # Крок навчання
    if i != 0:
        optimizer.zero_grad()
        prev_gains.backward(torch.tensor(-(error / scale) * plant_sign * prev_phi / lim))
        optimizer.step()
 
    # формування коефіцієнтів мережі
    d_error = (error - prev_error) / dt
    i_error += error * dt
    x = torch.tensor([error, d_error, i_error, SP]) / scale
    gains = net(x)
    kp, ki, kd = gains.detach().tolist()
 
    # встановлення нових коефіцієнтів (на першій ітерації Kd є 0, аби не створювати стрибку похідної)
    pid.update_coefficients(kp, ki, kd if i > 0 else 0.0, -lim, lim, dt)

    # крок циклу симуляції
    control = pid.compute(error)
    PV = engine.compute(control)

    # збереження необхідних даних попереднього кроку для наступного
    saturated = abs(control) >= lim
    prev_phi = np.zeros(3) if saturated else np.array([error, i_error, d_error])
    prev_gains = gains
    prev_error = error
 
    ppoints[i] = control
    opoints[i] = PV
    kpoints[i] = kp, ki, kd
 
#показ плоту написаний ШІ
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
ax1.plot(tpoints, spoints, 'r--', label='Уставка (SP)')
ax1.plot(tpoints, opoints, 'b-', label='Вихід об\'єкта (PV / opoints)')
ax1.plot(tpoints, ppoints, 'g:', label='Сигнал ПІД (Control / ppoints)')
ax1.set_title('Нейромережевий ПІД-регулятор (Канонічна форма)')
ax1.set_ylabel('Значення')
ax1.grid(True)
ax1.legend()
 
ax2.plot(tpoints, kpoints[:, 0], label='Kp')
ax2.plot(tpoints, kpoints[:, 1], label='Ki')
ax2.plot(tpoints, kpoints[:, 2], label='Kd')
ax2.set_title('Коефіцієнти, які видає нейромережа')
ax2.set_xlabel('Час (с)')
ax2.set_ylabel('Значення')
ax2.grid(True)
ax2.legend()
plt.tight_layout()
plt.show()
 