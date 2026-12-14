import os
import time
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
 
        # if self.b0 != 0:
        #     w0_sat = (output - self.b1 * self.w1 - self.b2 * self.w2) / self.b0
        # else:
        #     w0_sat = w0
 
        self.w2 = self.w1
        self.w1 = w0
 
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
 
 
class FixedPIDSimulation:
    def __init__(self, K, T1, T2, dt, total_time, SP, Kp, Ki, Kd, lim):
        self.K, self.T1, self.T2 = K, T1, T2
        
        self.dt, self.total_time, self.SP = dt, total_time, SP
        
        self.Kp, self.Ki, self.Kd, self.lim = Kp, Ki, Kd, lim
 
    def run(self):
        dt, lim, SP = self.dt, self.lim, self.SP
        steps = int(round(self.total_time / dt))
 
        engine = Engine(self.K, self.T1, self.T2, dt)
        pid = CanonicalPID(self.Kp, self.Ki, 0.0, -lim, lim, dt)
 
        ppoints = np.zeros(steps)
        opoints = np.zeros(steps)
 
        PV = 0.0
 
        for i in range(steps):
            error = SP - PV
            control = pid.compute(error)
 
            PV = engine.compute(control)
 
            # Kd вмикається з другого кроку, аби не створювати стрибку похідної
            if i == 1:
                pid.update_coefficients(self.Kp, self.Ki, self.Kd, -lim, lim, dt)
 
            ppoints[i] = control
            opoints[i] = PV
 
        return opoints, ppoints
 
 
class NeuralPIDSimulation:
    def __init__(self, K, T1, T2, dt, total_time, SP, Kp, Ki, Kd, lim,
                 K_min, K_max, hidden, lr, momentum, seed):
        # двигун
        self.K, self.T1, self.T2 = K, T1, T2
        # симуляція
        self.dt, self.total_time, self.SP = dt, total_time, SP
        # стартові коефіцієнти ПІД (з них починає нейромережа) та обмеження керування
        self.Kp, self.Ki, self.Kd, self.lim = Kp, Ki, Kd, lim
        # жорсткі межі коефіцієнтів [Kp, Ki, Kd]
        self.K_min, self.K_max = K_min, K_max
        # нейромережа
        self.hidden, self.lr, self.momentum, self.seed = hidden, lr, momentum, seed
 
    def run(self):
        K = self.K
        dt, lim, SP = self.dt, self.lim, self.SP
        steps = int(round(self.total_time / dt))
 
        # Ініціалізація нейромережі
        torch.manual_seed(self.seed)
        net = GainNet(self.K_min, self.K_max, np.array([self.Kp, self.Ki, self.Kd]), self.hidden)
        optimizer = torch.optim.SGD(net.parameters(), lr=self.lr, momentum=self.momentum)
 
        # Ініціалізація симуляції (на першій ітерації Kd є 0, аби не створювати стрибку похідної)
        engine = Engine(K, self.T1, self.T2, dt)
        pid = CanonicalPID(self.Kp, self.Ki, 0.0, -lim, lim, dt)
 
        ppoints = np.zeros(steps)
        opoints = np.zeros(steps)
        kpoints = np.zeros((steps, 3))
        ai_time = np.zeros(steps)   # час роботи ШІ на кожному кроці, с
 
        scale = SP if SP != 0 else 1.0
        plant_sign = np.sign(K)
 
        PV = 0.0
        prev_error = SP - PV
        d_error, i_error = 0, 0
        prev_gains, prev_phi = None, None
 
        for i in range(steps):
            error = SP - PV
            ai_start = time.perf_counter()
 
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
            ai_time[i] = time.perf_counter() - ai_start
 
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
 
        return opoints, ppoints, kpoints, ai_time
 
 
def read_params(path):
    #Читає рядки «назва = значення»; усе після # — коментар, порожні рядки пропускаються. Написано з допомогою ШІ.
 
    params = {}
    with open(path, encoding="utf-8-sig") as f:   # utf-8-sig прибирає невидимий BOM на початку файлу
        for n, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"{path}, рядок {n}: очікується «назва = значення», отримано «{line}»")
            key, value = line.split("=", 1)
            params[key.strip()] = float(value)
    return params
 
def running_mse(SP, pv):
    # MSE від початку симуляції до кожного моменту: середнє (SP - PV)^2 за кроки 1..k
    e2 = (SP - pv) ** 2
    return np.cumsum(e2) / np.arange(1, len(e2) + 1)
 
 
#показ плоту написаний ШІ
def plot_results(tpoints, SP, pv_fixed, u_fixed, pv_nn, u_nn, k_nn, k_fixed, ai_time):
    fig, (ax1, ax2, ax4, ax3) = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
 
    ax1.plot(tpoints, np.full(len(tpoints), SP), 'r--', label='Уставка (SP)')
    ax1.plot(tpoints, pv_fixed, color='tab:orange', label='PV, фіксований ПІД')
    ax1.plot(tpoints, pv_nn, 'b-', label='PV, ПІД з нейромережею')
    ax1.set_title('Вихід об\'єкта')
    ax1.set_ylabel('Значення')
    ax1.grid(True)
    ax1.legend()
 
    ax2.plot(tpoints, u_fixed, color='tab:orange', label='Control, фіксований ПІД')
    ax2.plot(tpoints, u_nn, 'b-', label='Control, ПІД з нейромережею')
    ax2.set_title('Сигнал керування')
    ax2.set_ylabel('Значення')
    ax2.grid(True)
    ax2.legend()
 
    mse_fixed, mse_nn = running_mse(SP, pv_fixed), running_mse(SP, pv_nn)
    ax4.semilogy(tpoints, mse_fixed, color='tab:orange', label=f'фіксований ПІД, підсумкова MSE = {mse_fixed[-1]:.2f}')
    ax4.semilogy(tpoints, mse_nn, 'b-', label=f'ПІД з нейромережею, підсумкова MSE = {mse_nn[-1]:.2f}')
    ax4.set_title('MSE від початку симуляції (логарифмічна шкала)')
    ax4.set_ylabel('MSE')
    ax4.grid(True, which='both')
    ax4.legend()
 
    colors = ['tab:green', 'tab:purple', 'tab:brown']
    for col, (lab, kf) in enumerate(zip(['Kp', 'Ki', 'Kd'], k_fixed)):
        ax3.plot(tpoints, k_nn[:, col], color=colors[col], label=f'{lab} нейромережі')
        ax3.axhline(kf, color=colors[col], ls='--', lw=1, label=f'{lab} фіксований')
    ax3.set_title(f'Коефіцієнти ПІД та час роботи ШІ на кроці (сумарно {ai_time.sum():.2f} с)')
    ax3.set_xlabel('Час (с)')
    ax3.set_ylabel('Значення')
    ax3.grid(True)
 
    # час роботи ШІ на кроці — на окремій правій осі, у мілісекундах
    ax3t = ax3.twinx()
    ax3t.plot(tpoints, ai_time * 1000, color='0.6', lw=0.5, label='час роботи ШІ на кроці')
    ax3t.set_ylabel('Час роботи ШІ на кроці (мс)')
    ax3.set_zorder(ax3t.get_zorder() + 1)   # коефіцієнти малюються поверх графіка часу
    ax3.patch.set_visible(False)
    lines, labels = ax3.get_legend_handles_labels()
    lines_t, labels_t = ax3t.get_legend_handles_labels()
    ax3.legend(lines + lines_t, labels + labels_t, ncol=3)
 
    plt.tight_layout()
    plt.show()
 
 
def main():
    # Ввід параметрів (один файл для обох симуляцій)
    p = read_params(os.path.join(os.path.dirname(os.path.abspath(__file__)), "PID2_input.txt"))
 
    # коефіцієнти двигуна
    K, T1, T2 = p["K"], p["T1"], p["T2"]
 
    # коефіцієнти симуляції
    dt, total_time, SP = p["dt"], p["total_time"], p["SP"]
    lim = p["lim"]
 
    # коефіцієнти фіксованого ПІД
    Kp, Ki, Kd = p["Kp"], p["Ki"], p["Kd"]
 
    # ПІД з нейромережею: стартові коефіцієнти, жорсткі межі, налаштування мережі
    Kp_nn, Ki_nn, Kd_nn = p["Kp_nn"], p["Ki_nn"], p["Kd_nn"]
    K_min = np.array([p["Kp_min"], p["Ki_min"], p["Kd_min"]])
    K_max = np.array([p["Kp_max"], p["Ki_max"], p["Kd_max"]])
    hidden = int(p["hidden"])
    lr = p["lr"]
    momentum = p["momentum"]
    seed = int(p["seed"])
 
    fixed = FixedPIDSimulation(K, T1, T2, dt, total_time, SP, Kp, Ki, Kd, lim)
    neural = NeuralPIDSimulation(K, T1, T2, dt, total_time, SP, Kp_nn, Ki_nn, Kd_nn, lim,
                                 K_min, K_max, hidden, lr, momentum, seed)
 
    # Симуляція 1: фіксований ПІД
    pv_fixed, u_fixed = fixed.run()
 
    # Симуляція 2: ПІД з нейромережею
    pv_nn, u_nn, k_nn, ai_time = neural.run()       
 
    tpoints = np.arange(len(pv_fixed)) * dt
    plot_results(tpoints, SP, pv_fixed, u_fixed, pv_nn, u_nn, k_nn, (Kp, Ki, Kd), ai_time)
 
 
if __name__ == "__main__":
    main()
 