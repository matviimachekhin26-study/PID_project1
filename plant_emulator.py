# Двигун для моделювання: K / ((T1*s + 1)(T2*s + 1))


class Engine:
    def __init__(self, K, T1, T2, dt):
        self.update_coefficients(K, T1, T2, dt)

        self.w1 = 0.0
        self.w2 = 0.0

    def update_coefficients(self, K, T1, T2, dt):
        # стан зберігається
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
