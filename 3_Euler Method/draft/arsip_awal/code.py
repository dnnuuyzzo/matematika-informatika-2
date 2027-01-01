import numpy as np

def euler_ode(f, t0, y0, t_end, h):
    n_steps = int((t_end - t0) / h)
    t = np.zeros(n_steps + 1)
    y = np.zeros(n_steps + 1)
    t[0], y[0] = t0, y0

    for i in range(n_steps):
        y[i + 1] = y[i] + h * f(t[i], y[i])
        t[i + 1] = t[i] + h

    return t, y

# Contoh: dP/dt = 0.2 * P, P(0) = 100
t, P = euler_ode(lambda t, p: 0.2 * p, t0=0, y0=100, t_end=10, h=0.5)
for ti, pi in zip(t, P):
    print(f"t={ti:.1f} -> P={pi:.2f}")
