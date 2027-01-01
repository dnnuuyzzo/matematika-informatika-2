# Metode Euler (Euler Method)

## Konsep Matematis
Metode Euler merupakan metode numerik orde pertama untuk menyelesaikan Persamaan Diferensial Biasa (PDB) masalah nilai awal:

$$\frac{dy}{dx} = f(x, y), \quad y(x_0) = y_0$$

### 1. Euler Eksplisit (Forward Euler)
$$y_{n+1} = y_n + h \cdot f(x_n, y_n)$$
- Galat pemotongan lokal: $O(h^2)$, galat global: $O(h)$.

### 2. Euler Termodifikasi (Heun / Improved Euler)
$$k_1 = f(x_n, y_n), \quad k_2 = f(x_n + h, y_n + h k_1)$$
$$y_{n+1} = y_n + \frac{h}{2}(k_1 + k_2)$$
- Galat global: $O(h^2)$.

### 3. Euler Implisit (Backward Euler)
$$y_{n+1} = y_n + h \cdot f(x_{n+1}, y_{n+1})$$
- Diselesaikan pada setiap langkah menggunakan iterasi Newton-Raphson 1D.
- Stabil tanpa syarat (*unconditionally stable*) untuk persamaan linear $y' = \lambda y$ dengan $\text{Re}(\lambda) < 0$.
