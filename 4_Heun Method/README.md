# Metode Heun (Heun Method / Runge-Kutta Orde 2)

Implementasi mandiri lintas bahasa (Python, JavaScript, dan Java), pengujian unit otomatis, simulasi sistem osilator harmonik teredam (3 rezim redaman), eksperimen matematis (orde konvergensi $O(h^2)$, korektor iteratif, dan osilator non-linear Duffing), serta perbandingan kinerja melawan `scipy.integrate.solve_ivp` (`RK23` dan `RK45`).

---

## Ringkasan Matematis

Dari bentuk umum **Runge-Kutta Orde 2 (RK2)** $y_{n+1} = y_n + (a_1 k_1 + a_2 k_2)h$ dengan syarat $a_1+a_2=1$, $a_2 p_1 = \frac{1}{2}$, dan $a_2 q_{11} = \frac{1}{2}$, pemilihan $a_1 = a_2 = \frac{1}{2}$ dan $p_1 = q_{11} = 1$ menghasilkan **Metode Heun (Prediktor-Korektor)**:

$$\mathbf{k}_1 = \mathbf{f}(t_n, \mathbf{y}_n)$$
$$\tilde{\mathbf{y}}_{n+1} = \mathbf{y}_n + h \mathbf{k}_1$$
$$\mathbf{k}_2 = \mathbf{f}(t_n + h, \tilde{\mathbf{y}}_{n+1})$$
$$\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$$

- **Galat lokal:** $O(h^3)$ | **Galat global:** $O(h^2)$
- **Model Osilator Harmonik Teredam** $m\ddot{x} + b\dot{x} + kx = 0$ direduksi ke sistem vektor $\mathbf{y} = [x, v]^T$:
  $$\dot{x} = v, \qquad \dot{v} = -\frac{b}{m}v - \frac{k}{m}x$$
- **Klasifikasi 3 Rezim Redaman** berdasarkan diskriminan $\Delta = b^2 - 4mk$:
  1. **Underdamped** ($\Delta < 0$): $x(t) = e^{-\gamma t}(A\cos\omega_d t + B\sin\omega_d t)$
  2. **Critically Damped** ($\Delta = 0$): $x(t) = (A + Bt)e^{-\gamma t}$
  3. **Overdamped** ($\Delta > 0$): $x(t) = C_1 e^{r_1 t} + C_2 e^{r_2 t}$

---

## Struktur Folder

```text
3_Heun Method/
├── CATATAN - (Heun Method).txt
├── README.md
├── dokumen/
│   └── JURNAL - (Heun Method) Implementasi Runge-Kutta Orde 2 dengan Metode Heun untuk Analisis Osilator Harmonik Teredam.pdf
├── draft/                                                # Arsip lama (dipertahankan utuh)
├── lib/
│   ├── LIBRARY - (Heun Method) Math Library.py           # Library mandiri Python (Heun, Heun Iteratif, RK2, Osilator 3 Rezim, Duffing)
│   ├── TEST - (Heun Method) Math Library.py              # Pengujian unit Python (unittest)
│   ├── LIBRARY - (Heun Method) Math Library.js           # Library mandiri JavaScript (Node.js)
│   ├── TEST - (Heun Method) Math Library.js              # Pengujian unit JavaScript
│   └── LIBRARY - (Heun Method) Math Library.java         # Library mandiri Java + self-test
├── outputs/
│   └── LAPORAN - (Heun Method) Simulasi Osilator Teredam.csv
├── src/
│   ├── IMPLEMENTASI - (Heun Method) Osilator Harmonik Teredam.py
│   ├── EKSPERIMEN - (Heun Method) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Heun Method) Manual vs Library.py
└── visualisasi/
    ├── VISUALISASI - (Heun Method) Simpangan Osilator Heun vs Eksak.png
    ├── VISUALISASI - (Heun Method) Galat Absolut Osilator terhadap Waktu.png
    ├── VISUALISASI - (Heun Method) Diagram Fasa Osilator Teredam.png
    ├── VISUALISASI - (Heun Method) Orde Konvergensi Heun vs Euler.png
    ├── VISUALISASI - (Heun Method) Perbandingan Tiga Rezim Redaman.png
    ├── VISUALISASI - (Heun Method) Perbandingan Euler vs Heun 1-Korektor vs Heun Iteratif.png
    ├── VISUALISASI - (Heun Method) Peluruhan Energi Osilator Duffing Non-Linear.png
    ├── VISUALISASI - (Heun Method) Perbandingan Akurasi Manual vs SciPy.png
    └── VISUALISASI - (Heun Method) Perbandingan Evaluasi Fungsi Manual vs SciPy.png
```

---

## Cara Menjalankan

### 1. Pengujian Unit Lintas Bahasa
```powershell
python "lib/TEST - (Heun Method) Math Library.py"
node "lib/TEST - (Heun Method) Math Library.js"
java "lib/LIBRARY - (Heun Method) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src/IMPLEMENTASI - (Heun Method) Osilator Harmonik Teredam.py"
python "src/EKSPERIMEN - (Heun Method) Eksperimen Matematis Mandiri.py"
python "src/PERBANDINGAN - (Heun Method) Manual vs Library.py"
```

---

## Ringkasan Hasil Verifikasi

| Pengujian / Eksperimen | Hasil Utama Terverifikasi |
| :--- | :--- |
| **Unit Test (Python / JS / Java)** | Seluruh pengujian lulus (`PolyErr = 0.00e+00`, orde $p \approx 2.09$, 3 rezim redaman cocok eksak). |
| **Simulasi Osilator ($m=1.5, k=26.8, b=0.9, t\in[0,20]$)** | $h=0.1\text{ s}$: RMSE $0.1543\text{ m}$; $h=0.01\text{ s}$: RMSE $0.00150\text{ m}$ (reduksi galat $\sim 103\times$). |
| **Orde Konvergensi ($y'=-1.5y$)** | Slope log-log Euler $p = 0.9873$ vs Heun $p = 2.0817$ (Heun $157.5\times$ lebih teliti di $h=0.0125$). |
| **Tiga Rezim Redaman ($h=0.02\text{ s}$)** | Underdamped RMSE $3.75\times 10^{-3}\text{ m}$; Critically Damped $1.42\times 10^{-4}\text{ m}$; Overdamped $9.44\times 10^{-5}\text{ m}$. |
| **Korektor Iteratif & Osilator Duffing** | Heun iteratif memangkas RMSE linear $0.114 \to 0.056\text{ m}$ dan menjaga energi akhir Duffing (galat $1.86\times 10^{-3}\text{ J}$ vs Euler $6.76\text{ J}$). |
| **Heun Mandiri vs SciPy (`RK23`, `RK45`)** | Heun $h=0.01$ (`nfev=4000`, $5.86\text{ ms}$, RMSE $1.50\times 10^{-3}$); SciPy `RK45` (`nfev=2780`, $63.24\text{ ms}$, RMSE $6.89\times 10^{-7}$). |
