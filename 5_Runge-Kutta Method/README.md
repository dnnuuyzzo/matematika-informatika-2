# Metode Runge-Kutta Orde 4 (Runge-Kutta Method)

Implementasi mandiri lintas bahasa (Python, JavaScript, dan Java), pengujian unit otomatis, studi kasus simulasi lintasan peluru 2D (medan gravitasi ideal dan hambatan udara kuadratik non-linear), eksperimen matematis, serta perbandingan kinerja melawan `scipy.integrate.solve_ivp` (`RK45`).

---

## Ringkasan Matematis

Untuk menyelesaikan sistem Persamaan Diferensial Biasa (PDB) masalah nilai awal $\mathbf{y}' = \mathbf{f}(t, \mathbf{y})$ dengan $\mathbf{y}(t_0) = \mathbf{y}_0$, **Metode Runge-Kutta Orde 4 (RK4 Klasik)** menghitung empat kemiringan pada setiap langkah $h$:

$$\mathbf{k}_1 = \mathbf{f}(t_n, \mathbf{y}_n)$$
$$\mathbf{k}_2 = \mathbf{f}\!\left(t_n + \frac{h}{2},\; \mathbf{y}_n + \frac{h}{2}\mathbf{k}_1\right)$$
$$\mathbf{k}_3 = \mathbf{f}\!\left(t_n + \frac{h}{2},\; \mathbf{y}_n + \frac{h}{2}\mathbf{k}_2\right)$$
$$\mathbf{k}_4 = \mathbf{f}(t_n + h,\; \mathbf{y}_n + h\mathbf{k}_3)$$
$$\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)$$

- **Galat lokal:** $O(h^5)$ | **Galat global:** $O(h^4)$
- **Model Lintasan Peluru 2D** dengan vektor keadaan $\mathbf{y} = [x, y, v_x, v_y]^T$ dan kelajuan $v = \sqrt{v_x^2 + v_y^2}$:
  $$\dot{x} = v_x, \quad \dot{y} = v_y, \quad \dot{v}_x = -\frac{c_d}{m} v v_x, \quad \dot{v}_y = -g - \frac{c_d}{m} v v_y$$
- **Solusi Analitik Ideal** ($c_d / m = 0$):
  $$R = \frac{v_0^2 \sin(2\theta)}{g}, \qquad H_{\max} = \frac{v_0^2 \sin^2\theta}{2g}, \qquad T = \frac{2 v_0 \sin\theta}{g}$$

---

## Struktur Folder

```text
4_Runge-Kutta Method/
├── CATATAN - (Runge-Kutta Method).txt
├── README.md
├── dokumen/
│   └── JURNAL - (Runge-Kutta Method) Implementasi Metode Runge-Kutta dalam Simulasi Lintasan Peluru pada Medan Gravitasi Bumi.pdf
├── draft/                                                  # Arsip lama (dipertahankan utuh)
├── lib/
│   ├── LIBRARY - (Runge-Kutta Method) Math Library.py      # Library mandiri Python (RK4, RK3, RK2, Euler, Proyektil 2D)
│   ├── TEST - (Runge-Kutta Method) Math Library.py         # Pengujian unit Python (unittest)
│   ├── LIBRARY - (Runge-Kutta Method) Math Library.js      # Library mandiri JavaScript (Node.js)
│   ├── TEST - (Runge-Kutta Method) Math Library.js         # Pengujian unit JavaScript
│   └── LIBRARY - (Runge-Kutta Method) Math Library.java    # Library mandiri Java + self-test
├── outputs/
│   └── LAPORAN - (Runge-Kutta Method) Simulasi Lintasan Peluru.csv
├── src/
│   ├── IMPLEMENTASI - (Runge-Kutta Method) Simulasi Lintasan Peluru.py
│   ├── EKSPERIMEN - (Runge-Kutta Method) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Runge-Kutta Method) Manual vs Library.py
└── visualisasi/
    ├── VISUALISASI - (Runge-Kutta Method) Lintasan Peluru Variasi Sudut.png
    ├── VISUALISASI - (Runge-Kutta Method) Jarak Horizontal vs Kecepatan Awal.png
    ├── VISUALISASI - (Runge-Kutta Method) Tinggi Maksimum vs Kecepatan Awal.png
    ├── VISUALISASI - (Runge-Kutta Method) Waktu Tempuh vs Kecepatan Awal.png
    ├── VISUALISASI - (Runge-Kutta Method) Pengaruh Hambatan Udara Non-Linear.png
    ├── VISUALISASI - (Runge-Kutta Method) Orde Konvergensi PDB Eksponensial.png
    ├── VISUALISASI - (Runge-Kutta Method) Orde Konvergensi PDB Osilasi Terpaksa.png
    ├── VISUALISASI - (Runge-Kutta Method) Pergeseran Sudut Optimal akibat Hambatan Udara.png
    ├── VISUALISASI - (Runge-Kutta Method) Efisiensi Komputasi Euler RK2 RK3 RK4.png
    ├── VISUALISASI - (Runge-Kutta Method) Perbandingan Lintasan Manual RK4 vs SciPy RK45.png
    └── VISUALISASI - (Runge-Kutta Method) Perbandingan Efisiensi dan Galat Manual vs SciPy.png
```

---

## Cara Menjalankan

### 1. Pengujian Unit Lintas Bahasa
```powershell
python "lib/TEST - (Runge-Kutta Method) Math Library.py"
node "lib/TEST - (Runge-Kutta Method) Math Library.js"
java "lib/LIBRARY - (Runge-Kutta Method) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src/IMPLEMENTASI - (Runge-Kutta Method) Simulasi Lintasan Peluru.py"
python "src/EKSPERIMEN - (Runge-Kutta Method) Eksperimen Matematis Mandiri.py"
python "src/PERBANDINGAN - (Runge-Kutta Method) Manual vs Library.py"
```

---

## Ringkasan Hasil Verifikasi

| Pengujian / Eksperimen | Hasil Utama Terverifikasi |
| :--- | :--- |
| **Unit Test (Python / JS / Java)** | Seluruh pengujian lulus (`PolyErr = 0.00e+00`, `MaxProjErr <= 1.68e-12`). |
| **Simulasi Proyektil Ideal ($v_0 \in \{20,30,40\}$, $\theta \in \{30^\circ, 45^\circ, 60^\circ\}$)** | RK4 cocok dengan solusi analitik eksak hingga galat maksimum $1.68 \times 10^{-12}$. |
| **Hambatan Udara Non-Linear ($v_0=40\text{ m/s}, 45^\circ$)** | $c_d/m=0.005$ mengurangi jarak $36.66\%$ ($103.41\text{ m}$); $c_d/m=0.015$ mengurangi jarak $60.94\%$ ($63.77\text{ m}$). |
| **Orde Konvergensi Empiris ($y'=-1.5y$ / $y'=\cos(3x)-0.5y$)** | Euler $p \approx 0.99 / 1.01$, RK2 $p \approx 2.08 / 2.01$, RK3 $p \approx 3.08 / 3.06$, RK4 $p \approx 4.08 / 4.00$. |
| **Pergeseran Sudut Optimal $\theta^*$** | Bergeser dari $45^\circ$ (vakum) ke $42^\circ$ ($0.005$), $38^\circ$ ($0.015$), dan $35^\circ$ ($0.030\text{ m}^{-1}$). |
| **RK4 Mandiri vs SciPy RK45 (drag $0.015$)** | RK4 ($h=0.01$): $|\Delta R|=1.58\times 10^{-9}\text{ m}$ (`nfev=1736`, $3.69\text{ ms}$); SciPy RK45: $|\Delta R|=8.98\times 10^{-9}\text{ m}$ (`nfev=200`, $5.84\text{ ms}$). |
