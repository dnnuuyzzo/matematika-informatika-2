# Materi 2: Metode Euler (Euler Method)

Folder ini berisi implementasi mandiri, unit test lintas bahasa (Python, JavaScript, Java), simulasi PDB eksponensial & osilator harmonik (termasuk analisis drift energi), eksperimen konvergensi/stabilitas/logistik non-linear, perbandingan dengan `scipy.integrate.solve_ivp` (`RK45`, `BDF`, `Radau`), serta catatan teori lengkap untuk topik **Metode Euler**.

---

## Ringkasan Rumus Matematis Inti

| Komponen | Rumus Matematis |
| :--- | :--- |
| **Masalah Nilai Awal (IVP)** | $\frac{dy}{dx} = f(x, y), \quad y(x_0) = y_0$ |
| **Euler Eksplisit (Forward Euler)** | $y_{n+1} = y_n + h f(x_n, y_n)$ — Galat lokal $O(h^2)$, global $O(h)$ |
| **Syarat Stabilitas Eksplisit** | $\|1 + h\lambda\| \le 1 \implies h \le \frac{2}{\|\lambda\|}$ (untuk $\lambda < 0$) |
| **Euler Implisit (Backward Euler)** | $y_{n+1} = y_n + h f(x_{n+1}, y_{n+1})$ — diselesaikan via Newton-Raphson; *A-stable* untuk $\text{Re}(\lambda) \le 0$ |
| **Sistem PDB Vektor** | $\mathbf{y}_{n+1} = \mathbf{y}_n + h \mathbf{f}(x_n, \mathbf{y}_n)$ |
| **Euler Semi-Implisit (Symplectic)** | $p_{n+1} = p_n + h f_p(t_n, q_n), \quad q_{n+1} = q_n + h f_q(t_n, p_{n+1})$ |
| **Drift Energi Osilator (Eksplisit)** | $E_{n+1} = (1 + h^2) E_n$, dengan $E(t) = \frac{1}{2}(q^2 + p^2)$ |
| **Estimasi Orde Konvergensi ($p$)** | $\ln E(h) \approx \ln C + p \ln h$ (regresi log-log) |

> **Catatan**: Fungsi pembanding ringan `euler_modified_step` tetap disertakan untuk kompatibilitas. Pembahasan mendalam metode prediktor-korektor orde-2 disajikan di folder materi `3_Heun Method`.

---

## Struktur Folder

```text
2_Euler Method/
├── CATATAN - (Euler Method).txt                       # Rangkuman teori lengkap (9 komponen)
├── README.md                                          # Dokumentasi folder ini
├── draft/                                             # Dokumen draf asli
├── lib/                                               # Pustaka matematika inti & unit test
│   ├── LIBRARY - (Euler Method) Math Library.py       # Pustaka Python (Explicit, Backward, Symplectic, metrik)
│   ├── TEST - (Euler Method) Math Library.py          # Unit test unittest lengkap
│   ├── LIBRARY - (Euler Method) Math Library.js       # Pustaka Node.js / JavaScript
│   ├── TEST - (Euler Method) Math Library.js          # Pengujian pustaka Node.js
│   └── LIBRARY - (Euler Method) Math Library.java     # Pustaka Java + self-test (Locale.US)
├── src/                                               # Skrip simulasi, eksperimen & perbandingan SciPy
│   ├── SIMULASI - (Euler Method) Solusi PDB Eksponensial dan Osilator.py
│   ├── EKSPERIMEN - (Euler Method) Analisis Konvergensi dan Stabilitas.py
│   └── PERBANDINGAN - (Euler Method) Manual vs Library.py
└── visualisasi/                                       # Grafik PNG terpisah (200 DPI, 1 grafik = 1 file)
```

---

## Prasyarat Lingkungan

- **Python 3.10+** dengan paket: `numpy`, `matplotlib`, `scipy`
- **Node.js 18+** (untuk pustaka & uji JavaScript)
- **Java JDK 11+** (untuk menjalankan sumber tunggal Java secara langsung)

---

## Cara Menjalankan Semua Program

Seluruh skrip Python menggunakan basis path `Path(__file__).resolve().parent.parent`, sehingga aman dijalankan dari direktori kerja mana pun.

### 1. Menjalankan Unit Test Pustaka (`lib/`)
```powershell
python "2_Euler Method\lib\TEST - (Euler Method) Math Library.py"
node "2_Euler Method\lib\TEST - (Euler Method) Math Library.js"
java "2_Euler Method\lib\LIBRARY - (Euler Method) Math Library.java"
```

### 2. Menjalankan Simulasi, Eksperimen, dan Perbandingan (`src/`)
```powershell
python "2_Euler Method\src\SIMULASI - (Euler Method) Solusi PDB Eksponensial dan Osilator.py"
python "2_Euler Method\src\EKSPERIMEN - (Euler Method) Analisis Konvergensi dan Stabilitas.py"
python "2_Euler Method\src\PERBANDINGAN - (Euler Method) Manual vs Library.py"
```

---

## Daftar Visualisasi yang Dihasilkan (`visualisasi/`)

Setiap grafik disimpan sebagai satu berkas PNG terpisah (200 DPI, ukuran `8.8 x 5.2` inci):

1. **Simulasi Peluruhan & Osilator Harmonik**:
   - `VISUALISASI - (Euler Method) Simulasi Peluruhan Eksponensial.png`
   - `VISUALISASI - (Euler Method) Simulasi Osilator Harmonik.png`
   - `VISUALISASI - (Euler Method) Simulasi Energi Osilator Harmonik.png`
2. **Eksperimen Konvergensi, Stabilitas Stiff, dan PDB Logistik Non-Linear**:
   - `VISUALISASI - (Euler Method) Analisis Konvergensi Ukuran Langkah.png`
   - `VISUALISASI - (Euler Method) Analisis Stabilitas Variasi h Eksplisit.png`
   - `VISUALISASI - (Euler Method) Analisis Stabilitas Persamaan Stiff.png`
   - `VISUALISASI - (Euler Method) Analisis Pertumbuhan Logistik Nonlinear.png`
3. **Perbandingan Solver Manual (`lib/`) vs `scipy.integrate.solve_ivp`**:
   - `VISUALISASI - (Euler Method) Perbandingan Non-Stiff Manual vs SciPy.png`
   - `VISUALISASI - (Euler Method) Perbandingan Stiff Manual vs SciPy.png`
   - `VISUALISASI - (Euler Method) Perbandingan Efisiensi Evaluasi Fungsi.png`
