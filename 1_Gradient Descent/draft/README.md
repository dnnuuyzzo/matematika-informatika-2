# Materi 1: Gradient Descent (Metode Penurunan Gradien)

Folder ini berisi implementasi mandiri, unit test lintas bahasa (Python, JavaScript, Java), simulasi langkah demi langkah, eksperimen matematis & klasifikasi, perbandingan dengan pustaka industri (`scikit-learn` & `scipy`), serta ringkasan catatan teori untuk topik **Gradient Descent**.

---

## Ringkasan Rumus Matematis Inti

| Komponen | Rumus Matematis |
| :--- | :--- |
| **Pembaruan Umum GD** | $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla f(\boldsymbol{\theta}_t)$ |
| **Syarat Stabilitas ($L$-smooth konveks)** | $0 < \alpha < \frac{2}{L}$ |
| **Standardisasi Z-Score** | $z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$ |
| **Aktivasi Sigmoid & Turunan** | $\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$ |
| **Binary Cross-Entropy + L2** | $J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i \ln\hat{y}_i + (1-y_i)\ln(1-\hat{y}_i)\right] + \frac{\lambda}{2m}\|\mathbf{w}\|_2^2$ |
| **Mean Squared Error (MSE)** | $J_{\text{MSE}}(\mathbf{w}, b) = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)^2$ |
| **Gradien Logistik & Linear** | $\nabla_{\mathbf{w}} J = \frac{1}{m} X^T(\hat{\mathbf{y}} - \mathbf{y}) + \frac{\lambda}{m}\mathbf{w}, \quad \frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)$ |
| **Momentum** | $\mathbf{v}_t = \beta \mathbf{v}_{t-1} + (1 - \beta)\mathbf{g}_t, \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \mathbf{v}_t$ |
| **Adam (Bias-Corrected)** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}$ |

---

## Struktur Folder

```text
1_Gradient Descent/
├── CATATAN - (Gradient Descent).txt                  # Rangkuman teori lengkap (9 komponen)
├── README.md                                         # Dokumentasi folder ini
├── dokumen/                                          # Dokumen referensi asli
├── lib/                                              # Pustaka matematika inti & unit test
│   ├── LIBRARY - (Gradient Descent) Math Library.py  # Pustaka Python murni (lengkap + minimize_1d/nd)
│   ├── TEST - (Gradient Descent) Math Library.py     # Unit test unittest (gradien numerik, optimizer, dll.)
│   ├── LIBRARY - (Gradient Descent) Math Library.js  # Pustaka Node.js / JavaScript
│   ├── TEST - (Gradient Descent) Math Library.js     # Pengujian pustaka Node.js
│   └── LIBRARY - (Gradient Descent) Math Library.java# Pustaka Java + self-test (Locale.US)
├── src/                                              # Skrip implementasi, simulasi, eksperimen & benchmark
│   ├── IMPLEMENTASI - (Gradient Descent) Logistic Regression.py
│   ├── SIMULASI - (Gradient Descent) Step by Step Walkthrough.py
│   ├── EKSPERIMEN - (Gradient Descent) Modular Experiments.py
│   ├── EKSPERIMEN - (Gradient Descent) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Gradient Descent) Manual vs Library.py
└── visualisasi/                                      # Grafik PNG terpisah (>= 200 DPI, 1 grafik = 1 file)
```

---

## Prasyarat Lingkungan

- **Python 3.10+** dengan paket: `numpy`, `matplotlib`, `scipy`, `scikit-learn`
- **Node.js 18+** (untuk pustaka & uji JavaScript)
- **Java JDK 11+** (untuk menjalankan sumber tunggal Java secara langsung)

---

## Cara Menjalankan Semua Program

Seluruh skrip Python menggunakan basis path `Path(__file__).resolve().parent.parent`, sehingga dapat dijalankan dari direktori kerja mana pun.

### 1. Menjalankan Unit Test Pustaka (`lib/`)
```powershell
python "1_Gradient Descent\lib\TEST - (Gradient Descent) Math Library.py"
node "1_Gradient Descent\lib\TEST - (Gradient Descent) Math Library.js"
java "1_Gradient Descent\lib\LIBRARY - (Gradient Descent) Math Library.java"
```

### 2. Menjalankan Implementasi, Simulasi, Eksperimen, dan Perbandingan (`src/`)
```powershell
python "1_Gradient Descent\src\IMPLEMENTASI - (Gradient Descent) Logistic Regression.py"
python "1_Gradient Descent\src\SIMULASI - (Gradient Descent) Step by Step Walkthrough.py"
python "1_Gradient Descent\src\EKSPERIMEN - (Gradient Descent) Modular Experiments.py"
python "1_Gradient Descent\src\EKSPERIMEN - (Gradient Descent) Eksperimen Matematis Mandiri.py"
python "1_Gradient Descent\src\PERBANDINGAN - (Gradient Descent) Manual vs Library.py"
```

---

## Daftar Visualisasi yang Dihasilkan (`visualisasi/`)

Setiap grafik disimpan sebagai satu berkas PNG mandiri (200 DPI, ukuran `8.8 x 5.2` inci):

1. **Implementasi Inti Logistic Regression**:
   - `VISUALISASI - (Gradient Descent) Core Cost Convergence.png`
   - `VISUALISASI - (Gradient Descent) Core Predicted Probabilities.png`
   - `VISUALISASI - (Gradient Descent) Core Confusion Matrix.png`
2. **Simulasi Langkah demi Langkah**:
   - `VISUALISASI - (Gradient Descent) Simulasi Kurva Sigmoid.png`
   - `VISUALISASI - (Gradient Descent) Simulasi Konvergensi Cost.png`
3. **Eksperimen Modular Klasifikasi**:
   - `VISUALISASI - (Gradient Descent) Eksperimen Learning Rate.png`
   - `VISUALISASI - (Gradient Descent) Eksperimen Ablasi Scaling dan Bias.png`
   - `VISUALISASI - (Gradient Descent) Eksperimen Perbandingan Optimizer.png`
   - `VISUALISASI - (Gradient Descent) Eksperimen Threshold Imbalanced.png`
   - `VISUALISASI - (Gradient Descent) Eksperimen Decision Boundary Nonlinear.png`
4. **Eksperimen Matematis Mandiri (1D & 2D)**:
   - `VISUALISASI - (Gradient Descent) Matematis 1D Lintasan x.png`
   - `VISUALISASI - (Gradient Descent) Matematis 1D Nilai Fungsi.png`
   - `VISUALISASI - (Gradient Descent) Matematis 2D Kontur dan Lintasan Optimizer.png`
   - `VISUALISASI - (Gradient Descent) Matematis 2D Penurunan Nilai Fungsi.png`
5. **Perbandingan Manual (`lib/`) vs Pustaka Industri (`scipy` & `scikit-learn`)**:
   - `VISUALISASI - (Gradient Descent) Perbandingan Konvergensi Manual vs Optimal.png`
   - `VISUALISASI - (Gradient Descent) Perbandingan Bobot Logistic Regression.png`
   - `VISUALISASI - (Gradient Descent) Perbandingan Bobot Linear Regression.png`
