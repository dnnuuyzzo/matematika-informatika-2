# 5. Deret Fourier (Fourier Series)

Implementasi matematis mandiri, pengujian lintas bahasa (Python, JavaScript, Java), pemodelan sistem pendengaran manusia, eksperimen matematis konvergensi/Gibbs/Parseval, serta benchmark perbandingan metode numerik untuk materi **Deret Fourier (Fourier Series)**.

---

## Struktur Direktori

```text
5_Fourier Series/
├── CATATAN - (Fourier Series).txt
├── README.md
├── dokumen/
│   └── JURNAL - (Fourier Series) Penerapan Deret Fourier pada Sistem Pendengaran Manusia.pdf
├── draft/
│   └── arsip_awal/
├── lib/
│   ├── LIBRARY - (Fourier Series) Math Library.py
│   ├── TEST - (Fourier Series) Math Library.py
│   ├── LIBRARY - (Fourier Series) Math Library.js
│   ├── TEST - (Fourier Series) Math Library.js
│   └── LIBRARY - (Fourier Series) Math Library.java
├── src/
│   ├── IMPLEMENTASI - (Fourier Series) Sistem Pendengaran Manusia.py
│   ├── EKSPERIMEN - (Fourier Series) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Fourier Series) Manual vs Library.py
├── outputs/
│   ├── LAPORAN - (Fourier Series) Koefisien Harmonik Pendengaran.csv
│   ├── LAPORAN - (Fourier Series) Konvergensi Galat Pendengaran.csv
│   ├── LAPORAN - (Fourier Series) Ringkasan Eksperimen Matematis.csv
│   └── LAPORAN - (Fourier Series) Perbandingan Manual vs Library.csv
└── visualisasi/
    ├── VISUALISASI - (Fourier Series) Gelombang Asli vs Hampiran Pendengaran.png
    ├── VISUALISASI - (Fourier Series) Gelombang Galat Pendengaran.png
    ├── VISUALISASI - (Fourier Series) Penurunan Energi Galat ISE.png
    ├── VISUALISASI - (Fourier Series) Spektrum Amplitudo Harmonik.png
    ├── VISUALISASI - (Fourier Series) Laju Konvergensi Tiga Gelombang.png
    ├── VISUALISASI - (Fourier Series) Fenomena Gibbs Gelombang Kotak.png
    ├── VISUALISASI - (Fourier Series) Redaman Gibbs Faktor Lanczos.png
    ├── VISUALISASI - (Fourier Series) Verifikasi Teorema Parseval.png
    ├── VISUALISASI - (Fourier Series) Matriks Ortogonalitas Basis Fourier.png
    ├── VISUALISASI - (Fourier Series) Perbandingan Akurasi Koefisien Metode.png
    └── VISUALISASI - (Fourier Series) Perbandingan Waktu Komputasi Metode.png
```

---

## Ringkasan Rumus Matematis Utama

1. **Deret Fourier Trigonometri** (periode $T$, $\omega_0 = \frac{2\pi}{T}$):
   $$f(t) \approx \frac{a_0}{2} + \sum_{k=1}^{N} \left[ a_k \cos(k\omega_0 t) + b_k \sin(k\omega_0 t) \right]$$
2. **Koefisien Fourier (Integrasi Simpson 1/3 & Trapesium Mandiri)**:
   $$a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \quad a_k = \frac{2}{T}\int_0^T f(t)\cos(k\omega_0 t)\,dt, \quad b_k = \frac{2}{T}\int_0^T f(t)\sin(k\omega_0 t)\,dt$$
3. **Bentuk Amplitudo-Fase & Eksponensial Kompleks**:
   $$c_k = \sqrt{a_k^2 + b_k^2}, \quad \phi_k = \operatorname{atan2}(-b_k, a_k), \quad C_k = \frac{1}{T}\int_0^T f(t)e^{-ik\omega_0 t}\,dt$$
4. **Faktor Sigma Lanczos (Redaman Fenomena Gibbs)**:
   $$\sigma_k = \frac{\sin\left(\frac{\pi k}{N+1}\right)}{\frac{\pi k}{N+1}}$$
5. **Teorema Parseval & Metrik Galat $L^2$**:
   $$\frac{1}{T}\int_0^T |f(t)|^2\,dt = \left(\frac{a_0}{2}\right)^2 + \frac{1}{2}\sum_{k=1}^{\infty}(a_k^2 + b_k^2), \qquad \mathrm{ISE} = \int_0^T [f(t) - S_N(t)]^2\,dt$$

---

## Cara Menjalankan

### 1. Unit Test Library (Python, JavaScript, Java)
```powershell
python "lib\TEST - (Fourier Series) Math Library.py"
node   "lib\TEST - (Fourier Series) Math Library.js"
java   "lib\LIBRARY - (Fourier Series) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src\IMPLEMENTASI - (Fourier Series) Sistem Pendengaran Manusia.py"
python "src\EKSPERIMEN - (Fourier Series) Eksperimen Matematis Mandiri.py"
python "src\PERBANDINGAN - (Fourier Series) Manual vs Library.py"
```

---

## Ringkasan Hasil Verifikasi

| Pengujian / Eksperimen | Hasil Utama |
| :--- | :--- |
| **Unit Test Python (`unittest`)** | 8/8 PASS (ortogonalitas, sawtooth/square/triangle, Parseval, bentuk kompleks, Lanczos, validasi input) |
| **Unit Test JavaScript (Node.js)** | PASS (`PeakGibbs=1.1790`, `PeakLanczos=1.0236`) |
| **Self-Test Java (`Locale.US`)** | PASS (`MaxSawErr=7.44e-11`, `ParsevalDiff=0.00e+00`, `HearRMSE=0.211777`, `SNR=8.71 dB`) |
| **Sistem Pendengaran ($f_0=5$ kHz, $n=4$)** | $b_k$ Simpson vs $2A/(k\pi)$ galat $\le 2.21\times 10^{-11}$; ISE $= 8.97\times 10^{-6}$; energi tertangkap $86.545\%$ |
| **Konvergensi & Fenomena Gibbs** | Slope RMSE: Kotak $-0.46$, Gergaji $-0.47$, Segitiga $-1.33$; Gibbs $+8.95\%$ diredam Lanczos ke $+1.18\%$ |
| **Ortogonalitas Basis (7×7)** | $\max |G - I_7| = 3.33\times 10^{-16}$ |
| **Manual vs Library ($N=25$)** | Simpson mandiri mencapai galat $5.39\times 10^{-9}$ (lebih presisi dari Trapesium $1.31\times 10^{-5}$ & RFFT $6.24\times 10^{-6}$) |
