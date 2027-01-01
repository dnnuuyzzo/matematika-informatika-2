# 6. Transformasi Fourier Kontinu (Continuous Fourier Transform / CFT)

Implementasi matematis mandiri, pengujian lintas bahasa (Python, JavaScript, Java), analisis sistem teknik elektro & telekomunikasi (Filter Low-Pass RC & Modulasi AM), eksperimen matematis pasangan eksak/ketidakpastian/konvolusi/Plancherel, serta benchmark komputasi 7 varian Transformasi Fourier 1D untuk materi **Continuous Fourier Transform (CFT)**.

---

## Struktur Direktori

```text
6_Continuous Fourier Transform/
├── CATATAN - (Continuous Fourier Transform).txt
├── README.md
├── dokumen/
│   ├── JURNAL - (Continuous Fourier Transform) Comparative Analysis of Fourier Transform Variants.pdf
│   └── MODUL - (Continuous Fourier Transform) CS5275 Lecture 7 The Fourier Transform.pdf
├── draft/
│   └── arsip_awal/
├── lib/
│   ├── LIBRARY - (Continuous Fourier Transform) Math Library.py
│   ├── TEST - (Continuous Fourier Transform) Math Library.py
│   ├── LIBRARY - (Continuous Fourier Transform) Math Library.js
│   ├── TEST - (Continuous Fourier Transform) Math Library.js
│   └── LIBRARY - (Continuous Fourier Transform) Math Library.java
├── src/
│   ├── IMPLEMENTASI - (Continuous Fourier Transform) Analisis Filter RC dan Modulasi AM.py
│   ├── EKSPERIMEN - (Continuous Fourier Transform) Eksperimen Matematis Mandiri.py
│   ├── EKSPERIMEN - (Continuous Fourier Transform) Perbandingan Komputasi Varian Fourier.py
│   └── PERBANDINGAN - (Continuous Fourier Transform) Manual vs Library.py
├── outputs/
│   ├── LAPORAN - (Continuous Fourier Transform) Filter RC dan Modulasi AM.csv
│   ├── LAPORAN - (Continuous Fourier Transform) Eksperimen Matematis.csv
│   ├── LAPORAN - (Continuous Fourier Transform) Perbandingan Komputasi Varian Fourier.csv
│   └── LAPORAN - (Continuous Fourier Transform) Perbandingan Manual vs Library.csv
└── visualisasi/
    ├── VISUALISASI - (Continuous Fourier Transform) Respons Magnitudo Filter RC.png
    ├── VISUALISASI - (Continuous Fourier Transform) Sinyal Sebelum dan Sesudah Filter RC.png
    ├── VISUALISASI - (Continuous Fourier Transform) Sinyal Modulasi AM Domain Waktu.png
    ├── VISUALISASI - (Continuous Fourier Transform) Spektrum CFT Modulasi AM.png
    ├── VISUALISASI - (Continuous Fourier Transform) Pasangan CFT Gaussian dan Eksponensial.png
    ├── VISUALISASI - (Continuous Fourier Transform) Pasangan CFT Pulsa Persegi ke Sinc.png
    ├── VISUALISASI - (Continuous Fourier Transform) Penskalaan Waktu Pulsa Gaussian.png
    ├── VISUALISASI - (Continuous Fourier Transform) Penskalaan Frekuensi Prinsip Ketidakpastian.png
    ├── VISUALISASI - (Continuous Fourier Transform) Verifikasi Teorema Konvolusi.png
    ├── VISUALISASI - (Continuous Fourier Transform) Verifikasi Teorema Plancherel.png
    ├── VISUALISASI - (Continuous Fourier Transform) Waktu Eksekusi Varian Fourier.png
    ├── VISUALISASI - (Continuous Fourier Transform) Penggunaan Memori Varian Fourier.png
    ├── VISUALISASI - (Continuous Fourier Transform) Galat Rekonstruksi MSE Varian Fourier.png
    ├── VISUALISASI - (Continuous Fourier Transform) Perbandingan Akurasi Metode CFT.png
    └── VISUALISASI - (Continuous Fourier Transform) Perbandingan Waktu Komputasi Metode CFT.png
```

---

## Ringkasan Rumus Matematis Utama

1. **Forward & Inverse CFT**:
   $$\hat{f}(\xi) = \int_{-\infty}^{\infty} f(t)\,e^{-i 2\pi \xi t}\,dt, \qquad f(t) = \int_{-\infty}^{\infty} \hat{f}(\xi)\,e^{+i 2\pi \xi t}\,d\xi$$
2. **Empat Pasangan Analitis Eksak**:
   - Pulsa Gaussian: $e^{-\alpha t^2} \leftrightarrow \sqrt{\frac{\pi}{\alpha}}\,e^{-\pi^2\xi^2/\alpha}$
   - Pulsa Persegi: $\operatorname{rect}(t/T) \leftrightarrow T\,\operatorname{sinc}(T\xi)$
   - Eksponensial 1-Sisi (Filter RC): $e^{-at}u(t) \leftrightarrow \frac{1}{a + i 2\pi\xi}$
   - Eksponensial 2-Sisi: $e^{-a|t|} \leftrightarrow \frac{2a}{a^2 + (2\pi\xi)^2}$
3. **Teorema Konvolusi, Plancherel & Prinsip Ketidakpastian**:
   $$(f * g)(t) \leftrightarrow \hat{f}(\xi)\hat{g}(\xi), \qquad \int_{-\infty}^{\infty}|f(t)|^2\,dt = \int_{-\infty}^{\infty}|\hat{f}(\xi)|^2\,d\xi, \qquad \Delta t \cdot \Delta\xi \ge \frac{1}{4\pi}$$

---

## Cara Menjalankan

### 1. Unit Test Library (Python, JavaScript, Java)
```powershell
python "lib\TEST - (Continuous Fourier Transform) Math Library.py"
node   "lib\TEST - (Continuous Fourier Transform) Math Library.js"
java   "lib\LIBRARY - (Continuous Fourier Transform) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src\IMPLEMENTASI - (Continuous Fourier Transform) Analisis Filter RC dan Modulasi AM.py"
python "src\EKSPERIMEN - (Continuous Fourier Transform) Eksperimen Matematis Mandiri.py"
python "src\EKSPERIMEN - (Continuous Fourier Transform) Perbandingan Komputasi Varian Fourier.py"
python "src\PERBANDINGAN - (Continuous Fourier Transform) Manual vs Library.py"
```

---

## Ringkasan Hasil Verifikasi

| Pengujian / Eksperimen | Hasil Utama |
| :--- | :--- |
| **Unit Test Python (`unittest`)** | 8/8 PASS (4 pasangan eksak, linearitas, pergeseran, penskalaan, ICFT, konvolusi, Plancherel) |
| **Unit Test JavaScript (Node.js)** | PASS (`GaussErr=2.71e-14`, `ICFT_RMSE=9.72e-16`, `PlancherelRelErr=2.76e-15`) |
| **Self-Test Java (`Locale.US`)** | PASS (`GaussErr=2.71e-14`, `RectErr=3.60e-08`, `Exp1Err=1.85e-07`, `ICFT_Err=3.33e-15`) |
| **Filter Low-Pass RC ($f_c=4$ Hz)** | RMSE $H_{\text{num}}$ vs eksak $= 1.11\times 10^{-6}$; redaman 1.5 Hz $-0.57$ dB vs derau 18 Hz $-13.27$ dB |
| **Modulasi AM ($f_c=12$ Hz)** | RMSE spektrum pita samping $\pm 12$ Hz $= 1.12\times 10^{-12}$; Plancherel galat relatif $4.79\times 10^{-9}$ |
| **Prinsip Ketidakpastian ($\alpha \in \{0.5,2,8\}$)** | Semua kasus mencapai batas minimum eksak $\Delta t \cdot \Delta\xi = 0.079577 = \frac{1}{4\pi}$ |
| **Komputasi 7 Varian Fourier ($N=1024$)** | FFT tercepat ($3.42$ ms, $93$ KB, MSE $6.9\times 10^{-32}$); SFT memori terkecil ($81$ KB, $8.81$ ms) |
| **Manual vs SciPy/NumPy CFT** | Simpson 1/3 mandiri mencapai RMSE $7.07\times 10^{-16}$ (Gaussian) & $1.94\times 10^{-7}$ (Eksp. 2-sisi) |
