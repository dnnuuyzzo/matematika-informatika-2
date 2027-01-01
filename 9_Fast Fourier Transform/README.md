# Fast Fourier Transform (FFT)

Implementasi matematis mandiri algoritma **Cooley-Tukey Radix-2 Fast Fourier Transform (FFT)** $O(N\log_2 N)$ dan **Inverse FFT (IFFT)** dari nol dalam **Python**, **JavaScript (Node.js)**, dan **Java**, lengkap dengan unit test, aplikasi **Penghilangan Noise Sinyal Suara** pada rekaman ucapan nyata (`16 kHz`), eksperimen kompleksitas & sensitivitas ambang, serta perbandingan numerik & kecepatan melawan `numpy.fft.fft` dan `scipy.fft.fft`.

---

## Ringkasan Konsep & Rumus Inti

Algoritma **Cooley-Tukey Radix-2 DIT FFT** menghitung transformasi Fourier diskrit pada sinyal panjang $N = 2^m$ dengan memecah masalah menjadi sub-sinyal genap $E[k]$ dan ganjil $O[k]$ lalu menggabungkannya melalui persamaan **butterfly**:

- **Twiddle Factor & Persamaan Butterfly ($k = 0, \dots, N/2 - 1$):**
  $$W_N^k = e^{-i\frac{2\pi k}{N}} = \cos\left(\frac{2\pi k}{N}\right) - i\sin\left(\frac{2\pi k}{N}\right)$$
  $$X[k] = E[k] + W_N^k\,O[k], \qquad X[k + N/2] = E[k] - W_N^k\,O[k]$$
- **Inverse FFT (IFFT) Berbasis Konjugasi Kompleks:**
  $$x[n] = \frac{1}{N}\,\overline{\operatorname{FFT}\big(\overline{X[k]}\big)}$$
- **Penghilangan Noise Domain Frekuensi Berbasis Rata-Rata Magnitudo:**
  $$\bar{M} = \frac{1}{N}\sum_{k=0}^{N-1} |X[k]|, \qquad \tau = \gamma \cdot \bar{M}$$
  - *Hard Thresholding*: $X_{\text{fil}}[k] = X[k]$ jika $|X[k]| \ge \tau$, selain itu $0$.
  - *Soft Thresholding*: $X_{\text{fil}}[k] = \max(|X[k]| - \tau,\, 0)\,e^{i\angle X[k]}$.
- **Evaluasi Kualitas Sinyal (SNR & MSE):**
  $$\text{SNR (dB)} = 10\log_{10}\left(\frac{\sum_{n=0}^{N-1} s[n]^2}{\sum_{n=0}^{N-1} (s[n] - \hat{s}[n])^2}\right)$$

---

## Struktur Folder

```text
8_Fast Fourier Transform/
├── CATATAN - (Fast Fourier Transform).txt
├── README.md
├── data/
│   └── AUDIO - (Fast Fourier Transform) Ucapan Bersih.wav
├── dokumen/                                      # Referensi PDF materi
├── draft/                                        # Arsip terdahulu (tidak diubah)
├── lib/
│   ├── LIBRARY - (Fast Fourier Transform) Math Library.py
│   ├── TEST - (Fast Fourier Transform) Math Library.py
│   ├── LIBRARY - (Fast Fourier Transform) Math Library.js
│   ├── TEST - (Fast Fourier Transform) Math Library.js
│   └── LIBRARY - (Fast Fourier Transform) Math Library.java
├── src/
│   ├── IMPLEMENTASI - (Fast Fourier Transform) Penghilangan Noise Sinyal Suara.py
│   ├── EKSPERIMEN - (Fast Fourier Transform) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Fast Fourier Transform) Manual vs Library.py
├── outputs/
│   ├── AUDIO - (Fast Fourier Transform) Berderau Kipas Angin.wav
│   ├── AUDIO - (Fast Fourier Transform) Hasil Filter Kipas Angin.wav
│   ├── AUDIO - (Fast Fourier Transform) Berderau Lingkungan Ramai.wav
│   ├── AUDIO - (Fast Fourier Transform) Hasil Filter Lingkungan Ramai.wav
│   ├── LAPORAN - (Fast Fourier Transform) Evaluasi Penghilangan Noise Sinyal Suara.csv
│   ├── LAPORAN - (Fast Fourier Transform) Eksperimen Matematis Mandiri.csv
│   └── LAPORAN - (Fast Fourier Transform) Perbandingan Manual vs Library.csv
└── visualisasi/
    ├── VISUALISASI - (Fast Fourier Transform) Sinyal Waktu Denoising Derau Kipas.png
    ├── VISUALISASI - (Fast Fourier Transform) Spektrum FFT dan Ambang Batas Derau Kipas.png
    ├── VISUALISASI - (Fast Fourier Transform) Sinyal Waktu Denoising Derau Keramaian.png
    ├── VISUALISASI - (Fast Fourier Transform) Spektrum FFT dan Ambang Batas Derau Keramaian.png
    ├── VISUALISASI - (Fast Fourier Transform) Eksperimen Kompleksitas DFT vs FFT.png
    ├── VISUALISASI - (Fast Fourier Transform) Eksperimen Sensitivitas Ambang Hard vs Soft.png
    ├── VISUALISASI - (Fast Fourier Transform) Eksperimen Reduksi Bin Spektral vs Gamma.png
    ├── VISUALISASI - (Fast Fourier Transform) Eksperimen Dekomposisi Butterfly dan Energi Parseval.png
    ├── VISUALISASI - (Fast Fourier Transform) Perbandingan Waktu Eksekusi FFT Manual vs Library.png
    └── VISUALISASI - (Fast Fourier Transform) Perbandingan Galat Numerik FFT Manual vs Library.png
```

---

## Cara Menjalankan

Jalankan perintah berikut dari dalam folder `8_Fast Fourier Transform`:

### 1. Pengujian Library Matematis Mandiri (Python, Node.js, Java)
```powershell
python "lib\TEST - (Fast Fourier Transform) Math Library.py"
node "lib\TEST - (Fast Fourier Transform) Math Library.js"
java "lib\LIBRARY - (Fast Fourier Transform) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src\IMPLEMENTASI - (Fast Fourier Transform) Penghilangan Noise Sinyal Suara.py"
python "src\EKSPERIMEN - (Fast Fourier Transform) Eksperimen Matematis Mandiri.py"
python "src\PERBANDINGAN - (Fast Fourier Transform) Manual vs Library.py"
```

---

## Ringkasan Hasil Terverifikasi

### Evaluasi Penghilangan Noise Sinyal Ucapan Nyata ($N = 65536$, $f_s = 16000\text{ Hz}$)

| Skenario Derau | Mode Threshold | $\gamma$ | SNR Awal | SNR Akhir | $\Delta\text{SNR}$ | Korelasi $r$ | Bin Terpotong |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Derau Mesin Kipas Angin | Hard Thresholding | 1.35 | 5.19 dB | 7.05 dB | **+1.85 dB** | 0.875 → 0.901 | 83.1% |
| Derau Mesin Kipas Angin | Soft Thresholding | 0.55 | 5.19 dB | 8.20 dB | **+3.01 dB** | 0.875 → 0.920 | 33.0% |
| Derau Lingkungan Ramai | Hard Thresholding | 1.35 | 3.74 dB | 5.82 dB | **+2.07 dB** | 0.836 → 0.873 | 82.5% |
| Derau Lingkungan Ramai | Soft Thresholding | 0.55 | 3.74 dB | 6.98 dB | **+3.24 dB** | 0.836 → 0.892 | 30.7% |

### Perbandingan Kecepatan & Akurasi Radix-2 FFT Mandiri vs Pustaka ($N = 65536$)

| Implementasi | Kompleksitas | Waktu Rata-Rata ($N=65536$) | Galat Maks vs Pustaka |
| :--- | :---: | :---: | :---: |
| `fft_radix2_recursive` (Python murni) | $O(N \log_2 N)$ | ~479.35 ms | `< 1e-12` (vs NumPy) |
| `fft_radix2_iterative` (Python murni) | $O(N \log_2 N)$ | ~398.57 ms | `7.24e-13` (vs SciPy) |
| `fft_radix2_vectorized` (Butterfly mandiri) | $O(N \log_2 N)$ | **~12.14 ms** | `7.73e-13` (vs NumPy) |
| `numpy.fft.fft` | $O(N \log_2 N)$ | ~2.77 ms | Referensi |
| `scipy.fft.fft` | $O(N \log_2 N)$ | ~1.05 ms | Referensi |

- **Kesetaraan Pipeline Denoising Audio ($N=65536$):** `max |x_hat_mandiri - x_hat_numpy| = 4.44e-16` (identik hingga presisi mesin 64-bit).
- **Percepatan terhadap DFT Langsung ($N=2048$):** DFT $O(N^2)$ `2352.27 ms` → FFT Iteratif `7.77 ms` (**302.7x** lebih cepat) → FFT Butterfly Vektorisasi `0.43 ms` (**>5400x** lebih cepat).
