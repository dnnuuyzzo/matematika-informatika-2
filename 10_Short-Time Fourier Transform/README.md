# Short-Time Fourier Transform (STFT)

Folder materi **9 — Short-Time Fourier Transform** untuk mata kuliah **Matematika Informatika 2**. Berisi implementasi matematis STFT dan Inverse STFT secara mandiri dari nol (Python, JavaScript, dan Java tanpa membungkus `scipy.signal.stft` maupun `numpy.fft`), studi kasus penentuan frekuensi dasar 16 nada alat musik perkusi tradisional Talempong Minangkabau, eksperimen pembuktian prinsip Heisenberg-Gabor & kebocoran spektral, serta perbandingan akurasi dan kecepatan melawan `scipy.signal`.

## Rumus Matematis Utama

- **Fungsi Jendela** ($n = 0, 1, \dots, M-1$):
  - Hamming: $w[n] = 0.54 - 0.46\cos\left(\frac{2\pi n}{M-1}\right)$
  - Hann: $w[n] = 0.5\left(1 - \cos\left(\frac{2\pi n}{M-1}\right)\right)$
  - Rectangular: $w[n] = 1$
- **Frame Blocking**: $K = \left\lfloor \frac{L - M}{H} \right\rfloor + 1$, dengan overlap $O = M - H$.
- **Forward Discrete STFT**:
  $$X[m, k] = \sum_{n=0}^{M-1} x[mH + n]\,w[n]\,e^{-i\frac{2\pi k n}{N_{\text{fft}}}}$$
  dengan sumbu frekuensi satu sisi $f_k = k\frac{f_s}{N_{\text{fft}}}$ dan pusat waktu frame $t_m = \frac{mH + M/2}{f_s}$.
- **Inverse STFT (Weighted Overlap-Add)**:
  $$\hat{x}[n] = \frac{\sum_m w[n - mH]\,\operatorname{Re}(\operatorname{IFFT}(X[m, \cdot]))[n - mH]}{\sum_m w^2[n - mH]}$$
- **Resolusi Waktu–Frekuensi (Heisenberg-Gabor)**:
  $$\Delta t = \frac{M}{f_s}, \quad \Delta f = \frac{f_s}{M}, \quad \Delta t \cdot \Delta f = 1 \quad \left(\sigma_t \sigma_f \ge \frac{1}{4\pi}\right)$$

## Struktur Folder

```text
9_Short-Time Fourier Transform/
├── CATATAN - (Short-Time Fourier Transform).txt
├── README.md
├── data/                # Tempat opsional menaruh rekaman .wav asli (talempong_01/*.wav ... talempong_16/*.wav)
├── dokumen/             # Dokumen referensi utama PDF
├── draft/               # Arsip eksperimen awal (tidak dimodifikasi)
├── lib/
│   ├── LIBRARY - (Short-Time Fourier Transform) Math Library.py
│   ├── TEST - (Short-Time Fourier Transform) Math Library.py
│   ├── LIBRARY - (Short-Time Fourier Transform) Math Library.js
│   ├── TEST - (Short-Time Fourier Transform) Math Library.js
│   └── LIBRARY - (Short-Time Fourier Transform) Math Library.java
├── src/
│   ├── IMPLEMENTASI - (Short-Time Fourier Transform) Frekuensi Dasar Talempong.py
│   ├── EKSPERIMEN - (Short-Time Fourier Transform) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Short-Time Fourier Transform) Manual vs Library.py
├── outputs/
│   ├── LAPORAN - (Short-Time Fourier Transform) Frekuensi Dasar Talempong.csv
│   ├── LAPORAN - (Short-Time Fourier Transform) Eksperimen Matematis Mandiri.csv
│   └── LAPORAN - (Short-Time Fourier Transform) Perbandingan Manual vs SciPy.csv
└── visualisasi/         # 15 grafik PNG terpisah (>= 200 DPI, 1 grafik = 1 file)
```

## Cara Menjalankan Pengujian & Program

Jalankan dari direktori root folder ini (`9_Short-Time Fourier Transform`):

### 1. Pengujian Library Matematis Mandiri (`lib/`)
```powershell
python "lib/TEST - (Short-Time Fourier Transform) Math Library.py"
node   "lib/TEST - (Short-Time Fourier Transform) Math Library.js"
java   "lib/LIBRARY - (Short-Time Fourier Transform) Math Library.java"
```

### 2. Implementasi, Eksperimen, & Benchmark (`src/`)
```powershell
python "src/IMPLEMENTASI - (Short-Time Fourier Transform) Frekuensi Dasar Talempong.py"
python "src/EKSPERIMEN - (Short-Time Fourier Transform) Eksperimen Matematis Mandiri.py"
python "src/PERBANDINGAN - (Short-Time Fourier Transform) Manual vs Library.py"
```

## Ringkasan Hasil Terverifikasi

### 1. Pengujian Library Multi-Bahasa (`lib/`)
- **Python (`unittest`)**: 7/7 pengujian lulus (simetri & ujung Hamming/Hann, akurasi Cooley-Tukey Radix-2 FFT vs DFT langsung $< 10^{-11}$, lokalisasi sinyal non-stasioner 200 Hz $\to$ 600 Hz, rekonstruksi STFT $\to$ ISTFT $< 10^{-10}$, estimasi $f_0$ sub-bin 470.53 Hz, validasi input).
- **JavaScript (Node.js)**: `[PASS]` galat maks interior ISTFT `2.07e-14`, estimasi $f_0 = 470.53\text{ Hz}$.
- **Java (`Locale.US`)**: `[PASS]` galat maks interior ISTFT `2.07e-14`, estimasi $f_0 = 470.53\text{ Hz}$.

### 2. Studi Kasus 16 Nada Talempong Minangkabau
- Parameter STFT mandiri: $f_s = 16000\text{ Hz}$, Hamming $M = 2048$, $H = 512$, $N_{\text{fft}} = 8192$ + interpolasi parabola sub-bin.
- **Rata-rata Galat**: `4.39%` | **Rata-rata Akurasi**: `95.61%` terhadap frekuensi standar A4 = 440 Hz.
- **Akurasi Tertinggi**: Talempong 7 (`A#5`) = `99.69%` (terukur `935.19 Hz` vs standar `932.33 Hz`).
- **Deviasi Terbesar**: Talempong 2 (`D#5`) = galat `16.92%` (terukur `516.97 Hz` vs standar `622.25 Hz`).

### 3. Eksperimen Matematis Mandiri
- **Sinyal Non-Stasioner**: STFT berhasil memisahkan urutan waktu melodi bertingkat (`200 -> 500 -> 800 Hz`) dan melacak sinyal chirp linear (`100 -> 900 Hz`) dengan MAE `1.027 Hz` (bin puncak langsung).
- **Prinsip Ketidakpastian Heisenberg-Gabor** ($f_s = 4096\text{ Hz}$):
  - $M = 128$: $\Delta t = 31.25\text{ ms}$, $\Delta f = 32.00\text{ Hz}$ (waktu tajam, frekuensi kabur).
  - $M = 512$: $\Delta t = 125.00\text{ ms}$, $\Delta f = 8.00\text{ Hz}$ (seimbang).
  - $M = 2048$: $\Delta t = 500.00\text{ ms}$, $\Delta f = 2.00\text{ Hz}$ (frekuensi tajam, waktu kabur).
- **Kebocoran Spektral (Sidelobe)**: Rectangular `-13.21 dB`, Hann `-31.47 dB`, Hamming `-41.81 dB`.
- **Rekonstruksi Sempurna STFT $\to$ ISTFT**: RMSE = `1.296e-16`, galat maksimum = `6.661e-16`.

### 4. Perbandingan Mandiri vs `scipy.signal` (Chirp Linear Non-Stasioner)
| Metrik | STFT/ISTFT Mandiri | SciPy (`scipy.signal`) | Keterangan |
| :--- | :---: | :---: | :--- |
| Korelasi Pearson Magnitudo STFT | `1.000000000000` | `1.000000000000` | Galat relatif $L_2 = 4.131 \times 10^{-16}$ |
| MAE Pelacakan Chirp Sub-Bin | `0.0054 Hz` | `0.0054 Hz` | Identik hingga $10^{-13}\text{ Hz}$ |
| RMSE Rekonstruksi ISTFT | `2.380e-16` | `1.265e-16` | Keduanya ketelitian mesin |
| Galat Maks Rekonstruksi ISTFT | `8.882e-16` | `6.661e-16` | Jauh di bawah batas $10^{-10}$ |
| Waktu Rata-rata Forward STFT | `31.46 ms` | `2.41 ms` | NumPy Radix-2 vs C/PocketFFT |
| Waktu Rata-rata Inverse STFT | `35.37 ms` | `3.05 ms` | Weighted OLA vs C/PocketFFT |

## Daftar Visualisasi (`visualisasi/`)

Seluruh visualisasi disimpan terpisah (1 grafik = 1 berkas PNG, 200 DPI):

1. `VISUALISASI - (Short-Time Fourier Transform) Sinyal Gelombang Talempong A4 Sharp.png`
2. `VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Talempong A4 Sharp.png`
3. `VISUALISASI - (Short-Time Fourier Transform) Spektrum Frame Puncak Talempong.png`
4. `VISUALISASI - (Short-Time Fourier Transform) Perbandingan Frekuensi Talempong vs Standar.png`
5. `VISUALISASI - (Short-Time Fourier Transform) Spektrum FFT Global Sinyal Bertingkat.png`
6. `VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Sinyal Bertingkat.png`
7. `VISUALISASI - (Short-Time Fourier Transform) Spektrogram STFT Sinyal Chirp Linear.png`
8. `VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Kecil M128.png`
9. `VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Sedang M512.png`
10. `VISUALISASI - (Short-Time Fourier Transform) Heisenberg Gabor Jendela Besar M2048.png`
11. `VISUALISASI - (Short-Time Fourier Transform) Perbandingan Kebocoran Spektral Jendela.png`
12. `VISUALISASI - (Short-Time Fourier Transform) Rekonstruksi Sempurna STFT ke ISTFT.png`
13. `VISUALISASI - (Short-Time Fourier Transform) Perbandingan Pelacakan Frekuensi Chirp Manual vs SciPy.png`
14. `VISUALISASI - (Short-Time Fourier Transform) Perbandingan Waktu Komputasi STFT Manual vs SciPy.png`
15. `VISUALISASI - (Short-Time Fourier Transform) Perbandingan Galat Rekonstruksi ISTFT Manual vs SciPy.png`
