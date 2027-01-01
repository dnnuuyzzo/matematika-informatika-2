# Discrete Fourier Transform (DFT)

Implementasi matematis mandiri **Discrete Fourier Transform (DFT)** dan **Inverse Discrete Fourier Transform (IDFT)** dalam **Python**, **JavaScript (Node.js)**, dan **Java**, lengkap dengan unit test, studi kasus karakterisasi spektrum suara vokal nyata (`A, I, U, E, O`), eksperimen matematis terstruktur, serta perbandingan numerik & kinerja melawan `numpy.fft.fft` dan `scipy.fft.fft`.

---

## Ringkasan Konsep & Rumus Inti

DFT memetakan sinyal diskrit berhingga $x[0], x[1], \dots, x[N-1]$ dari domain waktu ke koefisien spektral kompleks $X[0], X[1], \dots, X[N-1]$ pada domain frekuensi:

- **Forward DFT:**
  $$X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-i\frac{2\pi kn}{N}} = \sum_{n=0}^{N-1} x[n]\left[\cos\left(\frac{2\pi kn}{N}\right) - i\sin\left(\frac{2\pi kn}{N}\right)\right]$$
- **Inverse DFT (IDFT):**
  $$x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\,e^{+i\frac{2\pi kn}{N}}$$
- **Pemetaan Frekuensi & Resolusi:**
  $$f_k = k \cdot \frac{f_s}{N}, \qquad \Delta f = \frac{f_s}{N}, \qquad f_{\text{Nyq}} = \frac{f_s}{2}$$
- **Spektrum Amplitudo Satu Sisi (sinyal riil):**
  $$A[0] = \frac{|X[0]|}{N}, \qquad A[k] = \frac{2|X[k]|}{N} \;\;(0 < k < N/2), \qquad A[N/2] = \frac{|X[N/2]|}{N}$$
- **Spektrum Fase:**
  $$\phi[k] = \operatorname{atan2}\big(\operatorname{Im}(X[k]),\,\operatorname{Re}(X[k])\big)$$
- **Teorema Parseval Diskrit & Simetri Konjugat:**
  $$\sum_{n=0}^{N-1} |x[n]|^2 = \frac{1}{N}\sum_{k=0}^{N-1} |X[k]|^2, \qquad X[N-k] = X^*[k]$$

---

## Struktur Folder

```text
7_Discrete Fourier Transform/
├── CATATAN - (Discrete Fourier Transform).txt
├── README.md
├── data/
│   ├── AUDIO - (Discrete Fourier Transform) Vokal A.wav
│   ├── AUDIO - (Discrete Fourier Transform) Vokal E.wav
│   ├── AUDIO - (Discrete Fourier Transform) Vokal I.wav
│   ├── AUDIO - (Discrete Fourier Transform) Vokal O.wav
│   └── AUDIO - (Discrete Fourier Transform) Vokal U.wav
├── dokumen/                                      # Referensi PDF materi
├── draft/                                        # Arsip awal (tidak diubah)
├── lib/
│   ├── LIBRARY - (Discrete Fourier Transform) Math Library.py
│   ├── TEST - (Discrete Fourier Transform) Math Library.py
│   ├── LIBRARY - (Discrete Fourier Transform) Math Library.js
│   ├── TEST - (Discrete Fourier Transform) Math Library.js
│   └── LIBRARY - (Discrete Fourier Transform) Math Library.java
├── src/
│   ├── IMPLEMENTASI - (Discrete Fourier Transform) Karakterisasi Suara Vokal.py
│   ├── EKSPERIMEN - (Discrete Fourier Transform) Eksperimen Matematis Mandiri.py
│   └── PERBANDINGAN - (Discrete Fourier Transform) Manual vs Library.py
├── outputs/
│   ├── LAPORAN - (Discrete Fourier Transform) Karakterisasi Suara Vokal.csv
│   ├── LAPORAN - (Discrete Fourier Transform) Eksperimen Matematis Mandiri.csv
│   └── LAPORAN - (Discrete Fourier Transform) Perbandingan Manual vs Library.csv
└── visualisasi/
    ├── VISUALISASI - (Discrete Fourier Transform) Gelombang Waktu Vokal A.png
    ├── VISUALISASI - (Discrete Fourier Transform) Spektrum DFT Vokal A.png
    ├── VISUALISASI - (Discrete Fourier Transform) Gelombang Waktu Vokal I.png
    ├── VISUALISASI - (Discrete Fourier Transform) Spektrum DFT Vokal I.png
    ├── VISUALISASI - (Discrete Fourier Transform) Spektrum Perbandingan Lima Vokal.png
    ├── VISUALISASI - (Discrete Fourier Transform) Perbandingan Frekuensi Dominan Vokal.png
    ├── VISUALISASI - (Discrete Fourier Transform) Eksperimen Spektrum Amplitudo Multi-Nada.png
    ├── VISUALISASI - (Discrete Fourier Transform) Eksperimen Spektrum Fase Multi-Nada.png
    ├── VISUALISASI - (Discrete Fourier Transform) Eksperimen Resolusi Frekuensi vs Jumlah Sampel.png
    ├── VISUALISASI - (Discrete Fourier Transform) Eksperimen Aliasing Nyquist.png
    ├── VISUALISASI - (Discrete Fourier Transform) Perbandingan Waktu Eksekusi DFT Manual vs Library.png
    └── VISUALISASI - (Discrete Fourier Transform) Perbandingan Galat Numerik DFT Manual vs Library.png
```

---

## Cara Menjalankan

Jalankan perintah berikut dari dalam folder `7_Discrete Fourier Transform`:

### 1. Pengujian Library Matematis Mandiri (Python, Node.js, Java)
```powershell
python "lib\TEST - (Discrete Fourier Transform) Math Library.py"
node "lib\TEST - (Discrete Fourier Transform) Math Library.js"
java "lib\LIBRARY - (Discrete Fourier Transform) Math Library.java"
```

### 2. Implementasi, Eksperimen, dan Perbandingan
```powershell
python "src\IMPLEMENTASI - (Discrete Fourier Transform) Karakterisasi Suara Vokal.py"
python "src\EKSPERIMEN - (Discrete Fourier Transform) Eksperimen Matematis Mandiri.py"
python "src\PERBANDINGAN - (Discrete Fourier Transform) Manual vs Library.py"
```

> **Tip Eksplorasi:** Anda dapat meletakkan berkas audio `.wav` rekaman vokal sendiri di folder `data/`. Skrip `IMPLEMENTASI` akan otomatis mendeteksi dan mengarakterisasi seluruh berkas `.wav` di folder tersebut.

---

## Ringkasan Hasil Terverifikasi

### Karakterisasi Suara Vokal Nyata ($f_s = 8000\text{ Hz}$, $N = 1024$, $\Delta f = 7.8125\text{ Hz}$)

| Sampel | Frekuensi Dominan | Amplitudo Dominan | Tiga Puncak Teratas (Hz) | Selisih Parseval |
| :--- | :---: | :---: | :--- | :---: |
| Vokal A | 851.6 Hz | 0.0663 | 851.6, 171.9, 343.8 | `8.53e-14` |
| Vokal I | 210.9 Hz | 0.1794 | 210.9, 414.1, 351.6 | `1.56e-13` |
| Vokal U | 187.5 Hz | 0.1373 | 187.5, 375.0, 554.7 | `3.23e-13` |
| Vokal E | 859.4 Hz | 0.0467 | 859.4, 179.7, 734.4 | `3.55e-15` |
| Vokal O | 171.9 Hz | 0.0565 | 171.9, 570.3, 375.0 | `2.27e-13` |

### Validasi Numerik & Perbandingan Kinerja ($N = 1024$)

| Implementasi | Kompleksitas | Waktu Rata-Rata ($N=1024$) | Galat Maks vs Pustaka |
| :--- | :---: | :---: | :---: |
| `dft_manual` (loop Python murni) | $O(N^2)$ | ~692.04 ms | `2.76e-11` (vs NumPy) |
| `dft_matrix` (matriks $W \mathbf{x}$) | $O(N^2)$ | ~55.80 ms | `1.54e-11` (vs SciPy) |
| `numpy.fft.fft` | $O(N \log_2 N)$ | ~0.026 ms | Referensi |
| `scipy.fft.fft` | $O(N \log_2 N)$ | ~0.016 ms | Referensi |
