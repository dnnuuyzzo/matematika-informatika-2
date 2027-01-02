# Tugas Singular Value Decomposition (SVD)

Repositori ini berisi implementasi dari proyek Dekomposisi Nilai Singular (Singular Value Decomposition / SVD). SVD adalah pemfaktoran matriks A menjadi *A = UDV^(T)* dengan tujuan untuk melakukan analisis matematis dari penyusun dasar sebuah matriks, kompresi gambar, maupun reduksi dimensi.

## Struktur Folder dan File

Untuk memudahkan pemeriksaan, kode telah dibagi secara modular menjadi tiga bagian utama yang dapat langsung dieksekusi:

1. `01_Hitung_SVD_Manual.py`
   Script ini merupakan **Implementasi SVD Pure Python (Tanpa Library Eksternal seperti Numpy)**. 
   Di dalamnya terdapat kalkulasi Dekomposisi Nilai Singular menggunakan fungsi aljabar linear murni untuk mencari vektor eigen dan nilai eigen secara manual. Program ini mengeksekusi penyelesaian faktorisasi matriks 2x3.

2. `02_Kompresi_Gambar_SVD.py`
   Script ini adalah implementasi sistem SVD menggunakan **Numpy** yang diaplikasikan langsung pada **Kompresi Gambar**. Script ini akan mengambil gambar contoh, melakukan konversi ke bentuk matriks grayscale, dan menjalankan algoritma SVD untuk menurunkan kualitas/rank-nya sehingga memori kompresinya lebih kecil namun bentuk utamanya tetap dapat terlihat.

3. `03_Notebook_SVD_Kompresi.ipynb`
   Notebook Jupyter interaktif yang menyajikan analisa mendalam secara visual dan teoretis mengenai bagaimana SVD dapat diterapkan pada gambar. Di dalamnya terdapat visualisasi komparatif berbagai macam tingkat rank pada SVD.

**Folder Pendukung:**
- `/src` : Folder berisi modul tambahan (`plot.py`, `svd.py` menggunakan Numpy, dan `svd_manual.py` menggunakan Python murni).
- `/media` : Folder berisi sekumpulan gambar yang digunakan untuk testing algoritma kompresi.

## Cara Menjalankan Program

### 1. Menyiapkan Environment
Silakan instalasi terlebih dahulu *requirements* yang diperlukan:

        pip install -r requirements.txt

### 2. Menjalankan Kode Manual SVD 
Untuk menguji perhitungan manual (Pure Python), jalankan perintah:

        python 01_Hitung_SVD_Manual.py

### 3. Menjalankan Kode Kompresi Gambar
Untuk menguji implementasi SVD pada gambar, jalankan perintah:

        python 02_Kompresi_Gambar_SVD.py

Kontributor Utama Algoritma: <a href="https://github.com/indiradutta">Indira Dutta</a>
Disadur dan Dioptimalkan untuk Keperluan Tugas Pembelajaran SVD.
