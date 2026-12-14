# Tabel Ringkasan Hasil

Run ID: `20260930-133458` | preset: `full` | 3 pengulangan Eksperimen A, 2 pengulangan Eksperimen B

## Eksperimen A - pipeline data saja (steady state)

### Profil HEAVY (storage = disk)

| Method | Workers | Waktu 1 pass (s) | ± std | Throughput (img/s) | ms/batch | Startup (s) | CPU (core) | CPU sistem (%) | RAM sistem (GiB) | Speedup | Efficiency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 15.46 | 0.11 | 1222.7 | 104.4 | 0.11 | 1.00 | 17.3 | 13.77 | 1.00x | 1.00 |
| Multithreading | 1 | 15.36 | 0.05 | 1230.3 | 103.8 | 0.11 | 1.00 | 16.5 | 13.78 | 1.01x | 1.01 |
| Multithreading | 2 | 11.09 | 0.06 | 1705.0 | 74.9 | 0.16 | 1.67 | 22.2 | 13.79 | 1.39x | 0.70 |
| Multithreading | 4 | 11.04 | 0.06 | 1712.5 | 74.6 | 0.30 | 2.19 | 25.6 | 13.82 | 1.40x | 0.35 |
| Multithreading | 8 | 12.16 | 0.24 | 1554.7 | 82.2 | 0.67 | 2.36 | 27.0 | 14.09 | 1.27x | 0.16 |
| Multiprocessing | 1 | 15.75 | 0.43 | 1200.5 | 106.4 | 1.44 | 1.02 | 20.8 | 14.27 | 0.98x | 0.98 |
| Multiprocessing | 2 | 8.09 | 0.07 | 2336.0 | 54.7 | 2.70 | 2.04 | 24.1 | 14.28 | 1.91x | 0.96 |
| Multiprocessing | 4 | 4.40 | 0.11 | 4295.8 | 29.7 | 5.27 | 4.02 | 43.1 | 14.60 | 3.51x | 0.88 |
| Multiprocessing | 8 | 7.69 | 4.44 | 3617.6 | 52.0 | 10.89 | 4.24 | 58.3 | 15.26 | 2.01x | 0.25 |

### Profil LIGHT (storage = disk)

| Method | Workers | Waktu 1 pass (s) | ± std | Throughput (img/s) | ms/batch | Startup (s) | CPU (core) | CPU sistem (%) | RAM sistem (GiB) | Speedup | Efficiency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 6.82 | 0.08 | 2772.2 | 46.1 | 0.05 | 1.00 | 18.4 | 13.93 | 1.00x | 1.00 |
| Multithreading | 1 | 6.80 | 0.06 | 2777.7 | 46.0 | 0.05 | 1.00 | 21.1 | 13.81 | 1.00x | 1.00 |
| Multithreading | 2 | 4.82 | 0.04 | 3921.1 | 32.6 | 0.07 | 1.70 | 23.6 | 13.80 | 1.41x | 0.71 |
| Multithreading | 4 | 4.38 | 0.04 | 4315.2 | 29.6 | 0.12 | 2.47 | 30.2 | 13.91 | 1.56x | 0.39 |
| Multithreading | 8 | 5.20 | 0.07 | 3635.8 | 35.1 | 0.28 | 2.78 | 28.1 | 13.97 | 1.31x | 0.16 |
| Multiprocessing | 1 | 7.12 | 0.10 | 2653.9 | 48.1 | 1.41 | 1.07 | 21.4 | 14.03 | 0.96x | 0.96 |
| Multiprocessing | 2 | 3.75 | 0.05 | 5042.9 | 25.3 | 2.68 | 2.09 | 29.5 | 14.42 | 1.82x | 0.91 |
| Multiprocessing | 4 | 1.98 | 0.03 | 9530.9 | 13.4 | 5.30 | 4.13 | 43.7 | 14.72 | 3.44x | 0.86 |
| Multiprocessing | 8 | 1.23 | 0.02 | 15356.7 | 8.3 | 10.56 | 8.02 | 61.8 | 15.10 | 5.54x | 0.69 |

## Eksperimen B - training end-to-end

### Profil HEAVY - format tabel sesuai soal

| Method | Workers | Time/Epoch (s) | Total Time (s) | CPU Usage (core) | CPU Usage (%) | GPU Usage (%) | Throughput (img/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 95.97 | 243.92 | 11.12 | 67.4 | 1.0 | 246.1 |
| Multithreading | 1 | 63.78 | 159.24 | 12.68 | 72.8 | 1.1 | 444.2 |
| Multithreading | 2 | 27.14 | 81.00 | 15.03 | 88.6 | 0.3 | 701.6 |
| Multithreading | 4 | 28.44 | 86.28 | 14.96 | 86.6 | 1.4 | 665.3 |
| Multithreading | 8 | 29.45 | 86.04 | 14.76 | 85.1 | 0.4 | 645.6 |
| Multiprocessing | 1 | 33.90 | 102.05 | 14.46 | 86.9 | 0.8 | 557.7 |
| Multiprocessing | 2 | 26.47 | 82.92 | 14.63 | 84.5 | 1.6 | 715.4 |
| Multiprocessing | 4 | 27.88 | 86.49 | 14.24 | 82.6 | 0.0 | 678.3 |
| Multiprocessing | 8 | 26.64 | 114.25 | 12.34 | 76.9 | 0.4 | 711.9 |

### Profil HEAVY - versi lengkap

| Method | Workers | Total (s) | ± std | Epoch 1 (s) | Epoch steady (s) | Tunggu data (%) | Compute (s) | RSS puncak (GiB) | Proses anak | Speedup total | Speedup epoch | Akurasi test |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 243.92 | 113.33 | 51.97 | 95.97 | 63.9 | 27.56 | 0.72 | 0 | 1.00x | 1.00x | 0.489 |
| Multithreading | 1 | 159.24 | 83.00 | 31.68 | 63.78 | 33.2 | 28.09 | 0.70 | 0 | 1.53x | 1.50x | 0.489 |
| Multithreading | 2 | 81.00 | 5.38 | 26.72 | 27.14 | 1.1 | 26.84 | 0.71 | 0 | 3.01x | 3.54x | 0.498 |
| Multithreading | 4 | 86.28 | 2.24 | 29.40 | 28.44 | 1.9 | 27.91 | 0.69 | 0 | 2.83x | 3.37x | 0.496 |
| Multithreading | 8 | 86.04 | 6.47 | 27.15 | 29.45 | 3.0 | 28.55 | 0.91 | 0 | 2.84x | 3.26x | 0.613 |
| Multiprocessing | 1 | 102.05 | 2.40 | 34.26 | 33.90 | 13.2 | 29.41 | 0.91 | 1 | 2.39x | 2.83x | 0.636 |
| Multiprocessing | 2 | 82.92 | 0.82 | 29.98 | 26.47 | 1.7 | 26.02 | 1.10 | 2 | 2.94x | 3.63x | 0.495 |
| Multiprocessing | 4 | 86.49 | 0.25 | 30.74 | 27.88 | 1.6 | 27.42 | 1.51 | 4 | 2.82x | 3.44x | 0.510 |
| Multiprocessing | 8 | 114.25 | 33.50 | 60.97 | 26.64 | 2.0 | 26.10 | 2.40 | 8 | 2.13x | 3.60x | 0.429 |

### Profil LIGHT - format tabel sesuai soal

| Method | Workers | Time/Epoch (s) | Total Time (s) | CPU Usage (core) | CPU Usage (%) | GPU Usage (%) | Throughput (img/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 39.24 | 118.88 | 13.87 | 79.4 | 0.7 | 482.4 |
| Multithreading | 1 | 25.75 | 77.42 | 14.42 | 83.8 | 0.3 | 734.5 |
| Multithreading | 2 | 24.54 | 74.59 | 14.41 | 83.4 | 0.7 | 771.6 |
| Multithreading | 4 | 25.01 | 76.66 | 14.40 | 83.3 | 1.3 | 757.6 |
| Multithreading | 8 | 27.14 | 82.32 | 14.25 | 82.8 | 1.3 | 698.3 |
| Multiprocessing | 1 | 25.65 | 78.64 | 14.16 | 82.0 | 0.1 | 737.5 |
| Multiprocessing | 2 | 28.03 | 84.86 | 13.90 | 86.1 | 1.8 | 674.6 |
| Multiprocessing | 4 | 26.66 | 84.49 | 13.65 | 81.3 | 0.0 | 713.4 |
| Multiprocessing | 8 | 26.88 | 91.40 | 13.09 | 79.8 | 1.6 | 705.0 |

### Profil LIGHT - versi lengkap

| Method | Workers | Total (s) | ± std | Epoch 1 (s) | Epoch steady (s) | Tunggu data (%) | Compute (s) | RSS puncak (GiB) | Proses anak | Speedup total | Speedup epoch | Akurasi test |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 (baseline) | 118.88 | 0.17 | 40.41 | 39.24 | 29.2 | 27.77 | 0.73 | 0 | 1.00x | 1.00x | 0.851 |
| Multithreading | 1 | 77.42 | 1.47 | 25.93 | 25.75 | 0.4 | 25.64 | 0.66 | 0 | 1.54x | 1.52x | 0.851 |
| Multithreading | 2 | 74.59 | 2.31 | 25.51 | 24.54 | 0.6 | 24.40 | 0.77 | 0 | 1.59x | 1.60x | 0.851 |
| Multithreading | 4 | 76.66 | 0.53 | 26.65 | 25.01 | 1.0 | 24.76 | 0.84 | 0 | 1.55x | 1.57x | 0.851 |
| Multithreading | 8 | 82.32 | 2.63 | 28.03 | 27.14 | 1.7 | 26.68 | 0.91 | 0 | 1.44x | 1.45x | 0.851 |
| Multiprocessing | 1 | 78.64 | 0.26 | 27.34 | 25.65 | 1.3 | 25.31 | 0.95 | 1 | 1.51x | 1.53x | 0.851 |
| Multiprocessing | 2 | 84.86 | 0.44 | 28.79 | 28.03 | 1.3 | 27.67 | 1.10 | 2 | 1.40x | 1.40x | 0.851 |
| Multiprocessing | 4 | 84.49 | 0.66 | 31.18 | 26.66 | 1.4 | 26.30 | 1.52 | 4 | 1.41x | 1.47x | 0.851 |
| Multiprocessing | 8 | 91.40 | 0.11 | 37.64 | 26.88 | 1.3 | 26.52 | 2.48 | 8 | 1.30x | 1.46x | 0.851 |

## Perkiraan titik impas (break-even)

Model: `T(n) = overhead_awal + n * waktu_epoch_steady`. Kolom terakhir adalah perkiraan jumlah epoch minimum agar konfigurasi paralel mengalahkan sequential. Ini ekstrapolasi dari dua angka terukur, bukan hasil training yang lebih panjang.

| Profil | Konfigurasi | Overhead awal (s) | Epoch steady (s) | Hemat / epoch (s) | Titik impas (epoch) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| HEAVY | Sequential (0) | 0.00 | 95.97 | 0.00 | 0.0 |
| HEAVY | Multithreading (1) | 0.00 | 63.78 | 32.20 | 1.0 |
| HEAVY | Multithreading (2) | 0.00 | 27.14 | 68.84 | 1.0 |
| HEAVY | Multithreading (4) | 0.96 | 28.44 | 67.53 | 0.0 |
| HEAVY | Multithreading (8) | 0.00 | 29.45 | 66.53 | 1.0 |
| HEAVY | Multiprocessing (1) | 0.36 | 33.90 | 62.08 | 0.0 |
| HEAVY | Multiprocessing (2) | 3.51 | 26.47 | 69.50 | 0.1 |
| HEAVY | Multiprocessing (4) | 2.86 | 27.88 | 68.10 | 0.0 |
| HEAVY | Multiprocessing (8) | 34.33 | 26.64 | 69.34 | 0.5 |
| LIGHT | Sequential (0) | 1.18 | 39.24 | 0.00 | 0.0 |
| LIGHT | Multithreading (1) | 0.19 | 25.75 | 13.49 | 1.0 |
| LIGHT | Multithreading (2) | 0.96 | 24.54 | 14.70 | 1.0 |
| LIGHT | Multithreading (4) | 1.64 | 25.01 | 14.23 | 0.0 |
| LIGHT | Multithreading (8) | 0.89 | 27.14 | 12.09 | 1.0 |
| LIGHT | Multiprocessing (1) | 1.69 | 25.65 | 13.58 | 0.0 |
| LIGHT | Multiprocessing (2) | 0.75 | 28.03 | 11.20 | 1.0 |
| LIGHT | Multiprocessing (4) | 4.52 | 26.66 | 12.58 | 0.3 |
| LIGHT | Multiprocessing (8) | 10.76 | 26.88 | 12.35 | 0.8 |

## Eksperimen kontrol GIL

| Tugas | Mode | Workers | Jumlah task | Startup (s) | Waktu task (s) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Python murni (memegang GIL) | sequential | 0 | 2 | 0.00 | 0.27 | 1.00x |
| Python murni (memegang GIL) | threads | 2 | 4 | 0.00 | 0.68 | 0.79x |
| Python murni (memegang GIL) | processes | 2 | 4 | 1.36 | 0.28 | 1.89x |
| Python murni (memegang GIL) | threads | 4 | 8 | 0.00 | 1.18 | 0.90x |
| Python murni (memegang GIL) | processes | 4 | 8 | 1.49 | 0.31 | 3.45x |
| SHA-256 (melepas GIL) | sequential | 0 | 2 | 0.00 | 0.05 | 1.00x |
| SHA-256 (melepas GIL) | threads | 2 | 4 | 0.00 | 0.05 | 1.99x |
| SHA-256 (melepas GIL) | processes | 2 | 4 | 1.37 | 0.05 | 1.98x |
| SHA-256 (melepas GIL) | threads | 4 | 8 | 0.00 | 0.05 | 3.61x |
| SHA-256 (melepas GIL) | processes | 4 | 8 | 1.50 | 0.06 | 3.35x |
| Decode JPEG saja | sequential | 0 | 2 | 0.00 | 0.06 | 1.00x |
| Decode JPEG saja | threads | 2 | 4 | 0.01 | 0.15 | 0.76x |
| Decode JPEG saja | processes | 2 | 4 | 1.91 | 0.07 | 1.71x |
| Decode JPEG saja | threads | 4 | 8 | 0.01 | 0.32 | 0.72x |
| Decode JPEG saja | processes | 4 | 8 | 1.86 | 0.07 | 3.17x |
| Pipeline nyata HEAVY (baca+decode+augmentasi) | sequential | 0 | 2 | 0.00 | 0.85 | 1.00x |
| Pipeline nyata HEAVY (baca+decode+augmentasi) | threads | 2 | 4 | 0.00 | 1.65 | 1.03x |
| Pipeline nyata HEAVY (baca+decode+augmentasi) | processes | 2 | 4 | 1.74 | 0.68 | 2.50x |
| Pipeline nyata HEAVY (baca+decode+augmentasi) | threads | 4 | 8 | 0.00 | 2.91 | 1.17x |
| Pipeline nyata HEAVY (baca+decode+augmentasi) | processes | 4 | 8 | 1.89 | 0.71 | 4.79x |

## Identitas worker (bukti thread vs proses)

| Metode | Workers | PID proses utama | PID unik | Thread ID unik | Hanya PID utama? | Urutan sampel terjaga? |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| sequential | 0 | 6012 | 1 | 1 | True | True |
| threading | 4 | 6012 | 1 | 4 | True | True |
| multiprocessing | 4 | 6012 | 4 | 4 | False | True |

## Biaya tiap tahap preprocessing (1 thread)

| Profil | Tahap | us / sampel |
| :--- | :--- | ---: |
| LIGHT | baca file + decode JPEG | 136.9 |
| LIGHT | ToTensor | 72.3 |
| LIGHT | Normalize | 104.3 |
| HEAVY | baca file + decode JPEG | 127.1 |
| HEAVY | RandomCrop | 12.6 |
| HEAVY | RandomHorizontalFlip | 1.9 |
| HEAVY | RandomRotation | 75.5 |
| HEAVY | ColorJitter | 335.3 |
| HEAVY | GaussianBlur | 78.4 |
| HEAVY | ToTensor | 23.6 |
| HEAVY | Normalize | 99.6 |

## Latensi storage

| Kondisi | us / berkas | MB / detik |
| :--- | ---: | ---: |
| Dingin (belum di page cache) | 8650 | 0.4 |
| Hangat (sudah di page cache) | 63 | 52.2 |

## Eksperimen B - setiap pengulangan (data mentah per run)

| Profil | Konfigurasi | Ulangan | Total (s) | Epoch 1 (s) | Epoch steady (s) | Akurasi test |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| HEAVY | Multiprocessing (1) | 1 | 103.75 | 35.27 | 34.24 | 0.636 |
| HEAVY | Multiprocessing (1) | 2 | 100.35 | 33.24 | 33.55 | 0.636 |
| HEAVY | Multiprocessing (2) | 1 | 83.51 | 29.75 | 26.88 | 0.495 |
| HEAVY | Multiprocessing (2) | 2 | 82.34 | 30.22 | 26.06 | 0.495 |
| HEAVY | Multiprocessing (4) | 1 | 86.31 | 30.94 | 27.69 | 0.510 |
| HEAVY | Multiprocessing (4) | 2 | 86.67 | 30.54 | 28.07 | 0.510 |
| HEAVY | Multiprocessing (8) | 1 | 90.56 | 34.83 | 27.86 | 0.429 |
| HEAVY | Multiprocessing (8) | 2 | 137.94 | 87.11 | 25.41 | 0.429 |
| HEAVY | Sequential (0) | 1 | 324.06 | 49.47 | 137.29 | 0.489 |
| HEAVY | Sequential (0) | 2 | 163.79 | 54.47 | 54.66 | 0.489 |
| HEAVY | Multithreading (1) | 1 | 217.93 | 31.17 | 93.38 | 0.489 |
| HEAVY | Multithreading (1) | 2 | 100.55 | 32.20 | 34.18 | 0.489 |
| HEAVY | Multithreading (2) | 1 | 77.19 | 24.12 | 26.54 | 0.460 |
| HEAVY | Multithreading (2) | 2 | 84.80 | 29.32 | 27.74 | 0.537 |
| HEAVY | Multithreading (4) | 1 | 84.69 | 29.10 | 27.80 | 0.546 |
| HEAVY | Multithreading (4) | 2 | 87.86 | 29.69 | 29.09 | 0.446 |
| HEAVY | Multithreading (8) | 1 | 81.46 | 25.50 | 27.98 | 0.613 |
| HEAVY | Multithreading (8) | 2 | 90.61 | 28.80 | 30.91 | 0.613 |
| LIGHT | Multiprocessing (1) | 1 | 78.46 | 28.30 | 25.08 | 0.851 |
| LIGHT | Multiprocessing (1) | 2 | 78.83 | 26.39 | 26.22 | 0.851 |
| LIGHT | Multiprocessing (2) | 1 | 85.17 | 28.64 | 28.27 | 0.851 |
| LIGHT | Multiprocessing (2) | 2 | 84.54 | 28.94 | 27.80 | 0.851 |
| LIGHT | Multiprocessing (4) | 1 | 84.96 | 32.29 | 26.34 | 0.851 |
| LIGHT | Multiprocessing (4) | 2 | 84.03 | 30.07 | 26.98 | 0.851 |
| LIGHT | Multiprocessing (8) | 1 | 91.47 | 37.24 | 27.12 | 0.851 |
| LIGHT | Multiprocessing (8) | 2 | 91.32 | 38.03 | 26.65 | 0.851 |
| LIGHT | Sequential (0) | 1 | 118.77 | 41.45 | 38.66 | 0.851 |
| LIGHT | Sequential (0) | 2 | 119.00 | 39.37 | 39.81 | 0.851 |
| LIGHT | Multithreading (1) | 1 | 76.38 | 25.58 | 25.40 | 0.851 |
| LIGHT | Multithreading (1) | 2 | 78.47 | 26.28 | 26.09 | 0.851 |
| LIGHT | Multithreading (2) | 1 | 72.95 | 24.85 | 24.05 | 0.851 |
| LIGHT | Multithreading (2) | 2 | 76.22 | 26.16 | 25.03 | 0.851 |
| LIGHT | Multithreading (4) | 1 | 77.04 | 26.77 | 25.13 | 0.851 |
| LIGHT | Multithreading (4) | 2 | 76.29 | 26.52 | 24.88 | 0.851 |
| LIGHT | Multithreading (8) | 1 | 80.46 | 27.87 | 26.30 | 0.851 |
| LIGHT | Multithreading (8) | 2 | 84.18 | 28.20 | 27.99 | 0.851 |
