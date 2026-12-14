# Spesifikasi Perangkat dan Lingkungan

Run ID: `20260930-133458` | preset: `full`

## Format wajib sesuai soal

```text
CPU                        : 13th Gen Intel(R) Core(TM) i7-13650HX
Jumlah CPU Core / Thread   : 14 core fisik / 20 thread logis
RAM                        : 15.62 GiB
GPU                        : NVIDIA GeForce RTX 4050 Laptop GPU
Operating System           : Windows 11 (10.0.26200)
Python Version             : 3.14.4 (CPython, GIL aktif)
Deep Learning Framework    : PyTorch 2.14.0+cpu (build CPU-only)
Dataset Size               : 18900 gambar latih + 2700 gambar uji (dari total 27000 gambar EuroSAT)
Batch Size                 : 128
Number of Epochs           : 3
```

## Detail tambahan

| Item | Nilai |
| :--- | :--- |
| Torch intra-op threads (default) | 14 |
| Torch inter-op threads | 14 |
| Multiprocessing start method | spawn |
| CUDA tersedia untuk PyTorch | False |
| cuDNN | - |
| Backend monitoring GPU | nvidia-smi |
| NumPy | 2.5.3 |
| Pillow | 12.3.0 |
| psutil | 7.2.2 |
| GIL aktif | True |

Spesifikasi ini wajib dilaporkan karena hasil eksperimen parallel computing sangat bergantung pada jumlah core, kecepatan storage, dan apakah komputasi model berjalan di CPU atau GPU.
