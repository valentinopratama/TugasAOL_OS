# Analisis Multithreading dan Multiprocessing pada Pipeline Deep Learning

**Dataset EuroSAT · PyTorch · Studi kasus Windows · Tugas Sistem Operasi**

Proyek ini mengukur pengaruh **sequential**, **multithreading**, dan **multiprocessing** terhadap performa pipeline data dan proses training Deep Learning, lalu menulis laporan analisisnya secara otomatis.

Pertanyaan yang dijawab: *apakah menambah thread atau proses selalu membuat training lebih cepat?*

- **Penjelasan algoritma dan konsep:** [`PENJELASAN_ALGORITMA.md`](PENJELASAN_ALGORITMA.md) — baca ini untuk memahami kodenya
- **Hasil dan analisis:** `results/LAPORAN_HASIL.md` (dibuat setelah benchmark dijalankan)
- **Tabel lengkap:** `results/tabel_ringkasan.md`
- **Grafik:** `results/figures/`

---

## 1. Persyaratan

Sudah terpasang di komputer ini: Python 3.13, `torch` (build CPU), `numpy`, `pandas`, `matplotlib`, `pillow`, `psutil`, `jupyterlab`. Jadi benchmark **bisa langsung dijalankan tanpa instalasi tambahan**.

Kalau dijalankan di komputer lain:

```powershell
python -m pip install numpy pandas matplotlib pillow psutil
python -m pip install torch          # lihat catatan di bawah
```

Proyek ini **tidak membutuhkan torchvision**. Seluruh transform preprocessing ditulis manual dengan PIL + NumPy + torch, sehingga tidak ada risiko ketidakcocokan versi.

### Opsional: menjalankan training di GPU

`torch` yang terpasang saat ini adalah **build CPU-only** (`2.7.1+cpu`), jadi seluruh komputasi model berjalan di CPU meskipun ada GPU di laptop. Eksperimen tetap valid dan lengkap dalam kondisi ini — laporan akan menyebutkannya secara eksplisit dan menyesuaikan analisisnya.

Kalau ingin angka utilisasi GPU yang bermakna, pasang build CUDA. Ambil perintah yang tepat dari [pemilih instalasi resmi PyTorch](https://pytorch.org/get-started/locally/). Contoh untuk CUDA 12.6:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

**Kode tidak perlu diubah sama sekali** — device dipilih otomatis lewat `resolve_device()`.

### Opsional: monitoring GPU yang lebih murah

```powershell
python -m pip install nvidia-ml-py
```

Tanpa paket ini, monitoring memakai `nvidia-smi` (dipanggil sebagai proses baru, jadi hasilnya di-cache 1 detik). Tanpa keduanya, kolom GPU berisi NaN dan eksperimen tetap jalan.

---

## 2. Menjalankan benchmark

Jalankan dari folder proyek ini. **Gunakan terminal**, bukan menyalin isi skrip ke tempat lain — penjaga `if __name__ == "__main__":` wajib ada di Windows.

```powershell
# 1. Uji cepat dulu, ~1-3 menit. Pastikan semuanya jalan.
python run_benchmark.py --preset smoke --output-dir results_smoke

# 2. Preset untuk laporan, ~20-35 menit.
python run_benchmark.py --preset quick

# 3. Seluruh split EuroSAT, 3 epoch. Bisa 2-4 jam.
python run_benchmark.py --preset full
```

Ukuran setiap preset:

| Setelan | `smoke` | `quick` (default) | `full` |
| :--- | ---: | ---: | ---: |
| Gambar latih / uji | 512 / 256 | 6.000 / 1.500 | 18.900 / 2.700 |
| Epoch | 1 | 2 | 3 |
| Thread yang diuji | 2, 4 | 1, 2, 4, 8 | 1, 2, 4, 8 |
| Proses yang diuji | 2, 4 | 1, 2, 4, 8 | 1, 2, 4, 8 |
| Pengulangan A / B | 1 / 1 | 3 / 2 | 3 / 2 |
| Perkiraan durasi | 1–3 menit | 20–35 menit | 2–4 jam |

Saat mengukur: **gunakan charger** (bukan baterai) dan tutup aplikasi berat. Windows menurunkan clock CPU pada mode baterai, dan beban latar akan masuk ke hasil pengukuran.

### Penyesuaian yang sering dipakai

```powershell
# Tambah epoch supaya cold start multiprocessing punya kesempatan terbayar
python run_benchmark.py --preset quick --epochs 4

# Demonstrasikan oversubscription lebih ekstrem (16 proses di 14 core fisik)
python run_benchmark.py --preset quick --processes 1,2,4,8,16

# Bandingkan pipeline dari disk vs dari RAM (memisahkan pengaruh storage dari CPU)
python run_benchmark.py --preset quick --storage disk,ram

# Hanya satu profil beban kerja
python run_benchmark.py --preset quick --workloads HEAVY

# Lewati bagian tertentu
python run_benchmark.py --preset quick --skip-training
python run_benchmark.py --preset quick --skip-pipeline --skip-micro

# Geser bottleneck ke komputasi model (model lebih besar)
python run_benchmark.py --preset quick --model-width 64

# Paksa CPU walaupun CUDA tersedia
python run_benchmark.py --preset quick --force-cpu
```

Daftar lengkap argumen:

```powershell
python run_benchmark.py --help
```

Menghentikan di tengah jalan dengan `Ctrl+C` aman: worker dibersihkan dan hasil yang sudah tersimpan tetap ada.

---

## 3. Versi notebook

Untuk presentasi (tabel dan grafik tampil inline, mudah di-screenshot ke Canva):

```powershell
python -m jupyterlab benchmark_eurosat.ipynb
```

Atur `PRESET` di **Bagian 1**, lalu jalankan **Kernel → Restart Kernel and Run All Cells** dari atas ke bawah. Default `"smoke"` (± 2 menit) supaya Run All pertama tidak menyita waktu; ganti ke `"quick"` untuk run resmi laporan.

Notebook memanggil fungsi yang **sama** dengan CLI, jadi hasilnya identik dan tidak ada logika yang terduplikasi. Isinya 11 bagian: konfigurasi, spesifikasi perangkat, dataset dan preprocessing, bukti empiris thread vs proses, model, eksekusi eksperimen, tabel hasil, grafik, kontrol GIL, speedup dan titik impas, lalu kesimpulan.

Hasil preset `smoke` ditulis ke `results_smoke/` supaya tidak mencemari `results/` yang dipakai untuk laporan.

Notebook **tidak mendefinisikan kelas atau fungsi apa pun** yang dipakai worker — semuanya diambil dari berkas `.py`, sehingga worker `spawn` bisa meng-import-nya dengan benar. Kalau muncul `Can't get attribute ... on <module '__main__'>`, berarti ada objek yang dibuat di sel notebook lalu dipakai worker: **Restart Kernel** dan jalankan ulang dari atas. Setelah mengubah `os_parallel_utils.py`, restart kernel juga supaya proses utama dan worker memakai versi yang sama.

Untuk membaca hasil yang sudah ada tanpa mengukur ulang (atur `JALANKAN_BENCHMARK = False` di notebook, atau dari Python biasa):

```python
import benchmark_runner as B
results = B.load_results("results")
results["summary_a"]
```

---

## 4. Apa yang dihasilkan

```
results/
├── LAPORAN_HASIL.md                    # laporan analisis lengkap (mulai dari sini)
├── tabel_ringkasan.md                  # semua tabel, termasuk per pengulangan
├── spesifikasi_perangkat.md            # blok spesifikasi format soal
├── environment.json                    # hardware + versi library + latensi storage
├── experiment_config.json              # setelan run (untuk reproduksi)
├── eksperimen_a_pipeline_mentah.csv    # Eksperimen A, data mentah
├── eksperimen_a_ringkasan.csv          # Eksperimen A, rata-rata + speedup
├── eksperimen_b_training_per_epoch.csv # Eksperimen B, per epoch
├── eksperimen_b_per_run.csv            # Eksperimen B, per pengulangan
├── eksperimen_b_ringkasan.csv          # Eksperimen B, rata-rata + speedup
├── micro_*.csv                         # kontrol GIL, identitas worker, biaya tahap
├── titik_impas.csv                     # estimasi break-even epoch
├── kasus_perlambatan_*.csv             # kasus "worker naik, waktu naik"
├── konfigurasi_terbaik.csv             # tercepat per skenario
├── timeseries_sumber_daya_*.csv        # cuplikan monitor mentah
└── figures/
    ├── 00_contoh_dataset_eurosat.png
    ├── 01_profil_preprocessing.png
    ├── 02_waktu_pipeline_vs_workers.png      <- Execution Time vs Workers
    ├── 03_throughput_pipeline_vs_workers.png <- Throughput vs Workers
    ├── 04_speedup_dan_efisiensi.png
    ├── 05_waktu_training_vs_workers.png
    ├── 06_waktu_tunggu_data.png
    ├── 07_pemakaian_sumber_daya.png
    ├── 08_utilisasi_gpu.png
    ├── 09_biaya_cold_start.png
    ├── 10_kontrol_gil.png
    ├── 11_biaya_tahap_preprocessing.png
    └── 12_timeline_sumber_daya.png
```

`LAPORAN_HASIL.md` sudah memuat semua yang diminta soal: problem dan dataset, model, spesifikasi perangkat, metode sequential, implementasi multithreading, implementasi multiprocessing, experimental setup, hasil, grafik, analisis, dan kesimpulan. Narasi analisisnya dihitung dari data hasil, bukan ditulis manual, jadi tidak mungkin tertinggal dari angkanya.

---

## 5. Struktur kode

| Berkas | Peran |
| :--- | :--- |
| `os_parallel_utils.py` | Primitif: dataset EuroSAT, transform PIL, `ThreadedBatchLoader`, `ResourceMonitor`, `SmallCNN`, kernel pengukuran. **Wajib berupa berkas importable** karena worker `spawn` di Windows meng-import ulang modul dan mem-pickle objek |
| `benchmark_runner.py` | Orkestrasi: konfigurasi preset, sweep Eksperimen A/B/C, agregasi + speedup, grafik, generator laporan |
| `run_benchmark.py` | Entry point terminal dengan `if __name__ == "__main__":` dan parsing argumen |
| `benchmark_eurosat.ipynb` | Versi notebook untuk presentasi: memanggil fungsi yang sama dengan CLI, menampilkan tabel dan grafik inline |
| `kalibrasi_biaya.py` | Skrip kalibrasi sekali-pakai: mengukur latensi storage, biaya per tahap transform, dan biaya komputasi model. Dipakai untuk menentukan ukuran preset. Bukan bagian pipeline utama |

Tiga eksperimen yang dijalankan:

- **A — pipeline data saja.** Mengukur biaya baca + preprocessing tanpa model, dipisah menjadi *cold start* dan *steady state*.
- **B — training end-to-end.** Melatih `SmallCNN`, mengukur total waktu, waktu per epoch, dan `data_wait_sec` (berapa lama komputasi menganggur menunggu data).
- **C — micro-benchmark.** Kontrol GIL (Python murni vs SHA-256 vs decode JPEG vs pipeline nyata), identitas worker (PID/thread ID), biaya tiap tahap transform, latensi storage dingin vs hangat.

Penjelasan algoritma setiap bagian ada di [`PENJELASAN_ALGORITMA.md`](PENJELASAN_ALGORITMA.md).

---

## 6. Kalau ada masalah

Ringkasan cepat; versi lengkap dengan penjelasan ada di bagian 9 [`PENJELASAN_ALGORITMA.md`](PENJELASAN_ALGORITMA.md).

| Gejala | Penyebab dan solusi |
| :--- | :--- |
| `Can't get attribute ... on <module '__main__'>` | Objek didefinisikan di sel notebook. Ambil dari `os_parallel_utils.py`, restart kernel, Run All |
| Proses bercabang terus | Skrip dijalankan tanpa `if __name__ == "__main__":`. Pakai `python run_benchmark.py` |
| `WinError 1455` | Paging file habis (tiap worker memuat PyTorch). Kurangi `--processes`, tutup aplikasi lain |
| `DataLoader worker exited unexpectedly` | RAM/paging habis atau objek tidak picklable. Kurangi worker; restart kernel |
| `CUDA out of memory` | Kecilkan `--batch-size` atau `--model-width` |
| Hasil berbeda jauh antar pengulangan | Pakai charger, tutup aplikasi berat, naikkan `--repeats-pipeline` |
| Kolom GPU nol / NaN | `torch` build CPU-only, atau `nvidia-smi`/NVML tidak ada. Lihat bagian 1 |

Kode tidak berhenti saat satu konfigurasi gagal: kegagalan dicatat di `results/kegagalan.csv` beserta kategori error dan saran perbaikannya, lalu eksperimen dilanjutkan.

---

## 7. Batas interpretasi

Hasil berlaku untuk mesin, subset data, dan rentang worker yang diuji. Jumlah core, kecepatan storage, dan apakah model dilatih di CPU atau GPU semuanya mengubah jumlah worker optimal — itu sebabnya spesifikasi perangkat wajib dilaporkan.

Fokus proyek ini adalah performa sistem. Akurasi model dilaporkan hanya sebagai bukti bahwa semua konfigurasi benar-benar melatih model yang sama, bukan sebagai evaluasi model yang sudah konvergen.
