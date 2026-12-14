# Penjelasan Algoritma dan Konsep

Dokumen ini menjelaskan **apa yang dikerjakan kode**, **algoritma di dalamnya**, dan **mengapa dirancang begitu**. Tujuannya supaya kamu bisa menjelaskan setiap angka di laporan dan setiap keputusan desain saat presentasi, tanpa harus membaca ulang seluruh kode.

Urutan baca yang disarankan: bagian 1 (gambaran besar) → bagian 2 (konsep OS) → bagian 4 (algoritma inti) → bagian 7 (cara membaca hasil).

---

## Daftar isi

1. [Gambaran besar](#1-gambaran-besar)
2. [Konsep sistem operasi yang dipakai](#2-konsep-sistem-operasi-yang-dipakai)
3. [Peta berkas](#3-peta-berkas)
4. [Algoritma inti](#4-algoritma-inti)
5. [Metrik dan rumus](#5-metrik-dan-rumus)
6. [Kontrol keadilan eksperimen](#6-kontrol-keadilan-eksperimen)
7. [Cara membaca hasil](#7-cara-membaca-hasil)
8. [Keputusan desain dan alasannya](#8-keputusan-desain-dan-alasannya)
9. [Troubleshooting](#9-troubleshooting)
10. [Bahan presentasi](#10-bahan-presentasi)

---

## 1. Gambaran besar

### Masalah yang diuji

Tugas ini **bukan** tentang mendapatkan akurasi tinggi. Yang diuji adalah satu pertanyaan sistem operasi:

> Kalau pipeline data Deep Learning dijalankan dengan beberapa thread atau beberapa proses, apakah prosesnya jadi lebih cepat? Berapa banyak? Dan kapan justru jadi lebih lambat?

### Dataset dan model

| Komponen | Pilihan | Alasan |
| :--- | :--- | :--- |
| Dataset | EuroSAT RGB, 27.000 citra satelit 64x64, 10 kelas | Sudah tersedia lokal sebagai **berkas JPEG terpisah**, jadi pipeline-nya realistis: ada I/O disk + decode JPEG + augmentasi |
| Problem | Image classification multi-kelas | Paling langsung untuk mengamati pipeline data |
| Model | `SmallCNN` (3 blok Conv-BN-ReLU-MaxPool + Linear) | Sengaja kecil supaya komputasi model tidak menutupi efek pipeline data |
| Framework | PyTorch (`torch.utils.data`) | `DataLoader` punya dukungan multiprocessing bawaan yang matang |

Preprocessing **tidak** memakai torchvision. Semua transform ditulis manual dengan PIL + NumPy + torch. Dua alasan: (1) proyek jadi hanya butuh paket yang sudah ada di komputermu, (2) kita bisa mengukur biaya CPU setiap tahap satu per satu.

### Tiga skenario yang dibandingkan

```
Sequential      : DataLoader(num_workers=0)
                  Satu proses, satu alur. Baca -> decode -> augmentasi -> collate,
                  semuanya di proses utama. Ini baseline.

Multithreading  : ThreadedBatchLoader (buatan sendiri, ThreadPoolExecutor)
                  N thread di DALAM satu proses. Berbagi memori, tanpa pickling,
                  tetapi bytecode Python-nya diserialkan oleh GIL.

Multiprocessing : DataLoader(num_workers=N)
                  N proses terpisah. Bebas GIL, tetapi harus spawn proses,
                  import ulang PyTorch, pickle dataset, dan kirim batch via IPC.
```

Jumlah worker yang diuji: **1, 2, 4, 8** untuk keduanya (bisa diubah lewat argumen CLI).

### Dua profil beban kerja

Satu titik pengukuran tidak cukup untuk menarik kesimpulan. Karena itu setiap konfigurasi diuji pada dua profil preprocessing:

| Profil | Tahapan | Yang diwakili |
| :--- | :--- | :--- |
| **LIGHT** | ToTensor → Normalize | Preprocessing **bukan** bottleneck. Overhead paralelisasi jadi relatif besar. |
| **HEAVY** | RandomCrop → HorizontalFlip → Rotation → ColorJitter → GaussianBlur → ToTensor → Normalize | Preprocessing **memang** bottleneck. Paralelisasi punya ruang untuk membantu. |

Kalau kesimpulannya berbeda antara LIGHT dan HEAVY, itu bukan kegagalan eksperimen. Itu justru temuan utamanya: **jawabannya bergantung pada beban kerja.**

### Tiga eksperimen

| Eksperimen | Yang diukur | Mengapa perlu |
| :--- | :--- | :--- |
| **A — pipeline saja** | Waktu satu pass data, tanpa model | Tanpa komputasi model, tidak ada yang bisa "menutupi" biaya data. Efek paralelisasi terlihat paling murni. |
| **B — training end-to-end** | Waktu training sesungguhnya + waktu tunggu data | Di sini pipeline data **bersaing** dan sekaligus **ber-overlap** dengan komputasi model. Kesimpulannya bisa berbeda dari A. |
| **C — micro-benchmark** | Kontrol GIL, identitas worker, biaya tiap tahap, latensi storage | Mengubah "kelihatannya karena GIL" menjadi bukti terukur. |

---

## 2. Konsep sistem operasi yang dipakai

### 2.1 Proses vs thread

| | Proses | Thread |
| :--- | :--- | :--- |
| Ruang memori | Terpisah | Berbagi |
| Biaya pembuatan | Mahal (di Windows: interpreter baru + import ulang) | Murah (beberapa mikrodetik) |
| Bertukar data | Perlu serialisasi / shared memory | Langsung, satu ruang memori |
| Dibatasi GIL? | Tidak (tiap proses punya GIL sendiri) | Ya, untuk bytecode Python |
| Kalau crash | Terisolasi | Bisa menjatuhkan seluruh proses |

Kode membuktikan perbedaan ini secara empiris lewat `WorkerIdentityDataset`: setiap sampel melaporkan `(pid, thread_id)` milik pemrosesnya. Hasilnya ada di tabel "Identitas worker" — multithreading memberi **1 PID dengan banyak thread ID**, multiprocessing memberi **beberapa PID berbeda**.

### 2.2 GIL (Global Interpreter Lock)

GIL adalah satu kunci global di CPython yang memastikan hanya **satu thread** yang mengeksekusi bytecode Python pada satu waktu. Konsekuensinya sering disalahpahami. Yang benar:

- Tugas **CPU-bound Python murni** (loop, aritmetika di level Python) → thread **tidak** membantu.
- Tugas yang **melepas GIL** → thread **membantu**. GIL dilepas saat:
  - menunggu I/O (`open`, `read`, socket),
  - menjalankan ekstensi C yang eksplisit melepasnya: decode/filter Pillow, `hashlib`, operasi tensor PyTorch, banyak fungsi NumPy.

Pipeline EuroSAT ini **didominasi** oleh pekerjaan jenis kedua (baca berkas, decode JPEG, filter Pillow, operasi tensor). Karena itu multithreading di proyek ini **tetap memberi percepatan nyata**, berbeda dari intuisi umum "thread Python tidak ada gunanya".

Eksperimen kontrol GIL menguji empat beban kerja berbeda untuk memisahkan pengaruh ini:

| Task | Sifat | Prediksi untuk thread |
| :--- | :--- | :--- |
| `python_cpu_task` | loop Python murni | ≈ 1,0x (tidak membantu) |
| `hash_cpu_task` | SHA-256 atas buffer besar, `hashlib` melepas GIL | mendekati jumlah thread |
| `jpeg_decode_task` | decode JPEG 64x64 dari memori | sedang — gambar kecil, porsi Python relatif besar |
| `pipeline_sample_task` | **pekerjaan pipeline nyata**: baca berkas + decode + augmentasi | paling relevan untuk menjelaskan Eksperimen A/B |

### 2.3 `spawn` vs `fork`

Windows (dan macOS sejak Python 3.8) memakai **spawn**. Artinya setiap worker:

1. memulai interpreter Python yang benar-benar baru,
2. meng-**import ulang** modul yang dibutuhkan (termasuk PyTorch, ± 1–2 detik per worker),
3. menerima objek `Dataset` melalui **pickling**.

Tiga akibat praktis yang membentuk desain kode ini:

- **Semua kelas/fungsi yang menyeberangi batas proses harus berada di berkas `.py` yang importable**, bukan di sel notebook. Objek di sel notebook hidup di modul `__main__` milik kernel, dan interpreter baru tidak bisa melihatnya. Inilah alasan `os_parallel_utils.py` ada.
- **Skrip wajib punya `if __name__ == "__main__":`**. Tanpa itu, setiap worker yang meng-import skrip utama akan menjalankan ulang seluruh benchmark → proses bercabang tanpa henti.
- **Cold start itu mahal dan terukur.** Di mesin uji, membuat worker memakan ± 2 detik. Biaya ini yang membuat multiprocessing bisa **kalah** pada training pendek meskipun pipeline-nya lebih cepat.

### 2.4 Prefetching dan overlap

`DataLoader` (dan `ThreadedBatchLoader` buatan kita) menyiapkan batch **di depan** sambil proses utama mengerjakan komputasi model. Jumlah batch yang boleh "in flight" dibatasi:

```
batch in flight maksimum = num_workers x prefetch_factor
```

Batas ini penting: tanpa batas, seluruh epoch bisa diproduksi sekaligus dan memori meledak. Dengan batas, memori tetap terkendali dan pekerjaan tetap ber-overlap.

Konsekuensi untuk pengukuran: kalau satu pass hanya terdiri dari sedikit batch, jendela prefetch bisa mendominasi hasil. Karena itu preset `quick` memakai 6000 gambar (± 47 batch) agar jauh lebih besar daripada jendela prefetch maksimum (8 worker × 2 = 16 batch).

### 2.5 Oversubscription

Perangkat punya jumlah core terbatas. Total thread yang aktif saat training kira-kira:

```
(jumlah worker x 1 thread intra-op) + (thread intra-op proses utama untuk komputasi model)
```

Begitu angka itu melewati jumlah core logis, thread berebut core, OS harus melakukan **context switch** lebih sering, cache CPU jadi kurang efektif, dan waktu **bertambah** bukan berkurang. Ini penjelasan utama fenomena "terlalu banyak worker justru memperlambat".

Catatan khusus untuk mesin **CPU-only**: worker data dan komputasi model memperebutkan CPU yang **sama**. Pada setup GPU, keduanya berada di perangkat berbeda sehingga overlap-nya jauh lebih menguntungkan.

### 2.6 Page cache OS

Sistem operasi menyimpan berkas yang baru dibaca di RAM (page cache). Bedanya dramatis dan terukur di proyek ini: berkas JPEG yang **belum** ada di cache butuh ribuan mikrodetik per berkas, sedangkan yang **sudah** di cache hanya puluhan mikrodetik — selisih puluhan hingga ratusan kali.

Kalau ini dibiarkan, konfigurasi yang dijalankan **paling awal** akan menanggung seluruh I/O dingin dan terlihat lambat bukan karena metodenya, melainkan karena urutannya. Solusi yang dipakai:

1. `prewarm_page_cache()` membaca semua berkas sekali **sebelum** benchmark, sehingga semua konfigurasi diuji pada kondisi cache hangat;
2. efek storage dingin diukur **terpisah** oleh `measure_storage_latency()` dan dilaporkan sebagai temuan tersendiri.

### 2.7 Hukum Amdahl secara praktis

Kalau porsi `p` dari pekerjaan bisa diparalelkan dengan `k` worker:

```
Speedup(k) <= 1 / ( (1 - p) + p/k )
```

Di proyek ini `1 - p` bukan cuma teori, tetapi bagian yang benar-benar bisa ditunjuk: komputasi model, collate di proses utama, transfer batch, dan sisa kerja yang tidak diparalelkan. Begitu pipeline data sudah bukan bottleneck, `p` mengecil dan menambah worker tidak lagi mempercepat apa pun.

---

## 3. Peta berkas

```
Tugas 1/
├── os_parallel_utils.py     # Primitif: dataset, transform, loader, monitor, model,
│                            # kernel pengukuran. WAJIB importable (dipakai worker spawn).
├── benchmark_runner.py      # Orkestrasi: sweep konfigurasi, agregasi, grafik, laporan
├── run_benchmark.py         # Entry point terminal (punya if __name__ == "__main__")
├── benchmark_eurosat.ipynb  # Versi notebook untuk presentasi
├── requirements.txt
├── README.md                # Cara menjalankan
├── PENJELASAN_ALGORITMA.md  # Dokumen ini
├── dataset/EuroSAT/         # Data (sudah ada)
└── results/                 # Keluaran: CSV, figures/, LAPORAN_HASIL.md, dll
```

Isi `os_parallel_utils.py` per bagian:

| Bagian | Isi |
| ---: | :--- |
| 1 | Konstanta dan label konfigurasi |
| 2 | Reproducibility: seed, kontrol thread intra-op PyTorch |
| 3 | Transform preprocessing (PIL), profil LIGHT dan HEAVY |
| 4 | Dataset EuroSAT mode DISK dan RAM, pemilihan subset, prewarm cache |
| 5 | `EpochSeededSampler` — komposisi batch identik antar-metode |
| 6 | `LoaderSettings`, `ThreadedBatchLoader`, factory loader |
| 7 | `GPUQuery`, `ResourceMonitor` |
| 8 | `SmallCNN`, utilitas device, evaluasi |
| 9 | Kernel Eksperimen A (`iterate_loader`, `run_loader_benchmark`) |
| 10 | Kernel Eksperimen B (`train_one_run`) |
| 11 | Micro-benchmark: biaya sampel, profil tahap, kontrol GIL, latensi storage |
| 12 | Informasi sistem (spesifikasi perangkat wajib) |
| 13 | Klasifikasi error + saran perbaikan |

---

## 4. Algoritma inti

### 4.1 Pemilihan subset stratified

**Masalah:** kalau setiap metode mendapat data berbeda, perbedaan waktu bisa berasal dari datanya, bukan dari metodenya.

**Algoritma** (`stratified_subset_indices`):

```
1. Kelompokkan indeks berdasarkan kelas.
2. per_class, sisa = bagi(num_samples, jumlah_kelas)
3. Untuk setiap kelas ke-i:
      ambil (per_class + 1 jika i < sisa) indeks secara acak TANPA pengembalian,
      memakai generator yang hanya diseed oleh `seed`
4. Gabungkan, lalu urutkan hasilnya.
```

Sifat yang dijamin: hasilnya **deterministik terhadap seed** dan **seimbang antar-kelas**. Semua metode, semua profil, dan semua pengulangan melihat subset yang sama persis.

### 4.2 `EpochSeededSampler` — urutan batch identik

**Masalah:** urutan acak yang berbeda membuat komposisi batch berbeda, sehingga jumlah batch parsial, pola cache, dan bahkan hasil training bisa berbeda.

**Algoritma:**

```
__iter__():
    generator = torch.Generator seeded dengan (seed * 1_000_003 + epoch)
    return iter(torch.randperm(num_samples, generator=generator))
```

Karena urutannya hanya fungsi dari `(seed, epoch)`, ketiga loader mengunjungi sampel yang sama dalam urutan yang sama pada setiap epoch. Sampler selalu berjalan di proses utama (juga saat memakai `persistent_workers`), jadi tidak ada duplikasi indeks antar-worker.

### 4.3 `ThreadedBatchLoader` — jendela prefetch terbatas

Ini loader multithreading yang ditulis sendiri, dirancang supaya **satu-satunya** perbedaan terhadap varian multiprocessing adalah thread vs proses.

```
__iter__():
    executor = ThreadPoolExecutor(num_threads,
                                  initializer = set torch threads ke 1)
    pending  = deque()
    sumber   = generator potongan indeks berukuran batch_size

    # isi jendela awal
    untuk tiap indices dalam ambil(sumber, num_threads * prefetch_factor):
        pending.append( executor.submit(load_batch, indices) )

    selama pending tidak kosong:
        batch = pending.popleft().result()      # menunggu batch TERDEPAN
        indices_berikut = next(sumber, None)
        jika indices_berikut ada:
            pending.append( executor.submit(load_batch, indices_berikut) )
        yield batch                             # urutan sampler terjaga

load_batch(indices):
    return collate([ dataset[i] for i in indices ])   # 1 task = 1 batch penuh
```

Empat keputusan penting dan alasannya:

| Keputusan | Alasan |
| :--- | :--- |
| 1 task = 1 batch penuh (bukan 1 sampel) | Persis seperti kerja satu worker `DataLoader`, jadi perbandingannya setara |
| Jendela dibatasi `num_threads * prefetch_factor` | Memori tetap terkendali; tidak menyubmit seluruh epoch sekaligus |
| `popleft()` (FIFO), bukan `as_completed()` | Batch keluar dalam urutan sampler, jadi label selalu cocok dengan gambar |
| `initializer` set `torch.set_num_threads(1)` | Mencegah N thread × M thread OpenMP (oversubscription tersembunyi) |

### 4.4 Pengukuran dua fase Eksperimen A

**Masalah:** kalau cold start dan kecepatan steady dicampur, kesimpulannya menyesatkan. Pipeline bisa 4x lebih cepat tetapi total waktunya lebih lambat.

**Algoritma** (`run_loader_benchmark`):

```
FASE 0 — konstruksi + pemanasan (cold start)
    t0 = now
    loader = create_loader(...)
    construct_sec = now - t0
    sampler.set_epoch(0)
    cold = iterate_loader(loader, max_batches = 8)
    startup_sec = construct_sec + waktu sampai batch PERTAMA tiba
        -> untuk multiprocessing, ini mencakup spawn proses + import + pickling

FASE 1 — steady state (worker sudah hidup)
    sampler.set_epoch(1)
    monitor.start()
    reset_start = now
    source = iter(loader)                  # menguras sisa pekerjaan fase 0
    monitor.sample_now(include_gpu=False)  # cuplikan batas DULU
    reset_end = now                        # BARU stopwatch jendela dimulai
    steady = iterate_loader(source)        # satu pass penuh
    window_end = monitor.sample_now(include_gpu=False)
    monitor.stop()
    resources = monitor.summarize(reset_end, window_end)
```

Dua detail yang mudah salah dan sengaja ditangani:

1. **Urutan cuplikan monitor.** Cuplikan diambil **sebelum** stopwatch dimulai. Kalau dibalik, waktu yang dipakai monitor (psutil, dan kalau tidak dijaga juga `nvidia-smi`) menjadi waktu gratis bagi worker untuk menyiapkan batch di latar belakang — metode paralel akan terlihat jauh lebih cepat daripada kenyataannya.
2. **Pembacaan GPU di-cache dan dilewati pada cuplikan batas.** Membaca via `nvidia-smi` berarti **membuat proses baru** setiap kali (puluhan milidetik). Selain lambat, proses `nvidia-smi` adalah **anak** dari proses kita, jadi CPU-nya bisa salah dibebankan ke pipeline data. Keduanya ditangani: hasil di-cache minimal 1 detik, proses helper difilter dari pohon proses, dan cuplikan batas memakai `include_gpu=False`.

### 4.5 Konsumen batch yang jujur

```
untuk setiap (images, labels) dari loader:
    touched += images.reshape(-1)[::1024].sum()   # 1 float32 per halaman 4 KiB
```

Kenapa ada baris yang tampak tidak berguna ini? Batch dari worker multiprocessing datang melalui **shared memory**. Kalau proses utama tidak pernah benar-benar menyentuh isinya, biaya *page-in* halaman memori itu tidak terbayar dan multiprocessing terlihat lebih cepat dari kenyataan. Dengan membaca satu nilai per halaman 4 KiB — identik untuk semua metode — batch benar-benar dibawa ke proses utama, sama seperti kalau nanti disalin ke GPU.

### 4.6 Pengukuran `data_wait` pada training

Ini angka kunci untuk menjawab "apakah unit komputasi menganggur menunggu data?".

```
epoch_start = now
wait_start  = epoch_start
iterator    = iter(loader)
selamanya:
    coba:
        images, labels = next(iterator)      # <-- di sini loop MENUNGGU data
    kecuali StopIteration:
        data_wait += now - wait_start
        keluar
    data_wait += now - wait_start            # tutup interval menunggu

    ... pindah ke device, forward, loss, backward, optimizer.step() ...

    wait_start = now                         # buka interval menunggu berikutnya

epoch_time   = now - epoch_start
compute_time = epoch_time - data_wait        # sisa = komputasi
wait_fraction = data_wait / epoch_time
```

Interpretasi:

- `wait_fraction` **tinggi** → pipeline data adalah bottleneck; menambah worker masih berpotensi membantu.
- `wait_fraction` **rendah** → komputasi model adalah bottleneck; menambah worker tidak akan mempercepat, hanya menambah kontensi CPU dan RAM.

Catatan: pada device CUDA, `synchronize()` dipanggil di batas epoch supaya `perf_counter` bermakna — panggilan CUDA bersifat asynchronous, jadi tanpa sinkronisasi Python bisa "selesai" padahal GPU masih bekerja.

### 4.7 `ResourceMonitor` — algoritma pencuplikan

Satu thread latar bangun setiap `interval_sec` dan mencatat satu cuplikan. Tiga hal yang perlu dipahami:

**(a) CPU sistem dari delta `cpu_times()`, bukan `cpu_percent()`.**

```
busy, total = f(psutil.cpu_times())
cpu_percent = 100 * (busy - busy_sebelumnya) / (total - total_sebelumnya)
```

Baseline disimpan **di objek monitor**, bukan di state global psutil. Dengan begitu nilainya benar dari thread mana pun cuplikan diambil, dan tidak terganggu pemanggilan psutil di tempat lain.

**(b) CPU pohon proses dari akumulasi detik CPU.**

```
untuk proses utama dan setiap proses anak:
    sekarang = user_time + system_time
    terpakai += sekarang - nilai_tercatat_sebelumnya
    nilai_tercatat[pid] = sekarang
core_sibuk = terpakai / dt_detik
```

Karena memakai akumulasi (bukan sampling instan), tidak ada CPU yang hilang di antara cuplikan. Worker yang dibuat setelah monitor mulai dihitung sejak lahir, sehingga **biaya spawn dan import-nya ikut terukur** — dan itu memang yang ingin kita lihat.

Daftar proses anak diperbarui paling cepat setiap `children_refresh_sec` (enumerasi proses di Windows itu mahal), dan proses helper seperti `nvidia-smi` difilter agar tidak salah dihitung sebagai worker.

**(c) Ringkasan berbobot durasi.**

```
rata-rata(key) = Σ (nilai_i * dt_i) / Σ dt_i
```

Interval penutup yang sangat pendek (beberapa milidetik) dikuantisasi oleh tick OS (± 15,6 ms di Windows) dan bisa terbaca 0 % atau beberapa "core". Interval seperti itu **dikeluarkan dari perhitungan nilai maksimum** supaya tidak menghasilkan puncak palsu.

### 4.8 Eksperimen kontrol GIL

```
untuk setiap task dalam { Python murni, SHA-256, decode JPEG, pipeline nyata }:
    ukur sequential                      -> baseline
    untuk setiap k dalam {2, 4}:
        ukur dengan k thread
        ukur dengan k proses
    speedup = sec_per_task_sequential / sec_per_task_mode
```

Biaya start-up pool diukur **terpisah** dari waktu task: pool dipanaskan dulu dengan task tidur singkat sehingga semua worker benar-benar hidup, lalu stopwatch task baru dimulai. Tanpa pemisahan ini, angka "waktu task" untuk proses akan tercampur biaya import PyTorch.

### 4.9 Deteksi kasus perlambatan

```
untuk setiap (profil, metode):
    urutkan baris berdasarkan jumlah worker
    untuk setiap pasangan berurutan (sebelumnya, sekarang):
        jika waktu_sekarang > waktu_sebelumnya * 1.02:
            catat sebagai kasus perlambatan
```

Toleransi 2 % dipakai supaya noise kecil tidak dihitung sebagai temuan. Tabel hasilnya adalah bukti langsung untuk **menolak** asumsi "semakin banyak worker semakin cepat".

### 4.10 Estimasi titik impas (break-even)

Model waktu total yang eksplisit dan sederhana:

```
T(n) = overhead_awal + n * waktu_epoch_steady
```

`overhead_awal` diperkirakan dari `(epoch_1 - epoch_steady) + waktu_membangun_loader`. Titik impas adalah `n` terkecil yang membuat `T_paralel(n) <= T_sequential(n)`:

```
n_impas = (overhead_paralel - overhead_sequential) / (epoch_seq_steady - epoch_par_steady)
```

Kalau penyebutnya ≤ 0, konfigurasi itu **tidak pernah** menguntungkan. Angka ini **ekstrapolasi dari dua nilai terukur**, bukan hasil menjalankan training lebih panjang, dan harus dilaporkan sebagai perkiraan.

---

## 5. Metrik dan rumus

| Metrik | Rumus / definisi | Cara membacanya |
| :--- | :--- | :--- |
| Total execution time | `run_setup + Σ waktu semua epoch` | Yang dirasakan pengguna, **termasuk** cold start |
| Waktu per epoch | wall-clock satu epoch | Untuk epoch 1 termasuk spawn worker |
| Epoch steady state | rata-rata epoch ke-2 dan seterusnya | Kecepatan **setelah** worker siap |
| Waktu data loading | Eksperimen A: waktu satu pass. Eksperimen B: `data_wait_sec` | A = biaya absolut, B = biaya yang **tidak** tertutupi overlap |
| Throughput | `jumlah_sampel / waktu` (gambar/detik) | Lebih mudah dibandingkan antar ukuran data |
| **Speedup** | `T_sequential / T_paralel` | 2,0x = dua kali lebih cepat |
| **Efficiency** | `Speedup / k` | 1,0 = skala linear sempurna; 0,5 = separuh tenaga tambahan terbuang |
| CPU usage | `avg_proc_cpu_cores` (core sibuk milik eksperimen) dan `avg_cpu_percent` (seluruh sistem) | Kolom "core" lebih informatif: 4,0 core berarti benar-benar 4 core penuh |
| RAM usage | `max_rss_gb` (pohon proses) dan `max_ram_gb` (sistem) | RSS naik linear terhadap jumlah proses |
| GPU usage | `avg_gpu_percent`, `max_vram_mb` | Se-perangkat, termasuk aplikasi lain |
| `data_wait_fraction` | `data_wait_sec / epoch_time_sec` | Porsi epoch saat komputasi menganggur menunggu data |

Speedup **selalu** dihitung terhadap baseline sequential pada **skenario, profil beban, dan mode storage yang sama**, memakai nilai rata-rata sebelum pembulatan. Membandingkan lintas profil (misal HEAVY paralel vs LIGHT sequential) tidak bermakna.

---

## 6. Kontrol keadilan eksperimen

Ini bagian yang membedakan pengukuran yang bisa dipercaya dari angka yang kebetulan. Setiap kontrol menutup satu kemungkinan penjelasan alternatif.

| Kontrol | Yang dicegah |
| :--- | :--- |
| Subset stratified deterministik | Perbedaan waktu karena data yang berbeda |
| `EpochSeededSampler` sama untuk semua metode | Perbedaan komposisi batch |
| `torch.set_num_threads` dikunci | Baseline sequential diam-diam multi-thread; thread pool meng-oversubscribe CPU secara tersembunyi |
| `initializer` thread pool set 1 thread intra-op | N thread × M thread OpenMP |
| Konsumen menyentuh 1 nilai per halaman 4 KiB | Biaya *page-in* shared memory tidak terbayar |
| Page cache dipanaskan lebih dulu | Konfigurasi pertama menanggung seluruh I/O dingin |
| Urutan konfigurasi diacak per blok pengulangan | Drift termal / beban latar selalu menghukum konfigurasi yang sama |
| Pengulangan 2–3x + simpangan baku | Kesimpulan diambil dari satu pengukuran yang kebetulan |
| `set_global_seed` sebelum model dibuat | Perbedaan waktu karena bobot awal berbeda |
| Evaluasi akurasi di **luar** region terukur | Waktu evaluasi mencemari waktu epoch |
| Loader evaluasi selalu sequential dan identik | Evaluasi ikut mempengaruhi perbandingan pipeline |
| Pemanasan device sebelum benchmark | Biaya sekali-pakai (autotune cuDNN, konteks CUDA, alokator) dibebankan ke konfigurasi pertama |
| `close_loader()` setelah setiap run | Worker persisten dari run sebelumnya mengganggu run berikutnya |
| Cuplikan monitor diambil sebelum stopwatch | Worker mendapat waktu persiapan gratis |
| Pembacaan GPU di-cache + helper difilter | `nvidia-smi` memperlambat pengukuran dan CPU-nya salah dibebankan |
| Cold start dilaporkan terpisah dari steady state | Kesimpulan "lebih cepat" yang sebenarnya hanya berlaku setelah pemanasan |

---

## 7. Cara membaca hasil

Setelah benchmark selesai, folder `results/` berisi:

| Berkas | Isi |
| :--- | :--- |
| `LAPORAN_HASIL.md` | **Mulai dari sini.** Laporan analisis lengkap dengan tabel, grafik, dan jawaban semua pertanyaan soal |
| `tabel_ringkasan.md` | Semua tabel, termasuk data per pengulangan |
| `spesifikasi_perangkat.md` | Blok spesifikasi dengan format yang diminta soal |
| `figures/*.png` | Grafik siap ditempel ke laporan / Canva |
| `eksperimen_a_*.csv` | Data Eksperimen A (mentah dan ringkasan) |
| `eksperimen_b_*.csv` | Data Eksperimen B (per epoch, per run, ringkasan) |
| `micro_*.csv` | Hasil micro-benchmark |
| `titik_impas.csv` | Estimasi break-even |
| `kasus_perlambatan_*.csv` | Kasus "menambah worker justru memperlambat" |
| `konfigurasi_terbaik.csv` | Konfigurasi tercepat per skenario |
| `timeseries_sumber_daya_*.csv` | Cuplikan monitor mentah (untuk grafik timeline) |
| `environment.json`, `experiment_config.json` | Lingkungan dan setelan run, untuk reproduksibilitas |
| `kegagalan.csv` | Konfigurasi yang gagal (kalau ada) |

### Angka mana untuk pertanyaan mana

| Pertanyaan soal | Lihat |
| :--- | :--- |
| Apakah multiprocessing selalu lebih cepat? | Kolom `Speedup` pada tabel Eksperimen A dan B; cari nilai < 1,00x |
| Apakah semakin banyak worker semakin cepat? | `kasus_perlambatan_*.csv` dan kolom `Efficiency` yang menurun |
| Mengapa terlalu banyak worker memperlambat? | Grafik `07_pemakaian_sumber_daya.png` (core CPU vs core tersedia, RSS) + `09_biaya_cold_start.png` |
| Apakah multithreading membantu? | Tabel Eksperimen A baris Multithreading + grafik `10_kontrol_gil.png` |
| Apa bottleneck utamanya? | `micro_sample_cost.csv`, latensi storage di `environment.json`, `data_wait_fraction` |
| Apakah GPU idle menunggu data? | Grafik `06_waktu_tunggu_data.png` (+ `08_utilisasi_gpu.png` kalau training di GPU) |
| Berapa worker terbaik? | `konfigurasi_terbaik.csv` dan `titik_impas.csv` |

### Grafik wajib untuk laporan

Soal meminta **minimal satu** grafik perbandingan. Yang paling tepat:

- `02_waktu_pipeline_vs_workers.png` → *Execution Time vs Number of Workers*
- `03_throughput_pipeline_vs_workers.png` → *Throughput vs Number of Workers*

Grafik `04_speedup_dan_efisiensi.png` sangat berguna untuk bagian analisis karena menunjukkan jarak antara hasil nyata dan skala linear ideal.

---

## 8. Keputusan desain dan alasannya

| Keputusan | Alasan |
| :--- | :--- |
| Tanpa torchvision | Hanya butuh paket yang sudah terpasang; biaya tiap tahap transform bisa diprofil satu per satu |
| Gambar dibaca dari JPEG di disk (bukan semuanya dimuat ke RAM) | Pipeline jadi realistis: ada I/O + decode. Keduanya melepas GIL, sehingga multithreading punya peluang nyata |
| Mode storage `ram` tersedia sebagai opsi | Untuk memisahkan pengaruh storage dari pengaruh CPU preprocessing. Efek sampingnya menarik: dataset RAM harus dipickle ke setiap worker spawn, sehingga cold start-nya lebih mahal |
| Dua profil LIGHT dan HEAVY | Supaya kesimpulan tidak bergantung pada satu titik beban kerja |
| Model kecil (`SmallCNN`) | Komputasi model yang singkat membuat efek pipeline data terlihat. `--model-width` bisa dinaikkan untuk menggeser bottleneck ke komputasi |
| `persistent_workers=True` | Memisahkan cold start (sekali) dari kecepatan steady state; ini juga praktik umum di training nyata |
| Worker 1, 2, 4, 8 | Mencakup rentang di bawah, sekitar, dan mendekati jumlah core; `--processes 1,2,4,8,16` bisa dipakai untuk mendemonstrasikan oversubscription lebih ekstrem |
| `ThreadedBatchLoader` ditulis sendiri | PyTorch tidak menyediakan loader berbasis thread; menulis sendiri memastikan perbandingannya setara (1 task = 1 batch, jendela prefetch, urutan sampler) |
| Klasifikasi error + saran | Satu konfigurasi gagal tidak menjatuhkan seluruh run, dan pesannya memberi langkah perbaikan konkret |
| Laporan digenerate dari DataFrame | Angka di narasi tidak mungkin tertinggal dari data; kalau benchmark dijalankan ulang di mesin lain, teks analisisnya ikut berubah |

---

## 9. Troubleshooting

**`AttributeError: Can't get attribute 'EuroSATDiskDataset' on <module '__main__'>`**
Worker spawn tidak bisa melihat objek yang didefinisikan di sel notebook. Pastikan dataset/transform diambil dari `os_parallel_utils.py`, lalu **Restart Kernel dan Run All**.

**Proses bercabang tanpa henti / benchmark mulai berulang sendiri**
Skrip dijalankan tanpa penjaga `if __name__ == "__main__":`. Jalankan lewat `python run_benchmark.py`, bukan dengan menyalin isinya ke skrip lain tanpa penjaga.

**`WinError 1455` (paging file terlalu kecil)**
Setiap worker proses memuat PyTorch sendiri. Kurangi jumlah proses (`--processes 1,2,4`), tutup aplikasi lain, atau perbesar paging file Windows.

**`DataLoader worker exited unexpectedly` / `BrokenProcessPool`**
Biasanya RAM/paging habis, atau ada objek yang tidak picklable. Kurangi worker; kalau memakai notebook, restart kernel. Traceback worker muncul di terminal server Jupyter, bukan di output sel.

**`CUDA out of memory`**
Kecilkan `--batch-size` atau `--model-width`.

**Hasil sangat berbeda antar pengulangan**
Tutup aplikasi berat, gunakan charger (bukan baterai), dan naikkan `--repeats-pipeline`. Selalu laporkan simpangan baku — kolomnya sudah ada di tabel.

**Waktu run pertama jauh lebih lambat**
Itu I/O dingin. Memang begitu; `prewarm_page_cache()` sudah menanganinya untuk benchmark utama, dan efeknya dilaporkan terpisah.

**Angka GPU nol padahal ada GPU**
PyTorch yang terpasang mungkin build CPU-only. Cek `results/spesifikasi_perangkat.md` baris `CUDA tersedia untuk PyTorch`. Lihat README untuk cara memasang build CUDA — kode tidak perlu diubah, device dipilih otomatis.

---

## 10. Bahan presentasi

Alur cerita yang mengalir, dengan satu grafik per poin:

1. **Pertanyaannya.** Apakah menambah thread/proses selalu mempercepat pipeline Deep Learning?
2. **Setup.** EuroSAT 10 kelas, SmallCNN, tiga metode, dua profil beban. Tunjukkan `00_contoh_dataset_eurosat.png` dan `01_profil_preprocessing.png`.
3. **Hasil pipeline murni.** `02_waktu_pipeline_vs_workers.png` — di sini paralelisasi terlihat paling jelas.
4. **Tapi jangan berhenti di situ.** `04_speedup_dan_efisiensi.png` — speedup naik, tetapi efficiency jatuh jauh dari garis ideal.
5. **Training nyata bercerita lain.** `05_waktu_training_vs_workers.png` — bandingkan panel atas (total, termasuk cold start) dan bawah (epoch steady). Ini inti temuannya.
6. **Kenapa?** `09_biaya_cold_start.png` (harga membuat worker) + `07_pemakaian_sumber_daya.png` (core dan RAM yang dibayar).
7. **Apakah karena GIL?** `10_kontrol_gil.png` — Python murni ≈ 1,0x, tugas yang melepas GIL jauh di atas 1,0x. Sekarang klaimnya punya bukti.
8. **Di mana bottleneck-nya?** `11_biaya_tahap_preprocessing.png` + angka latensi storage dingin vs hangat + `06_waktu_tunggu_data.png`.
9. **Kesimpulan.** Jumlah worker terbaik bergantung pada berat preprocessing, panjang training, dan jumlah core. Asumsi "semakin banyak semakin cepat" **ditolak** oleh data.

Tiga hal yang perlu dipahami setiap anggota kelompok:

- Mengapa thread bisa membantu di sini padahal ada GIL (jawab: I/O dan kode C melepas GIL).
- Mengapa multiprocessing bisa **kalah** meskipun pipeline-nya lebih cepat (jawab: cold start `spawn` + IPC, dan training terlalu pendek untuk menutupnya).
- Mengapa semua kelas harus berada di `os_parallel_utils.py` (jawab: `spawn` meng-import ulang modul dan mem-pickle objek; isi sel notebook tidak terlihat oleh interpreter baru).
