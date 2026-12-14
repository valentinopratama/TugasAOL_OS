# Penjelasan Kode

Dokumen ini membedah **tiga berkas Python** proyek ini baris demi bagian:

| Berkas | Baris | Peran |
| :--- | ---: | :--- |
| [`os_parallel_utils.py`](#bagian-2--os_parallel_utilspy) | 2.212 | **Lapisan primitif.** Dataset, transform, loader, monitor, model, kernel pengukuran |
| [`benchmark_runner.py`](#bagian-3--benchmark_runnerpy) | 2.479 | **Lapisan orkestrasi.** Sweep konfigurasi, agregasi, grafik, generator laporan |
| [`kalibrasi_biaya.py`](#bagian-4--kalibrasi_biayapy) | 52 | **Skrip kalibrasi sekali-pakai.** Mengukur biaya nyata agar ukuran preset realistis |

Sebagai pembanding, `run_benchmark.py` (CLI) hanya 185 baris — sengaja tipis, karena seluruh logikanya ada di dua modul di atas.

Dokumen pendamping:
- [`PENJELASAN_ALGORITMA.md`](PENJELASAN_ALGORITMA.md) — konsep OS dan algoritmanya (GIL, spawn, page cache, rumus speedup)
- [`README.md`](README.md) — cara menjalankan

> Perbedaan keduanya: `PENJELASAN_ALGORITMA.md` menjawab **"kenapa begitu"**, dokumen ini menjawab **"kode mana yang mengerjakannya"**.

---

## Daftar isi

1. [Arsitektur tiga lapis](#bagian-1--arsitektur-tiga-lapis)
2. [`os_parallel_utils.py`](#bagian-2--os_parallel_utilspy)
3. [`benchmark_runner.py`](#bagian-3--benchmark_runnerpy)
4. [`kalibrasi_biaya.py`](#bagian-4--kalibrasi_biayapy)
5. [Alur eksekusi lengkap](#bagian-5--alur-eksekusi-lengkap)
6. [Peta kode ke syarat tugas](#bagian-6--peta-kode-ke-syarat-tugas)

---

## Bagian 1 — Arsitektur tiga lapis

```
                      run_benchmark.py
                  (CLI + if __name__ == "__main__")
                              |
                              v
                     benchmark_runner.py
        ┌──────────────┬──────────────┬──────────────┬────────────┐
        │ sweep        │ agregasi     │ grafik       │ laporan    │
        │ A / B / C    │ + speedup    │ matplotlib   │ Markdown   │
        └──────────────┴──────────────┴──────────────┴────────────┘
                              |
                              v
                     os_parallel_utils.py
        ┌──────────┬──────────┬──────────┬──────────┬────────────┐
        │ dataset  │transform │ loader   │ monitor  │ model +    │
        │ EuroSAT  │ PIL      │ 3 varian │ CPU/RAM/ │ kernel     │
        │          │          │          │ GPU      │ pengukuran │
        └──────────┴──────────┴──────────┴──────────┴────────────┘
                              ^
                              | (di-import ULANG oleh setiap worker spawn)
                     ┌────────┴────────┐
                     │ worker proses 1 │ ... worker proses N
                     └─────────────────┘
```

### Kenapa dipisah jadi tiga berkas?

Ini bukan selera gaya, tetapi **konsekuensi teknis dari `spawn`** di Windows.

| Berkas | Boleh berisi | Tidak boleh berisi |
| :--- | :--- | :--- |
| `os_parallel_utils.py` | Kelas dan fungsi yang menyeberangi batas proses. Import-nya harus **murah dan bebas efek samping**, karena setiap worker meng-import-nya | Kode yang langsung mengeksekusi sesuatu saat import (memuat dataset, menyentuh GPU) |
| `benchmark_runner.py` | Orkestrasi, pandas, matplotlib — semuanya hanya berjalan di proses utama | — |
| `run_benchmark.py` | Parsing argumen + pemanggilan `run_all()` di dalam penjaga `if __name__ == "__main__"` | Kode eksekusi di level modul (akan dijalankan ulang oleh setiap worker) |

Kalau `EuroSATDiskDataset` didefinisikan di sel notebook atau di `run_benchmark.py`, worker baru tidak akan bisa menemukannya:

```
AttributeError: Can't get attribute 'EuroSATDiskDataset' on <module '__main__'>
```

Import berat (`pandas`, `matplotlib`) sengaja **lazy** di `os_parallel_utils.py` — `pandas` hanya di-import di dalam `load_eurosat_index()`, `matplotlib` hanya di dalam `_pyplot()`. Kalau di-import di level modul, setiap satu dari 8 worker akan membayar biaya import-nya.

---

## Bagian 2 — `os_parallel_utils.py`

Modul ini dibagi 13 bagian bernomor. Tabel di bawah adalah peta cepatnya; penjelasan detail menyusul.

| § | Judul | Isi utama |
| ---: | :--- | :--- |
| 1 | Konstanta | `EUROSAT_MEAN/STD`, `IMAGE_SIZE`, nama metode, nama profil, `config_label()` |
| 2 | Reproducibility | `set_global_seed`, `seed_worker`, `make_torch_generator`, `torch_intraop_threads` |
| 3 | Transform | `Compose`, `ToTensor`, `Normalize`, `RandomCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, `GaussianBlur`, `build_transform` |
| 4 | Dataset | `EuroSATIndex`, `load_eurosat_index`, `stratified_subset_indices`, `EuroSATDiskDataset`, `EuroSATMemoryDataset`, `preload_to_memory`, `WorkerIdentityDataset` |
| 5 | Sampler | `EpochSeededSampler` |
| 6 | Loader | `LoaderSettings`, `ThreadedBatchLoader`, `create_loader`, `close_loader`, `probe_worker_identity` |
| 7 | Monitoring | `GPUQuery`, `ResourceMonitor` |
| 8 | Model | `SmallCNN`, `resolve_device`, `warmup_device`, `evaluate_accuracy`, `synchronize` |
| 9 | Kernel Eksperimen A | `iterate_loader`, `run_loader_benchmark` |
| 10 | Kernel Eksperimen B | `TrainSettings`, `train_one_run` |
| 11 | Micro-benchmark | `measure_sample_cost`, `profile_transform_steps`, `prewarm_page_cache`, `measure_storage_latency`, 4 task kontrol GIL, `time_task_pool` |
| 12 | Info sistem | `cpu_model_name`, `collect_system_info`, `format_system_info_block` |
| 13 | Error | `classify_exception`, `format_exception_hint` |

---

### § 2 — Reproducibility dan kontrol thread

#### `torch_intraop_threads` — context manager yang paling mudah dilupakan

```python
with torch_intraop_threads(1):
    ...  # di dalam blok ini PyTorch pakai 1 thread intra-op
# di luar blok, nilai lama dipulihkan
```

**Masalah yang diselesaikan.** PyTorch bisa memecah **satu** operasi tensor (misal `normalize` element-wise) ke banyak thread OpenMP. Di mesin ini defaultnya **14 thread**. Akibatnya, tanpa kontrol:

- baseline "sequential" sebenarnya sudah **multi-thread** → bukan baseline yang jujur;
- `ThreadedBatchLoader` dengan 8 thread akan jadi 8 × 14 = **112 thread** di 20 core logis → oversubscription tersembunyi.

Worker `DataLoader` selalu dijalankan PyTorch dengan 1 thread intra-op. Jadi supaya setara, `_single_intraop_thread()` dipasang sebagai `initializer` thread pool, dan proses utama dikunci lewat context manager ini.

Nilai lama **selalu** dipulihkan di `__exit__`, jadi satu run tidak bisa membocorkan setelannya ke run berikutnya.

#### `seed_worker` — reproducibility di dalam worker

```python
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
```

PyTorch sudah menyeed RNG torch tiap worker dengan `base_seed + worker_id`. Fungsi ini menurunkan nilai yang sama ke `numpy` dan `random`. Penting karena **semua transform augmentasi kita memakai modul `random`** (`random.uniform`, `random.randint`). Tanpa ini, augmentasi di worker tidak reproducible.

---

### § 3 — Transform preprocessing (PIL, tanpa torchvision)

Setiap transform adalah **kelas top-level** dengan `__call__` dan `__repr__`. Tiga syarat desainnya:

1. **Picklable** — worker `spawn` menerima objek transform lewat pickling. Lambda dan closure tidak bisa dipickle, jadi tidak dipakai.
2. **Memakai `random` standar** — sudah diseed per worker oleh `seed_worker`.
3. **`__repr__` informatif** — dipakai `describe_transform()` untuk mencetak tahapan pipeline ke laporan secara otomatis.

#### `ToTensor` — ada satu detail yang mudah salah

```python
def __call__(self, image):
    array = np.array(image, dtype=np.uint8, copy=True)   # <- copy=True penting
    tensor = torch.from_numpy(array)
    return tensor.permute(2, 0, 1).to(torch.float32).div_(255.0)
```

`np.asarray(PIL_image)` mengembalikan array **read-only**. `torch.from_numpy()` atas array read-only memicu:

```
UserWarning: The given NumPy array is not writable, and PyTorch does not support
non-writable tensors. ... writing to this tensor will result in undefined behavior.
```

Ini bukan sekadar warning kosmetik: tahap `Normalize` berikutnya menulis **in-place** (`sub_`, `div_`). Dengan `copy=True` salinan itu writable, dan salinannya memang dibutuhkan — jadi tidak ada memori yang terbuang.

#### `ColorJitter` dan `_adjust_hue` — bagian paling mahal

```python
def _adjust_hue(image, hue_factor):
    hue, saturation, value = image.convert("HSV").split()
    hue_array = np.asarray(hue, dtype=np.int16)
    offset = int(round(hue_factor * 255.0))
    hue_array = ((hue_array + offset) % 256).astype(np.uint8)   # Hue melingkar
    hue = Image.fromarray(hue_array, mode="L")
    return Image.merge("HSV", (hue, saturation, value)).convert(original_mode)
```

Dua hal:

- **`% 256` bukan sekadar kerapian.** Hue itu melingkar (0 dan 255 bersebelahan). Kalau dipakai `np.uint8(offset)` langsung dengan `offset` negatif, NumPy 2.x melempar `OverflowError`. Konversi ke `int16` → modulo → kembali ke `uint8` aman untuk offset positif maupun negatif.
- **Urutan operasi ColorJitter dibuat TETAP** (brightness → contrast → saturation → hue), tidak diacak seperti torchvision. Alasannya: supaya biaya CPU per sampel bisa diprofil dan identik antar-metode. Hasil kalibrasi menunjukkan ColorJitter adalah tahap termahal (± 577 µs/sampel), didominasi konversi HSV di fungsi ini.

#### `build_transform` — dua profil beban kerja

```python
LIGHT : ToTensor -> Normalize
HEAVY : RandomCrop -> RandomHorizontalFlip -> RandomRotation
        -> ColorJitter -> GaussianBlur -> ToTensor -> Normalize
```

`RandomRotation` sengaja ditambahkan ke HEAVY (bukan bagian resep CIFAR standar) karena rotasi bilinear adalah salah satu operasi termahal di CPU, sehingga HEAVY benar-benar **CPU-bound** dan efek paralelisasi punya ruang untuk terlihat.

`build_eval_transform()` dipakai untuk data uji: **tanpa augmentasi acak**, karena evaluasi akurasi harus stabil antar-konfigurasi.

---

### § 4 — Dataset EuroSAT

#### `EuroSATIndex` + `load_eurosat_index` — memisahkan indeks dari data

```python
@dataclass
class EuroSATIndex:
    root: str                    # folder induk
    relative_paths: np.ndarray   # 'Forest/Forest_12.jpg'
    labels: np.ndarray           # int64
    class_names: tuple[str, ...]
```

`load_eurosat_index()` membaca `train.csv` / `validation.csv` / `test.csv` plus `label_map.json`. Fungsi ini **tidak membuka satu pun gambar**, jadi murah dipanggil dari mana saja. `pandas` di-import lazy di dalam fungsi agar worker `spawn` tidak perlu membayar import-nya.

#### Dua mode storage — dan trade-off yang muncul darinya

| | `EuroSATDiskDataset` (mode `disk`) | `EuroSATMemoryDataset` (mode `ram`) |
| :--- | :--- | :--- |
| Isi `__getitem__` | buka berkas → baca → decode JPEG → transform | `Image.fromarray` dari array uint8 → transform |
| Yang di-pickle ke worker | hanya array string path (**ringan**) | seluruh array `(N, 64, 64, 3)` uint8 (**berat**) |
| Melepas GIL? | Ya, pada I/O **dan** decode | Hanya pada transform |
| Realistis? | Ya — ini pipeline DL sesungguhnya | Mengisolasi biaya CPU dari biaya storage |

Konsekuensi yang menarik dan sengaja dipertahankan: mode `ram` membuat pipeline lebih cepat **tetapi cold start `spawn`-nya lebih mahal**, karena setiap worker menerima salinan sendiri array gambar melalui pickling. Perbandingan `--storage disk,ram` jadi demonstrasi konkret bahwa "lebih cepat" itu bergantung pada apa yang diukur.

```python
def __getitem__(self, index):
    with open(self.path_of(index), "rb") as handle:
        raw = handle.read()                   # (1) I/O    -> GIL dilepas
    image = Image.open(io.BytesIO(raw))
    image = image.convert("RGB")              # (2) decode -> GIL dilepas
    if self.transform is not None:
        image = self.transform(image)         # (3) preprocessing
    return image, int(self.labels[index])
```

Baca ke `bytes` dulu lalu `io.BytesIO`, bukan `Image.open(path)` langsung. Alasannya: memisahkan tahap I/O dari tahap decode secara eksplisit, dan memastikan handle berkas ditutup cepat (penting saat 8 proses membuka ribuan berkas).

`with_transform()` mengembalikan dataset baru dengan pipeline berbeda **tanpa menyalin data** — dipakai runner untuk berpindah profil LIGHT/HEAVY tanpa memuat ulang apa pun.

#### `stratified_subset_indices` — memastikan semua metode melihat data yang sama

```python
rng = np.random.default_rng(seed)             # generator lokal, bukan state global
per_class, remainder = divmod(num_samples, len(classes))
for position, cls in enumerate(classes):
    take = min(len(class_indices), per_class + (1 if position < remainder else 0))
    chosen.append(rng.choice(class_indices, size=take, replace=False))
return np.sort(np.concatenate(chosen))
```

Sifat yang dijamin: **deterministik terhadap seed** dan **seimbang antar-kelas**. `remainder` didistribusikan ke kelas-kelas pertama supaya total tepat `num_samples`. Hasil diurutkan agar pola akses disk konsisten.

#### `WorkerIdentityDataset` — dataset yang gunanya cuma untuk membuktikan sesuatu

```python
def __getitem__(self, index):
    time.sleep(self.delay_sec)                # melepas GIL -> kerja menyebar ke thread
    return torch.tensor([os.getpid(), threading.get_native_id(), index])
```

Setiap sampel melaporkan **siapa yang memprosesnya**. Dipakai `probe_worker_identity()` untuk menghasilkan tabel bukti di laporan:

| Metode | PID unik | Thread ID unik |
| :--- | ---: | ---: |
| Sequential (0) | 1 | 1 |
| Multithreading (2) | **1** | **2** |
| Multiprocessing (2) | **2** | 2 |

Ini mengubah pernyataan "thread berbagi proses, proses tidak" dari teori jadi pengukuran.

#### `prewarm_page_cache` — kontrol keadilan yang paling berdampak

Hasil kalibrasi (`kalibrasi_biaya.py`) menunjukkan selisihnya brutal:

```
baca 3000 berkas: dingin 31,48 s (10.494 µs/berkas)   hangat 0,40 s (135 µs/berkas)
```

**78× lebih lambat.** Tanpa pemanasan, konfigurasi yang kebetulan dijalankan pertama menanggung seluruh I/O dingin dan terlihat lambat **bukan karena metodenya**. Fungsi ini membaca semua berkas sekali (pakai thread, karena I/O melepas GIL) sebelum benchmark dimulai. Efek storage dingin lalu diukur terpisah oleh `measure_storage_latency()` memakai berkas dari split validation yang tidak dipakai benchmark — jadi benar-benar belum pernah masuk cache.

---

### § 5 — `EpochSeededSampler`

```python
def __iter__(self):
    generator = make_torch_generator(self.seed * 1_000_003 + self.epoch)
    return iter(torch.randperm(self.num_samples, generator=generator).tolist())
```

Urutan hanya fungsi dari `(seed, epoch)`. Karena **ketiga** loader memakai sampler yang sama, pada setiap epoch mereka mengunjungi sampel yang sama dalam urutan yang sama. Kalau tidak: komposisi batch berbeda → jumlah batch parsial berbeda → pola cache berbeda → perbandingan waktunya tidak valid.

`1_000_003` adalah bilangan prima, dipakai agar seed epoch-epoch berdekatan tidak berkorelasi. Sampler **selalu** berjalan di proses utama (juga saat `persistent_workers=True`), jadi tidak mungkin ada indeks yang terduplikasi antar-worker.

---

### § 6 — Tiga varian loader

#### `create_loader` — satu factory, tiga strategi

```python
sequential      -> DataLoader(num_workers=0)
threading       -> ThreadedBatchLoader(num_threads=N)
multiprocessing -> DataLoader(num_workers=N, persistent_workers=True,
                              worker_init_fn=seed_worker, ...)
```

Semua menerima `sampler` dan `LoaderSettings` yang sama. `LoaderSettings` adalah dataclass berisi setelan yang **harus identik** untuk ketiga metode (`batch_size`, `prefetch_factor`, `pin_memory`, `drop_last`) — dikumpulkan di satu tempat supaya tidak mungkin tanpa sengaja berbeda antar-metode.

#### `ThreadedBatchLoader` — inti implementasi multithreading

PyTorch **tidak** menyediakan loader berbasis thread, jadi ditulis sendiri. Dirancang agar satu-satunya perbedaan terhadap varian multiprocessing adalah **thread vs proses**.

```python
def __iter__(self):
    executor = ThreadPoolExecutor(max_workers=self.num_threads,
                                  initializer=_single_intraop_thread)
    pending = deque()
    batch_source = self._batch_indices()

    # isi jendela awal: num_threads * prefetch_factor batch
    for indices in itertools.islice(batch_source, self.max_in_flight):
        pending.append(executor.submit(self._load_batch, indices))

    while pending:
        batch = pending.popleft().result()        # tunggu batch TERDEPAN (FIFO)
        next_indices = next(batch_source, None)
        if next_indices is not None:
            pending.append(executor.submit(self._load_batch, next_indices))
        yield batch
    # finally: cancel sisa future + executor.shutdown(cancel_futures=True)
```

Empat keputusan dan konsekuensinya:

| Keputusan | Kalau dilakukan sebaliknya |
| :--- | :--- |
| 1 task = 1 batch penuh (`_load_batch` mengerjakan `batch_size` sampel + `collate`) | Task per-sampel → overhead scheduling jauh lebih besar, tidak setara dengan worker `DataLoader` |
| Jendela dibatasi `num_threads * prefetch_factor` | Submit seluruh epoch sekaligus → ribuan batch tertahan di memori |
| `popleft()` FIFO, bukan `as_completed()` | Batch keluar tidak berurutan → **label tidak cocok dengan gambar** |
| `initializer=_single_intraop_thread` | N thread × 14 thread OpenMP → oversubscription tersembunyi |

Blok `finally` membatalkan future yang tersisa dan memanggil `shutdown(cancel_futures=True)`. Ini penting untuk fase pemanasan Eksperimen A yang **berhenti di tengah** setelah 8 batch — tanpa pembersihan, thread-thread itu masih bekerja dan mengganggu pengukuran berikutnya.

#### `close_loader` — mematikan worker persisten

```python
iterator = getattr(loader, "_iterator", None)
if iterator is not None and hasattr(iterator, "_shutdown_workers"):
    iterator._shutdown_workers()
    loader._iterator = None
```

Memakai atribut internal PyTorch (`_iterator`, `_shutdown_workers`) karena API publik tidak menyediakan cara menutup worker persisten secara eksplisit. Dibungkus `try/except` agar aman kalau worker sudah mati. Dipanggil di blok `finally` setiap run — tanpa ini, 8 proses worker dari run sebelumnya masih hidup dan memakan CPU saat run berikutnya diukur.

---

### § 7 — Monitoring

#### `GPUQuery` — tiga backend dan satu masalah yang tidak terduga

Urutan backend: `nvml` (paket `nvidia-ml-py`, murah) → `nvidia-smi` (subprocess, mahal) → `none` (NaN). **Tidak pernah melempar exception** — driver yang tidak ada cukup menghasilkan NaN sehingga eksperimen tetap jalan.

Masalah yang muncul saat pengujian pertama: di mesin ini `nvidia-ml-py` tidak terpasang, jadi backend-nya `nvidia-smi`. Setiap pembacaan berarti **membuat proses baru** (puluhan milidetik). Dua efek buruknya:

1. **Waktu gratis bagi worker.** Cuplikan monitor di batas region pengukuran memblokir thread utama selama `nvidia-smi` jalan — dan selama itu worker terus menyiapkan batch. Hasilnya, multiprocessing pernah terbaca **0,01 s untuk 512 gambar (61.000 img/s)**, jelas mustahil.
2. **CPU salah dibebankan.** `nvidia-smi` adalah **proses anak** dari proses kita, jadi `psutil.children(recursive=True)` menghitungnya sebagai worker eksperimen.

Tiga perbaikan yang dipasang:

```python
# (1) cache hasil minimal 1 detik
if now - self._cached_at < self.min_interval_sec:
    return self._cached

# (2) NVML tidak perlu cache karena murah
if self._init_nvml():
    self.min_interval_sec = 0.0

# (3) proses helper difilter dari pohon proses
HELPER_PROCESS_NAMES = ("nvidia-smi", "nvidia-smi.exe", "conhost", "conhost.exe")
```

Ditambah `sample_now(include_gpu=False)` untuk cuplikan batas (lihat di bawah).

#### `ResourceMonitor` — tiga hal yang bikin angkanya bisa dipercaya

**(a) CPU sistem dari delta `cpu_times()`, bukan `cpu_percent()`.**

```python
def _system_cpu_percent(self):
    busy, total = _cpu_busy_and_total(psutil.cpu_times())
    previous, self._cpu_prev = self._cpu_prev, (busy, total)
    return 100.0 * (busy - previous[0]) / (total - previous[1])
```

Baseline disimpan **di objek monitor**, bukan di state global psutil. `psutil.cpu_percent()` menyimpan state global, jadi kalau ada kode lain memanggilnya, nilai kita jadi salah. Dengan baseline sendiri, hasilnya benar dari thread mana pun cuplikan diambil.

**(b) CPU pohon proses dari akumulasi detik CPU, bukan sampling instan.**

```python
for pid, child in self._children.items():
    current = self._cpu_seconds_of(child)          # user + system
    cpu_seconds_used += current - self._cpu_seconds.get(pid, current)
    self._cpu_seconds[pid] = current
cores = cpu_seconds_used / dt_sec
```

Karena memakai akumulasi, **tidak ada CPU yang hilang** di antara cuplikan. Worker yang lahir setelah monitor mulai:

```python
created_after_start = child.create_time() >= self._wall_t0 - 0.05
self._cpu_seconds[pid] = 0.0 if created_after_start else self._cpu_seconds_of(child)
```

diinisialisasi dari 0, sehingga **biaya spawn dan import PyTorch-nya ikut terukur**. Itu memang yang ingin kita lihat. Satuannya "core sibuk": nilai 4,0 berarti benar-benar 4 core penuh, jauh lebih informatif daripada persen.

Daftar anak diperbarui paling cepat setiap `children_refresh_sec` (1 s) karena enumerasi proses di Windows adalah bagian yang mahal.

**(c) Ringkasan berbobot durasi, dengan penjagaan nilai maksimum.**

```python
def weighted_mean(key):
    return sum(v * w for v, w in pairs) / sum(w for _, w in pairs)   # w = dt_sec

long_enough = [s for s in samples if s["dt_sec"] >= 0.2 * self.interval_sec]
def maximum(key):
    return max(s[key] for s in long_enough)
```

Interval penutup yang sangat pendek (beberapa ms) dikuantisasi oleh tick OS (± 15,6 ms di Windows) dan bisa terbaca 0 % atau "beberapa core". Interval seperti itu dikeluarkan dari perhitungan maksimum supaya tidak menghasilkan puncak palsu.

**`sample_now(include_gpu=False)`** — parameter ini ada khusus untuk cuplikan **batas** yang diambil dari thread utama tepat sebelum/sesudah region terukur. Lihat § 9 untuk urutan pemakaiannya.

Seluruh `sample_now()` dibungkus `try/except` yang hanya menaikkan counter `self.errors`: **monitoring tidak boleh menjatuhkan eksperimen**.

---

### § 8 — Model dan device

`SmallCNN`: 3 × (Conv-BN-ReLU-MaxPool) → `AdaptiveAvgPool2d(1)` → `Linear`. Resolusi 64 → 32 → 16 → 8. Kanal `width, 2*width, 4*width`. Dengan `width=32`: **94.762 parameter**.

Sengaja kecil supaya komputasi model tidak menutupi efek pipeline data. `--model-width 64` bisa dipakai untuk menggeser bottleneck ke sisi komputasi sebagai eksperimen tambahan.

#### `warmup_device` — menghindari biaya sekali-pakai jatuh ke konfigurasi pertama

```python
for batch_size in sorted({batch penuh, batch terakhir (parsial), batch evaluasi}):
    ... 5 step training pada data acak ...
```

Alasannya: dengan `cudnn.benchmark=True`, cuDNN mengautotune kernel **per bentuk input**, dan konteks CUDA diinisialisasi lazy. Di CPU pun ini menghangatkan alokator memori. Dipanaskan dengan **semua** bentuk batch yang akan dipakai, termasuk batch terakhir yang parsial — kalau tidak, konfigurasi yang dijalankan pertama membayar biaya autotune untuk semua yang lain.

#### `synchronize` — kalau nanti pakai GPU

```python
if torch.device(device).type == "cuda":
    torch.cuda.synchronize(device)
```

Panggilan CUDA bersifat **asynchronous**. Tanpa sinkronisasi di batas epoch, `perf_counter` akan melaporkan waktu ketika Python selesai mengantre kernel, bukan ketika GPU selesai mengerjakannya. Di CPU fungsi ini no-op.

---

### § 9 — Kernel Eksperimen A

#### `iterate_loader` — dan satu baris yang tampak tidak berguna

```python
touched += float(images.reshape(-1)[::1024].sum())   # 1 float32 per halaman 4 KiB
```

Ini **bukan** kode sisa. Batch dari worker multiprocessing datang melalui **shared memory**. Kalau proses utama tidak pernah benar-benar menyentuh isinya, biaya *page-in* halaman memori itu tidak terbayar dan multiprocessing terlihat lebih cepat dari kenyataan. Dengan membaca satu nilai per halaman 4 KiB — **identik untuk semua metode** — batch benar-benar dibawa masuk, sama seperti kalau nanti disalin ke GPU.

Empat waktu yang dikembalikan dan bedanya:

| Field | Arti |
| :--- | :--- |
| `iter_sec` | membuat/mereset iterator (untuk DataLoader persisten: menunggu sisa pekerjaan pass sebelumnya) |
| `first_batch_sec` | sampai batch **pertama** tiba → untuk multiprocessing mencakup **spawn + import + pickling** |
| `consume_sec` | sampai batch terakhir diterima |
| `elapsed_sec` | semuanya, termasuk pembersihan |

#### `run_loader_benchmark` — dua fase, dan urutan yang tidak boleh dibalik

```python
# FASE 0: konstruksi + pemanasan (cold start)
construct_start = time.perf_counter()
loader = create_loader(...)
construct_sec = time.perf_counter() - construct_start
sampler.set_epoch(0)
cold = iterate_loader(loader, max_batches=warmup_batches)   # 8 batch lalu berhenti

# FASE 1: steady state
sampler.set_epoch(1)
persistent = getattr(loader, "_iterator", None) is not None
with monitor:
    reset_start = time.perf_counter()
    source = iter(loader) if persistent else loader   # menguras sisa fase 0
    monitor.sample_now(include_gpu=False)             # (1) cuplikan DULU
    reset_end = time.perf_counter()                   # (2) BARU stopwatch mulai
    steady = iterate_loader(source)
    window_end = monitor.sample_now(include_gpu=False)
resources = monitor.summarize(start=reset_end, end=window_end)
```

**Urutan (1) sebelum (2) adalah inti perbaikan bug yang ditemukan saat pengujian.** Kalau dibalik — stopwatch dulu, cuplikan kemudian — maka waktu yang dipakai monitor (psutil, dan dulu juga `nvidia-smi`) menjadi **waktu persiapan gratis** bagi worker. Di run pengujian pertama itu menghasilkan angka mustahil 61.000 img/s.

Dua fase ini yang memungkinkan laporan menjawab pertanyaan yang benar: *"pipeline-nya memang lebih cepat, tapi apakah total waktunya juga lebih cepat?"* — `startup_sec` menjawab bagian pertama, `total_time_sec` menjawab bagian kedua.

`steady_reset_sec` melaporkan waktu pengurasan sisa pemanasan secara terpisah, agar tidak tercampur ke waktu steady state.

`labels_ok` memverifikasi `sum(label)` dan jumlah sampel sama dengan yang diharapkan — **cek kebenaran, bukan cuma kecepatan**. Loader yang cepat tapi melewatkan sampel tidak berguna.

---

### § 10 — Kernel Eksperimen B

#### `train_one_run` — pengukuran `data_wait` dan kenapa ditulis dengan `while True`

```python
wait_start = epoch_start
batch_iterator = iter(loader)          # bisa memulai proses worker
monitor.refresh_children()             # hitung worker baru dari cuplikan berikutnya
while True:
    try:
        images, labels = next(batch_iterator)
    except StopIteration:
        data_wait_sec += time.perf_counter() - wait_start
        break
    data_wait_sec += time.perf_counter() - wait_start     # tutup interval menunggu

    ... to(device), forward, loss, backward, optimizer.step() ...

    wait_start = time.perf_counter()                      # buka interval berikutnya
```

Loop `for` biasa tidak cukup: kita perlu menutup stopwatch **tepat di sekitar `next()`**, karena di situlah loop training benar-benar memblokir menunggu batch. `StopIteration` ditangkap manual supaya waktu menunggu batch terakhir (yang tidak pernah datang) juga terhitung.

Hasilnya `data_wait_fraction`, angka kunci untuk menjawab *"apakah unit komputasi menganggur menunggu data?"*:

- **tinggi** → pipeline data adalah bottleneck, menambah worker masih berpotensi membantu;
- **rendah** → komputasi model adalah bottleneck, menambah worker hanya menambah kontensi.

#### Akumulasi metrik tanpa sinkronisasi per step

```python
loss_sum += loss.detach() * batch_size        # tetap di device
correct += (logits.argmax(dim=1) == labels).sum()
```

`loss_sum` dan `correct` adalah **tensor di device**, bukan float Python. Kalau dipakai `.item()` setiap batch, itu memaksa sinkronisasi CPU-GPU setiap step dan **mengubah apa yang diukur**. Konversi ke Python hanya dilakukan sekali di akhir epoch.

#### `run_setup_sec` — dan mengapa cold start tidak ada di situ

```python
run_start = time.perf_counter()
loader = create_loader(...)
run_setup_sec = time.perf_counter() - run_start
```

Field ini hanya mencakup waktu **membangun objek** loader. Worker proses baru dibuat saat `iter(loader)` dipanggil **di dalam epoch**, jadi biaya spawn masuk ke `epoch_time_sec` epoch pertama. Itulah sebabnya epoch 1 multiprocessing jauh lebih lambat daripada epoch berikutnya — dan itu memang cerita yang ingin ditampilkan laporan.

Rumus total waktu di runner konsisten dengan ini: `total = run_setup_sec + Σ epoch_time_sec`. Evaluasi akurasi terjadi **di luar** region terukur, jadi tidak mencemari waktu epoch.

#### Blok `finally` yang panjang

```python
finally:
    monitor.stop()
    for name in ("close", "_shutdown_workers"):      # thread DAN proses
        closer = getattr(batch_iterator, name, None)
        if callable(closer): closer()
    close_loader(loader)
    del model, optimizer
    if device.type == "cuda": torch.cuda.empty_cache()
    thread_control.__exit__(None, None, None)
```

Kalau satu run gagal di tengah (misal OOM), semua ini tetap dibersihkan. Tanpa itu, worker yatim dari run yang gagal akan memakan CPU saat run berikutnya diukur — dan penyebabnya akan sangat sulit dilacak.

---

### § 11 — Micro-benchmark: empat task kontrol GIL

Ini bagian yang mengubah *"kelihatannya karena GIL"* menjadi bukti.

| Task | Sifat | Hasil terukur (2 thread) | Hasil terukur (2 proses) |
| :--- | :--- | ---: | ---: |
| `python_cpu_task` | loop Python murni, **memegang GIL** | **1,08×** | 0,98× |
| `hash_cpu_task` | SHA-256, `hashlib` **melepas GIL** | **2,94×** | 2,83× |
| `jpeg_decode_task` | decode JPEG 64×64 dari memori | 1,23× | 1,14× |
| `pipeline_sample_task` | **pekerjaan pipeline nyata** (baca + decode + augmentasi) | **1,90×** | 2,44× |

Baris pertama dan kedua adalah kontrol tekstual: beban CPU sama beratnya, bedanya cuma apakah GIL dilepas. Baris keempat adalah yang paling relevan untuk menjelaskan hasil Eksperimen A dan B.

`pipeline_sample_task` ditambahkan **setelah** hasil awal menunjukkan `jpeg_decode_task` hanya 1,2×. Penyebabnya: pada gambar kecil 64×64, porsi bytecode Python (`Image.open`, parsing header) relatif besar dibanding bagian C yang melepas GIL. Task "decode saja" karena itu menyesatkan. Task pipeline nyata menyertakan I/O berkas dan filter Pillow, dan angkanya (1,90×) cocok dengan speedup threading yang benar-benar terukur di Eksperimen A.

#### Pola "dataset di variabel modul" untuk task pool

```python
_PIPELINE_DATASET: Optional[Dataset] = None

def prepare_pipeline_dataset(root, relative_paths, labels, workload):
    global _PIPELINE_DATASET
    _PIPELINE_DATASET = EuroSATDiskDataset(root, relative_paths, labels,
                                           build_transform(workload))
```

Kenapa lewat variabel modul, bukan argumen? Karena task dijalankan di worker `spawn`, dan mengirim dataset sebagai argumen berarti **mem-pickle-nya untuk setiap task**, bukan sekali per worker. Dengan pola `initializer` + variabel modul, setiap worker menyiapkannya sendiri **sekali** saat lahir. Runner menyediakan `_pipeline_pool_initializer` dan `_decode_pool_initializer` sebagai fungsi top-level agar picklable.

#### `time_task_pool` — memisahkan startup dari waktu task

```python
with executor_cls(max_workers=workers, **kwargs) as executor:
    list(executor.map(_sleep_task, [0.2] * workers))     # paksa semua worker hidup
    startup_sec = max(elapsed - 0.2, 0.0)                # kurangi sleep-nya sendiri
    task_start = time.perf_counter()
    list(executor.map(task, task_args))                  # baru ukur task
    task_sec = time.perf_counter() - task_start
```

Pool dipanaskan dengan task tidur singkat supaya semua worker benar-benar sudah lahir sebelum stopwatch task dimulai. Tanpa ini, "waktu task" untuk mode `processes` akan tercampur biaya import PyTorch (± 2 s per worker) dan perbandingan GIL-nya jadi tidak bermakna.

#### `measure_storage_latency` — mengukur cold cache secara jujur

Cold cache tidak bisa dibuat ulang tanpa hak admin (perlu mengosongkan page cache OS). Solusinya: probe memakai **300 berkas dari split validation** yang tidak dipakai benchmark sama sekali, jadi pada sesi itu benar-benar belum pernah dibuka. Pass pertama = dingin, pass kedua atas berkas yang sama = hangat.

### § 12–13 — Info sistem dan klasifikasi error

`collect_system_info()` mengumpulkan field yang **persis** diminta soal, dan `format_system_info_block()` mencetaknya dalam format blok yang bisa langsung disalin ke laporan. Nama CPU dibaca dari registry Windows (`ProcessorNameString`) karena `platform.processor()` hanya memberi string seperti `Intel64 Family 6 Model 183`; ada fallback untuk macOS (`sysctl`) dan Linux (`/proc/cpuinfo`).

`classify_exception()` memetakan exception ke `(kategori, saran)`:

| Kategori | Pemicu | Saran yang diberikan |
| :--- | :--- | :--- |
| `cuda_oom` | `torch.cuda.OutOfMemoryError` | kecilkan batch size / model width |
| `windows_paging_file` | `WinError 1455` | kurangi jumlah proses, perbesar paging file |
| `host_oom` | `MemoryError` | kurangi worker / batch / sampel |
| `multiprocessing` | `BrokenProcessPool`, `can't pickle`, `worker exited` | 4 langkah perbaikan konkret, termasuk soal penjaga `__main__` |
| `dataset` | `FileNotFoundError` | periksa `DATASET_ROOT` dan isi folder |

Runner menangkap exception per konfigurasi, mencatat kategorinya, lalu **melanjutkan** ke konfigurasi berikutnya. Satu konfigurasi gagal tidak menghanguskan run 30 menit.

---

## Bagian 3 — `benchmark_runner.py`

Sepuluh bagian bernomor.

| § | Judul | Fungsi utama |
| ---: | :--- | :--- |
| 1 | Konfigurasi | `ExperimentConfig`, `preset_config`, `build_configurations`, `loader_settings_for` |
| 2 | Persiapan data | `DataBundle`, `prepare_data`, `make_train_dataset` |
| 3 | Eksperimen A | `run_experiment_a` |
| 4 | Eksperimen B | `run_experiment_b` |
| 5 | Eksperimen C | `run_micro_experiments` + 2 initializer pool |
| 6 | Agregasi | `summarize_pipeline`, `summarize_training_runs`, `summarize_training`, `estimate_break_even_epochs`, `find_best_configurations`, `detect_slowdowns` |
| 7 | Grafik | 11 fungsi `plot_*` + `make_all_figures` |
| 8 | Tabel & analisis | `markdown_table`, 3 fungsi tabel, `build_analysis`, `build_conclusion` |
| 9 | Penulisan berkas | `write_device_spec`, `write_summary_tables`, `write_report` |
| 10 | Orkestrasi | `run_all`, `load_results` |

---

### § 1 — `ExperimentConfig` dan preset

Satu dataclass berisi **semua** knob: ukuran data, epoch, daftar thread/proses, profil beban, mode storage, jumlah pengulangan, setelan loader, device, bagian mana yang dijalankan. Disimpan ke `results/experiment_config.json` sehingga setiap laporan bisa dikaitkan ke setelan yang menghasilkannya.

```python
_PRESETS = {
    "smoke": dict(train_samples=512,  test_samples=256,  epochs=1, ...),   # 1-3 menit
    "quick": dict(train_samples=6000, test_samples=1500, epochs=2, ...),   # 20-35 menit
    "full":  dict(train_samples=None, test_samples=None, epochs=3, ...),   # 2-4 jam
}
```

**Angka 6000 pada preset `quick` bukan angka bulat sembarangan.** 6000 gambar / batch 128 = **47 batch**, sedangkan jendela prefetch maksimum adalah 8 worker × `prefetch_factor` 2 = **16 batch**. Jumlah batch dibuat jauh lebih besar dari jendela prefetch supaya fase ramp-up tidak mendominasi pengukuran steady state. Ini pelajaran langsung dari run `smoke`, di mana 1280 gambar = 10 batch membuat hasil Eksperimen A tidak stabil.

`build_configurations()` menghasilkan daftar `(method, workers)` yang **selalu diawali** `(sequential, 0)` — baseline harus ada, karena semua speedup dihitung relatif terhadapnya.

---

### § 2 — `prepare_data` dan `DataBundle`

Dibuat **sekali** lalu dipakai ulang oleh semua konfigurasi. Yang disiapkan:

| Isi `DataBundle` | Untuk apa |
| :--- | :--- |
| `train_disk_raw` | dataset train **tanpa transform**; `with_transform()` dipakai untuk berpindah profil tanpa memuat ulang |
| `test_loader` | loader evaluasi, **selalu sequential dan identik** untuk semua konfigurasi |
| `cold_probe` | 300 berkas dari split validation, belum pernah dibuka → untuk `measure_storage_latency` |
| `memory_datasets` | hasil `preload_to_memory()`, hanya kalau mode `ram` diminta |
| `prewarm` | statistik pemanasan page cache |
| `dataset_info` | metadata untuk laporan (distribusi kelas, ukuran, tahapan transform) |

Loader evaluasi sengaja dibuat sequential: kalau evaluasi juga ikut diparalelkan sesuai konfigurasi yang diuji, ia akan ikut mempengaruhi perbandingan pipeline training.

---

### § 3 & 4 — Sweep Eksperimen A dan B

Keduanya berpola sama: bangun **rencana**, acak per blok, jalankan, tangkap error per konfigurasi.

```python
plan = []
for repeat in range(1, repeats + 1):
    block = [(repeat, storage, workload, method, workers) for ... ]
    if config.randomize_order:
        random.Random(config.seed * 31 + repeat).shuffle(block)   # acak DI DALAM blok
    plan.extend(block)
```

**Pengacakan di dalam blok, bukan global.** Setiap blok berisi tepat satu instance dari setiap konfigurasi. Kalau diacak global, bisa saja semua pengulangan `Multiprocessing (8)` jatuh di akhir run ketika laptop sudah panas dan clock CPU diturunkan — dan konfigurasi itu akan terlihat buruk karena alasan yang salah. Dengan pengacakan per blok, setiap konfigurasi tersebar merata sepanjang durasi run.

Seed pengacakan `seed * 31 + repeat` (A) dan `seed * 97 + repeat` (B) memakai pengali prima berbeda supaya urutan A dan B tidak berkorelasi.

Penanganan error:

```python
except BaseException as exc:
    category, hint = U.classify_exception(exc)
    rows.append({..., "status": "gagal", "error": f"{category}: ..."})
    print(f"      saran: {hint}")
    U.free_cuda_memory()
```

`BaseException` (bukan `Exception`) supaya `KeyboardInterrupt` juga tercatat rapi. Baris gagal tetap masuk DataFrame dengan `status="gagal"`, lalu difilter di tahap agregasi dan dilaporkan di `kegagalan.csv`.

Eksperimen B menyimpan **satu baris per epoch**, bukan per run. Agregasi menjadi per-run dikerjakan terpisah di § 6 — dengan begitu data mentah per epoch tetap tersedia untuk analisis lanjutan.

`save_timeseries` hanya menyimpan cuplikan monitor untuk `repeat == 1`. Kalau semua pengulangan disimpan, CSV-nya menggelembung tanpa memberi informasi tambahan untuk grafik timeline.

---

### § 6 — Agregasi

#### Rumus yang dipakai, konsisten di seluruh laporan

```
Speedup(k)    = T_sequential / T_paralel(k)
Efficiency(k) = Speedup(k) / k
```

Speedup **selalu** dihitung terhadap baseline sequential pada **skenario, profil beban, dan mode storage yang sama**, memakai nilai rata-rata **sebelum** pembulatan:

```python
for (storage_mode, workload), block in summary.groupby(["storage_mode", "workload"]):
    baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
    base_time = float(baseline["total_time_sec_mean"].iloc[0])
    mask = (summary["storage_mode"] == storage_mode) & (summary["workload"] == workload)
    summary.loc[mask, "speedup"] = base_time / summary.loc[mask, "total_time_sec_mean"]
    summary.loc[mask, "efficiency"] = summary.loc[mask, "speedup"] / summary.loc[mask, "workers"].clip(lower=1)
```

`.clip(lower=1)` menangani baris sequential yang `workers=0` (pembagian nol).

#### `summarize_training_runs` — dua definisi waktu, dan mengapa keduanya wajib

```python
total_time     = run_setup_sec + Σ epoch_time_sec        # termasuk cold start
first_epoch    = epoch_time_sec epoch ke-1               # menanggung spawn worker
steady_epoch   = mean(epoch_time_sec untuk epoch >= 2)   # setelah worker siap
```

Kalau hanya `steady_epoch` yang dilaporkan, kesimpulannya jadi *"multiprocessing 4× lebih cepat"* — padahal total waktunya bisa lebih lambat. Kalau hanya `total_time`, kesimpulannya jadi *"multiprocessing tidak berguna"* — padahal pipeline-nya memang lebih cepat dan akan menguntungkan pada training panjang. **Dua-duanya harus ada** agar laporan tidak menyesatkan.

Fallback `steady = block if max_epoch < 2 else block[epoch >= 2]` menangani preset `smoke` yang hanya 1 epoch.

#### `estimate_break_even_epochs` — model eksplisit

```
T(n) = overhead_awal + n * waktu_epoch_steady
overhead_awal ≈ run_setup_sec + max(first_epoch - steady_epoch, 0)

n_impas = (overhead_paralel - overhead_sequential) / (epoch_seq_steady - epoch_par_steady)
```

Tiga kasus khusus ditangani eksplisit:

| Kondisi | Hasil |
| :--- | :--- |
| `gain_per_epoch <= 0` | `inf` → dicetak sebagai "tak tercapai" (tidak pernah menguntungkan) |
| `extra_overhead <= 0` | `1.0` → untung sejak epoch pertama |
| lainnya | rasio |

Ini **ekstrapolasi dari dua angka terukur**, bukan hasil menjalankan training lebih panjang, dan laporan menyatakannya sebagai perkiraan.

#### `detect_slowdowns` — bukti untuk menolak asumsi

```python
if row[time_column] > previous[time_column] * (1 + tolerance):     # tolerance = 0.02
    catat kasus perlambatan
```

Toleransi 2 % supaya noise pengukuran tidak dihitung sebagai temuan. Tabel hasilnya adalah bukti langsung untuk menolak asumsi *"semakin banyak worker semakin cepat"*.

---

### § 7 — Grafik

`_pyplot()` meng-import `matplotlib.pyplot` secara **lazy** agar `import benchmark_runner` tetap murah.

#### `_plot_metric_vs_workers` — helper yang dipakai hampir semua grafik

```python
for method in (THREADING, MULTIPROCESSING):
    axis.errorbar(part["workers"], part[value_column], yerr=part[error_column], ...)
if baseline_as_line:
    axis.axhline(nilai_sequential, linestyle=":", label=f"Sequential = {nilai:.2f}")
```

Sequential digambar sebagai **garis horizontal putus-putus**, bukan titik, karena "jumlah worker" tidak berlaku untuknya (`workers=0`). Kalau dipaksa jadi titik di x=0 dengan sumbu log basis 2, plotnya rusak.

`errorbar` dengan `yerr` dari kolom `_std` memastikan variasi antar-pengulangan **terlihat** di grafik, bukan disembunyikan di balik rata-rata.

Sumbu x `log basis 2` dengan `ScalarFormatter` — karena jumlah worker 1, 2, 4, 8 adalah pangkat dua, skala log membuat jaraknya rata; `ScalarFormatter` mengubah label dari `2^3` menjadi `8`.

#### `make_all_figures` — grafik gagal tidak boleh menjatuhkan run

```python
def attempt(name, function, *args):
    try:
        path = function(*args)
        if path: figures[name] = path
    except BaseException as exc:
        print(f"    grafik {name} gagal: {type(exc).__name__}: {exc}")
```

Benchmark 30 menit tidak boleh hangus karena satu grafik error. Fungsi plot juga mengembalikan `None` kalau datanya tidak ada (misal `plot_gpu_usage` saat semua kolom GPU NaN), dan grafiknya dilewati tanpa keluhan.

Dua grafik yang langsung menjawab permintaan soal:

- `plot_pipeline_time` → **Execution Time vs Number of Workers**
- `plot_pipeline_throughput` → **Throughput vs Number of Workers**

---

### § 8 — Tabel dan analisis otomatis

#### `markdown_table` — kenapa tidak `df.to_markdown()`

`pandas.to_markdown()` membutuhkan paket `tabulate` yang tidak terpasang. Daripada menambah dependensi, tabel dibangun manual dengan spesifikasi kolom:

```python
spec = [
    ("Method",         "method",                lambda r: DISPLAY[r["method"]], "left"),
    ("Workers",        "workers",               _workers_cell),
    ("Time/Epoch (s)", "steady_epoch_sec_mean", "{:.2f}"),
    ...
]
```

Elemen ketiga boleh berupa **pola format** atau **fungsi** `lambda row: str`, jadi kolom turunan (misal fraksi → persen) bisa dihitung langsung di spesifikasi. `_fmt()` menangani NaN → `-` dan `inf` → `"tak tercapai"` supaya tabel tetap rapi.

`training_table_assignment_format()` memakai kolom **persis** seperti contoh tabel di soal: Method, Workers, Time/Epoch, Total Time, CPU Usage, GPU Usage, Throughput. `training_table_detailed()` menambah cold start, waktu tunggu data, RSS, jumlah proses anak, dua jenis speedup, dan akurasi.

#### `build_analysis` — narasi yang dihitung, bukan ditulis

Ini bagian yang membuat laporan tidak bisa "kadaluarsa". Fungsi ini menghasilkan tujuh pasang `(pertanyaan, jawaban)` yang **sama persis** dengan daftar pertanyaan analisis di soal:

1. Apakah multiprocessing selalu lebih cepat daripada sequential?
2. Apakah semakin banyak worker selalu semakin cepat?
3. Mengapa terlalu banyak worker justru dapat memperlambat?
4. Apakah multithreading memberikan peningkatan performa?
5. Apa bottleneck utamanya: CPU, RAM, storage, atau GPU?
6. Apakah GPU sempat idle karena menunggu data dari CPU?
7. Berapa jumlah worker yang menghasilkan performa terbaik?

Setiap angka di dalam narasi **diambil dari DataFrame**, tidak ada yang di-hardcode:

```python
losing = mp[mp["speedup"] < 1.0]
parts.append(f"terdapat **{len(winning)} dari {len(mp)}** konfigurasi multiprocessing "
             f"yang lebih cepat daripada sequential, dan **{len(losing)}** yang justru lebih lambat.")
```

Konsekuensinya: kalau benchmark dijalankan ulang di laptop lain, teks analisisnya ikut berubah mengikuti data. Tidak mungkin ada narasi yang bertentangan dengan tabelnya.

**Pertanyaan 6 punya dua cabang** tergantung device:

```python
if device_type == "cuda":
    ... bandingkan avg_gpu_percent dan data_wait_fraction ...
else:
    ... jelaskan bahwa torch build CPU-only, jadi angka GPU BUKAN indikator
        "GPU menunggu data"; yang setara dan valid adalah data_wait_fraction ...
```

Ini penting untuk kejujuran laporan. Di mesin ini `torch` adalah build `2.7.1+cpu`, jadi melaporkan "utilisasi GPU rendah karena menunggu data" akan **salah** — GPU-nya memang tidak dipakai sama sekali.

`build_conclusion()` menjawab dua pertanyaan utama yang wajib ada di kesimpulan, termasuk verdict eksplisit terhadap asumsi *"semakin banyak thread/process, semakin cepat"*, dengan bukti berupa jumlah kasus perlambatan dan nilai efficiency terburuk yang terukur.

---

### § 9 & 10 — Penulisan berkas dan `run_all`

`run_all()` adalah satu-satunya fungsi yang perlu dipanggil dari luar:

```
1.  siapkan folder, seed, cuDNN, device, GPUQuery, system_info
2.  prepare_data()        -> muat indeks, subset, prewarm cache, loader evaluasi
3.  warmup_device()       -> autotune + alokator, dengan semua bentuk batch
4.  run_experiment_a()    -> raw_a, series_a      -> summarize_pipeline()
5.  run_experiment_b()    -> raw_b, series_b      -> summarize_training_runs/training()
6.  run_micro_experiments()-> dict micro
7.  estimate_break_even_epochs(), detect_slowdowns(), find_best_configurations()
8.  make_all_figures()
9.  simpan ± 15 CSV + environment.json + experiment_config.json
10. write_device_spec(), write_summary_tables(), write_report()
11. gpu_query.close(), kembalikan dict berisi semua DataFrame
```

Urutan langkah 3 sebelum 4 penting: pemanasan device dilakukan **sebelum** konfigurasi pertama diukur, supaya biaya sekali-pakai tidak dibebankan ke konfigurasi yang kebetulan dijalankan pertama.

`run_all()` mengembalikan dict berisi semua DataFrame, jadi dari notebook hasilnya bisa langsung dianalisis lagi tanpa membaca CSV. `load_results()` melakukan kebalikannya: memuat hasil tersimpan **tanpa** mengulang benchmark — berguna untuk membuat ulang grafik atau menjawab pertanyaan baru dari data lama.

---

## Bagian 4 — `kalibrasi_biaya.py`

### Apa ini dan kenapa ada

Skrip **kalibrasi sekali-pakai**. Bukan bagian pipeline utama; aman dihapus atau diganti nama. Ditulis untuk menjawab satu pertanyaan praktis sebelum preset ditentukan:

> Berapa lama sebenarnya satu sampel diproses, dan berapa lama komputasi model? Tanpa angka ini, ukuran preset hanya tebakan — dan preset yang salah berarti benchmark 30 menit yang hasilnya tidak bisa dipakai.

### Isi skrip, empat pengukuran

**(1) Latensi storage: dingin vs hangat**

```python
for i in range(len(ds_raw)):                     # pass 1: cache dingin
    with open(ds_raw.path_of(i), "rb") as h: h.read()
cold = time.perf_counter() - t0
for i in range(len(ds_raw)):                     # pass 2: cache hangat
    with open(ds_raw.path_of(i), "rb") as h: h.read()
warm = time.perf_counter() - t0
```

Hasil:

```
read 3000 files: cold 31,48 s (10.494 µs/file)   warm 0,40 s (135 µs/file)
```

**(2) Biaya per sampel untuk kedua profil** — `measure_sample_cost()`.

**(3) Rincian biaya per tahap transform** — `profile_transform_steps()`:

| Tahap | LIGHT (µs) | HEAVY (µs) |
| :--- | ---: | ---: |
| baca berkas + decode JPEG | 433 | 410 |
| RandomCrop | — | 36 |
| RandomHorizontalFlip | — | 6 |
| RandomRotation | — | 170 |
| **ColorJitter** | — | **577** |
| GaussianBlur | — | 196 |
| ToTensor | 106 | 104 |
| Normalize | 228 | 230 |

**(4) Biaya komputasi model murni** — tanpa data loading, dengan tiga setelan thread intra-op:

```python
torch.set_num_threads(threads)
for _ in range(15):
    opt.zero_grad(set_to_none=True); crit(model(x), y).backward(); opt.step()
```

| Thread intra-op | ms / batch 128 | µs / sampel |
| ---: | ---: | ---: |
| 1 | 1.309 | 10.227 |
| 7 | 286 | 2.238 |
| 14 | 254 | **1.980** |

Perhatikan `torch.set_num_threads(1)` di **awal** skrip: pengukuran pipeline harus memakai 1 thread agar setara dengan kondisi di dalam worker. Baru di bagian (4) nilainya divariasikan, karena di situ yang diukur justru pengaruh jumlah thread pada komputasi.

### Keputusan yang dihasilkan skrip ini

| Temuan | Keputusan yang diambil |
| :--- | :--- |
| Storage dingin 78× lebih lambat dari hangat | Tambah `prewarm_page_cache()` + `measure_storage_latency()`; benchmark utama dijalankan pada cache hangat |
| HEAVY ± 1,0–2,6 ms/sampel | Preset `quick` = 6000 gambar, supaya satu pass ± 6 s per konfigurasi: cukup lama untuk stabil, cukup singkat untuk 54 run |
| Komputasi model 1,98 ms/sampel @ 14 thread | Di CPU, komputasi model **sebanding atau lebih besar** dari pipeline data. Karena itu laporan harus memisahkan bottleneck data dan bottleneck compute; `data_wait_fraction` menjadi metrik wajib |
| 6000 gambar = 47 batch vs jendela prefetch 16 batch | Rasio ± 3× dianggap memadai; didokumentasikan sebagai komentar di `_PRESETS` |
| ColorJitter = tahap termahal (577 µs) | Urutan operasi ColorJitter dibuat tetap agar bisa diprofil; `RandomRotation` dipertahankan agar HEAVY benar-benar CPU-bound |

### Cara menjalankannya lagi

```powershell
python kalibrasi_biaya.py
```

Dijalankan ulang kalau pindah komputer atau mengubah profil transform. Hasilnya menentukan apakah ukuran preset masih realistis.

> Catatan: skrip ini **tidak** punya penjaga `if __name__ == "__main__"` karena tidak pernah membuat proses anak — semuanya single-process. Kalau nanti ditambahkan pool, penjaga itu wajib ada.

---

## Bagian 5 — Alur eksekusi lengkap

```
python run_benchmark.py --preset quick
│
├─ matplotlib.use("Agg")                    # tanpa GUI, aman dari terminal
├─ preset_config("quick", **overrides)      # -> ExperimentConfig
└─ B.run_all(config)
   │
   ├─ set_global_seed / configure_cudnn / resolve_device / GPUQuery / collect_system_info
   │
   ├─ prepare_data(config, device)
   │  ├─ load_eurosat_index x3          (train / validation / test)
   │  ├─ stratified_subset_indices x2
   │  ├─ EuroSATDiskDataset.from_index
   │  ├─ create_loader(sequential)      -> test_loader
   │  └─ prewarm_page_cache x2          <-- kontrol keadilan
   │
   ├─ warmup_device(...)                <-- autotune + alokator
   │
   ├─ run_experiment_a(...)             # 9 konfigurasi x 2 profil x 3 ulang = 54 run
   │  └─ untuk setiap run:
   │     U.run_loader_benchmark(...)
   │     ├─ create_loader(method, workers)
   │     ├─ iterate_loader(max_batches=8)        # FASE 0: cold start
   │     ├─ ResourceMonitor + iterate_loader()   # FASE 1: steady state
   │     └─ close_loader()
   │
   ├─ run_experiment_b(...)             # 9 konfigurasi x 2 profil x 2 ulang = 36 run
   │  └─ untuk setiap run:
   │     U.train_one_run(...)
   │     ├─ set_global_seed -> SmallCNN -> AdamW      # bobot awal identik
   │     ├─ per epoch: loop next() dengan stopwatch data_wait
   │     ├─ evaluate_accuracy()  (DI LUAR region terukur)
   │     └─ finally: monitor.stop + close_loader + empty_cache
   │
   ├─ run_micro_experiments(...)        # storage, biaya sampel, identitas worker, GIL
   │
   ├─ summarize_pipeline / summarize_training_runs / summarize_training
   ├─ estimate_break_even_epochs / detect_slowdowns / find_best_configurations
   ├─ make_all_figures(...)             # 13 PNG
   ├─ simpan ± 15 CSV + 2 JSON
   └─ write_device_spec / write_summary_tables / write_report
```

---

## Bagian 6 — Peta kode ke syarat tugas

| Syarat di soal | Kode yang mengerjakannya | Keluaran |
| :--- | :--- | :--- |
| Skenario Sequential | `create_loader(METHOD_SEQUENTIAL, 0, ...)` | baris `Sequential (0)` di semua tabel |
| Skenario Multithreading | `ThreadedBatchLoader` (§ 6 utils) | baris `Multithreading (N)` |
| Skenario Multiprocessing, beberapa worker | `create_loader(METHOD_MULTIPROCESSING, N, ...)`, `process_counts=(1,2,4,8)` | baris `Multiprocessing (N)` |
| Total execution time / training time | `summarize_training_runs`: `run_setup_sec + Σ epoch_time_sec` | kolom `Total Time (s)` |
| Waktu per epoch | `train_one_run`: `epoch_time_sec` | kolom `Time/Epoch (s)`, `Epoch 1`, `Epoch steady` |
| Waktu data loading / preprocessing | Eksperimen A `total_time_sec`; Eksperimen B `data_wait_sec` | tabel Eksperimen A, kolom `Tunggu data (%)` |
| Throughput (images/second) | `samples_per_sec = num_samples / elapsed` | kolom `Throughput (img/s)` |
| Penggunaan CPU | `ResourceMonitor`: `proc_cpu_cores`, `cpu_percent` | kolom `CPU Usage (core)` dan `(%)` |
| Penggunaan RAM | `ResourceMonitor`: `ram_used_gb`, `proc_rss_gb` | kolom `RAM sistem`, `RSS puncak` |
| Penggunaan GPU | `GPUQuery` (NVML / nvidia-smi) | kolom `GPU Usage (%)`, `max_vram_mb` |
| Perhitungan Speedup | § 6 runner: `T_seq / T_par` | kolom `Speedup`, `04_speedup_dan_efisiensi.png` |
| Minimal 1 grafik perbandingan | `plot_pipeline_time`, `plot_pipeline_throughput` | `02_*.png`, `03_*.png` |
| Analisis "mengapa lebih cepat/lambat" | `build_analysis` (7 pertanyaan) + micro-benchmark | § 8 `LAPORAN_HASIL.md` |
| Spesifikasi perangkat wajib | `collect_system_info` + `format_system_info_block` | `spesifikasi_perangkat.md` |
| Kesimpulan + verdict asumsi | `build_conclusion` | § 9 `LAPORAN_HASIL.md` |
| Source code dapat dijalankan kembali | `run_benchmark.py` + preset + `experiment_config.json` | `python run_benchmark.py --preset quick` |
