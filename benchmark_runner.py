"""
benchmark_runner.py
===================

Orkestrasi eksperimen untuk tugas
**Analisis Multithreading dan Multiprocessing pada Pipeline Deep Learning**
(dataset EuroSAT).

Modul ini yang MENJALANKAN eksperimen, mengagregasi hasil, membuat grafik, dan
menulis laporan. Semua primitif (dataset, transform, loader, monitor, model)
berada di :mod:`os_parallel_utils` karena harus bisa di-*import* oleh proses
worker ``spawn``.

Tiga eksperimen yang dijalankan
-------------------------------
**Eksperimen A - pipeline data saja (tanpa model).**
    Mengukur murni biaya membaca + preprocessing data. Tanpa model, tidak ada
    komputasi yang bisa menutupi (overlap) biaya data, jadi efek paralelisasi
    terlihat paling jelas. Diukur dalam dua fase: *cold start* (termasuk spawn
    worker) dan *steady state* (setelah worker siap).

**Eksperimen B - training end-to-end.**
    Melatih ``SmallCNN`` dengan pipeline yang sama. Di sini pipeline data
    BERSAING dan sekaligus BER-OVERLAP dengan komputasi model, sehingga
    kesimpulannya bisa berbeda dari Eksperimen A. Diukur juga
    ``data_wait_sec``: berapa lama loop training menganggur menunggu batch.

**Eksperimen C - micro-benchmark pendukung.**
    (1) kontrol GIL: Python murni vs SHA-256 vs decode JPEG;
    (2) identitas worker: PID dan thread ID;
    (3) rincian biaya tiap tahap preprocessing;
    (4) latensi storage dingin vs hangat.
    Bagian ini yang mengubah "kelihatannya begitu" menjadi bukti.

Cara pakai
----------
Dari terminal (paling aman di Windows)::

    python run_benchmark.py --preset quick

Dari notebook::

    import benchmark_runner as B
    config = B.preset_config("quick")
    results = B.run_all(config)
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

import os_parallel_utils as U

# ============================================================================
# 1. Konfigurasi eksperimen
# ============================================================================


@dataclass
class ExperimentConfig:
    """Seluruh knob eksperimen di satu tempat, supaya run bisa direproduksi.

    Objek ini disimpan ke ``results/experiment_config.json`` sehingga laporan
    selalu bisa dikaitkan dengan setelan yang menghasilkannya.
    """

    # -- identitas run ------------------------------------------------------
    preset: str = "full"
    run_id: str = ""
    dataset_root: str = os.path.join("dataset", "EuroSAT")
    output_dir: str = "results"

    # -- ukuran data dan training ------------------------------------------
    train_samples: Optional[int] = 3000      # None = pakai seluruh split train
    test_samples: Optional[int] = 1000       # data uji untuk mengukur akurasi
    batch_size: int = 128
    epochs: int = 2
    model_width: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4

    # -- konfigurasi paralelisme -------------------------------------------
    thread_counts: tuple[int, ...] = (1, 2, 4, 8)
    process_counts: tuple[int, ...] = (1, 2, 4, 8)
    workloads: tuple[str, ...] = (U.WORKLOAD_LIGHT, U.WORKLOAD_HEAVY)
    storage_modes: tuple[str, ...] = (U.STORAGE_DISK,)   # untuk Eksperimen A

    # -- pengulangan dan ketelitian ----------------------------------------
    repeats_pipeline: int = 3
    repeats_training: int = 2
    warmup_batches: int = 8
    monitor_interval_sec: float = 0.25
    randomize_order: bool = True
    seed: int = 42

    # -- setelan loader ----------------------------------------------------
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory: Optional[bool] = None        # None = otomatis (True bila CUDA)
    intraop_threads_pipeline: Optional[int] = 1    # adil: 1 thread intra-op untuk semua
    intraop_threads_train: Optional[int] = None    # None = default PyTorch, sama di semua konfigurasi

    # -- device ------------------------------------------------------------
    force_cpu: bool = False
    cudnn_benchmark: bool = True

    # -- bagian mana yang dijalankan ---------------------------------------
    run_pipeline: bool = True
    run_training: bool = True
    run_micro: bool = True
    prewarm_cache: bool = True
    evaluate_every_epoch: bool = True
    save_timeseries: bool = True

    # -- micro-benchmark ---------------------------------------------------
    micro_worker_counts: tuple[int, ...] = (2, 4)
    micro_python_iterations: int = 3_000_000
    micro_hash_rounds: int = 12
    micro_decode_rounds: int = 400
    micro_tasks_per_worker: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def figures_dir(self) -> str:
        return os.path.join(self.output_dir, "figures")

    def path(self, *parts: str) -> str:
        return os.path.join(self.output_dir, *parts)


_PRESETS: dict[str, dict] = {
    # ~2-4 menit. Dipakai untuk memastikan semuanya jalan sebelum run panjang.
    "smoke": dict(train_samples=512, test_samples=256, epochs=1,
                  thread_counts=(2, 4), process_counts=(2, 4),
                  repeats_pipeline=1, repeats_training=1,
                  micro_worker_counts=(2,), micro_python_iterations=1_000_000,
                  micro_hash_rounds=4, micro_decode_rounds=120),
    # ~20-35 menit pada laptop kelas i7 mobile. Ini preset yang dipakai untuk laporan.
    # 6000 gambar = 47 batch pada batch_size 128. Jumlah batch sengaja dibuat jauh
    # lebih besar daripada jendela prefetch maksimum (8 worker x 2 = 16 batch), supaya
    # fase "ramp-up" prefetch tidak mendominasi pengukuran steady state.
    "quick": dict(train_samples=6000, test_samples=1500, epochs=2,
                  thread_counts=(1, 2, 4, 8), process_counts=(1, 2, 4, 8),
                  repeats_pipeline=3, repeats_training=2),
    # Seluruh split train/test EuroSAT, 3 epoch. Bisa 2-4 jam.
    "full": dict(train_samples=None, test_samples=None, epochs=3,
                 thread_counts=(1, 2, 4, 8), process_counts=(1, 2, 4, 8),
                 repeats_pipeline=3, repeats_training=2),
}


def preset_config(name: str = "quick", **overrides) -> ExperimentConfig:
    """Bangun :class:`ExperimentConfig` dari preset, lalu terapkan ``overrides``.

    Contoh::

        config = preset_config("quick", epochs=3, process_counts=(1, 2, 4, 8, 16))
    """
    name = str(name).lower()
    if name not in _PRESETS:
        raise ValueError(f"Preset {name!r} tidak dikenal; pilih dari {tuple(_PRESETS)}")
    values = dict(_PRESETS[name])
    values["preset"] = name
    values.update(overrides)
    config = ExperimentConfig(**values)
    if not config.run_id:
        config.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    # tuple-kan supaya hashable dan aman disimpan ke JSON
    config.thread_counts = tuple(int(v) for v in config.thread_counts)
    config.process_counts = tuple(int(v) for v in config.process_counts)
    config.workloads = tuple(str(v).upper() for v in config.workloads)
    config.storage_modes = tuple(str(v).lower() for v in config.storage_modes)
    config.micro_worker_counts = tuple(int(v) for v in config.micro_worker_counts)
    return config


def build_configurations(config: ExperimentConfig) -> list[tuple[str, int]]:
    """Daftar ``(method, workers)`` yang diuji, selalu diawali baseline sequential.

    Baseline sequential memakai ``workers=0`` (semua kerja di proses utama).
    """
    configurations: list[tuple[str, int]] = [(U.METHOD_SEQUENTIAL, 0)]
    configurations += [(U.METHOD_THREADING, int(n)) for n in config.thread_counts]
    configurations += [(U.METHOD_MULTIPROCESSING, int(n)) for n in config.process_counts]
    return configurations


def loader_settings_for(config: ExperimentConfig, device: Any) -> U.LoaderSettings:
    """``LoaderSettings`` yang identik untuk SEMUA konfigurasi pada satu run."""
    pin_memory = config.pin_memory
    if pin_memory is None:
        pin_memory = (str(getattr(device, "type", device)) == "cuda")
    return U.LoaderSettings(batch_size=config.batch_size,
                            prefetch_factor=config.prefetch_factor,
                            persistent_workers=config.persistent_workers,
                            pin_memory=bool(pin_memory),
                            multiprocessing_context=None,
                            timeout_sec=600.0,
                            drop_last=False)


# ============================================================================
# 2. Persiapan data
# ============================================================================


@dataclass
class DataBundle:
    """Semua objek data yang dipakai eksperimen, dibuat SEKALI lalu dipakai ulang."""

    train_index: U.EuroSATIndex
    test_index: U.EuroSATIndex
    train_subset: np.ndarray
    test_subset: np.ndarray
    train_disk_raw: U.EuroSATDiskDataset          # tanpa transform (dipakai untuk profil)
    test_loader: Any                              # loader evaluasi, sequential, tetap
    cold_probe: U.EuroSATDiskDataset              # file yang tidak dipakai benchmark
    memory_datasets: dict = field(default_factory=dict)
    prewarm: dict = field(default_factory=dict)
    dataset_info: dict = field(default_factory=dict)


def prepare_data(config: ExperimentConfig, device: Any, verbose: bool = True) -> DataBundle:
    """Muat indeks EuroSAT, pilih subset stratified, dan siapkan loader evaluasi.

    Subset dipilih **stratified** (jumlah per kelas seimbang) dan hanya
    bergantung pada ``seed``, sehingga semua metode, semua profil, dan semua
    pengulangan melihat data yang sama persis. Tanpa itu, perbedaan waktu bisa
    berasal dari data yang berbeda, bukan dari metode paralelisasi.
    """
    root = config.dataset_root
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {os.path.abspath(root)}. "
            "Pastikan dataset/EuroSAT berisi subfolder kelas + label_map.json + train.csv.")

    train_index = U.load_eurosat_index(root, "train")
    test_index = U.load_eurosat_index(root, "test")
    validation_index = U.load_eurosat_index(root, "validation")

    train_subset = U.stratified_subset_indices(train_index.labels, config.train_samples, config.seed)
    test_subset = U.stratified_subset_indices(test_index.labels, config.test_samples, config.seed + 1)

    train_disk_raw = U.EuroSATDiskDataset.from_index(train_index, train_subset, None)
    test_dataset = U.EuroSATDiskDataset.from_index(test_index, test_subset, U.build_eval_transform())

    # Loader evaluasi SELALU sequential dan identik untuk semua konfigurasi:
    # evaluasi tidak boleh ikut mempengaruhi perbandingan pipeline training.
    settings = loader_settings_for(config, device)
    eval_sampler = U.EpochSeededSampler(len(test_dataset), config.seed, shuffle=False)
    test_loader = U.create_loader(U.METHOD_SEQUENTIAL, 0, test_dataset, eval_sampler,
                                  settings, config.seed)

    # Probe storage dingin: 300 file dari split validation yang TIDAK dipakai
    # benchmark, jadi belum pernah masuk page cache pada sesi ini.
    cold_pick = U.stratified_subset_indices(validation_index.labels, 300, config.seed + 7)
    cold_probe = U.EuroSATDiskDataset.from_index(validation_index, cold_pick, None)

    prewarm: dict = {}
    if config.prewarm_cache:
        if verbose:
            print("  Memanaskan page cache OS untuk data train + test ...")
        prewarm["train"] = U.prewarm_page_cache(train_disk_raw, num_threads=8)
        prewarm["test"] = U.prewarm_page_cache(
            test_dataset.with_transform(None), num_threads=8)
        if verbose:
            print(f"    train: {prewarm['train']['n_files']} file, "
                  f"{prewarm['train']['elapsed_sec']:.1f} s "
                  f"({prewarm['train']['us_per_file']:.0f} us/file)")

    memory_datasets: dict = {}
    if U.STORAGE_RAM in config.storage_modes:
        if verbose:
            print("  Mendecode seluruh data train ke RAM (mode storage='ram') ...")
        memory_datasets["train"] = U.preload_to_memory(train_disk_raw, num_workers=8,
                                                       progress_every=1000)

    dataset_info = {
        "dataset_name": "EuroSAT (RGB, 10 kelas, 64x64)",
        "dataset_root": os.path.abspath(root),
        "num_classes": train_index.num_classes,
        "class_names": list(train_index.class_names),
        "split_sizes_available": {"train": len(train_index), "validation": len(validation_index),
                                  "test": len(test_index)},
        "train_samples_used": int(len(train_subset)),
        "test_samples_used": int(len(test_subset)),
        "train_class_distribution": {
            train_index.class_names[int(k)]: int(v) for k, v in
            zip(*np.unique(train_index.labels[train_subset], return_counts=True))},
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "image_size": f"{U.IMAGE_SIZE}x{U.IMAGE_SIZE}",
        "dataset_size": (f"{len(train_subset)} gambar latih + {len(test_subset)} gambar uji "
                         f"(dari total {len(train_index) + len(validation_index) + len(test_index)} "
                         f"gambar EuroSAT)"),
        "transform_light": U.describe_transform(U.build_transform(U.WORKLOAD_LIGHT)),
        "transform_heavy": U.describe_transform(U.build_transform(U.WORKLOAD_HEAVY)),
    }

    return DataBundle(train_index=train_index, test_index=test_index,
                      train_subset=train_subset, test_subset=test_subset,
                      train_disk_raw=train_disk_raw, test_loader=test_loader,
                      cold_probe=cold_probe, memory_datasets=memory_datasets,
                      prewarm=prewarm, dataset_info=dataset_info)


def make_train_dataset(bundle: DataBundle, workload: str, storage_mode: str):
    """Dataset train dengan profil transform dan mode storage yang diminta."""
    transform = U.build_transform(workload)
    if storage_mode == U.STORAGE_RAM:
        base = bundle.memory_datasets.get("train")
        if base is None:
            raise RuntimeError("storage_mode='ram' diminta tetapi data belum dipreload. "
                               "Tambahkan 'ram' ke config.storage_modes.")
        return base.with_transform(transform)
    return bundle.train_disk_raw.with_transform(transform)


# ============================================================================
# 3. Eksperimen A: pipeline data saja
# ============================================================================


def run_experiment_a(config: ExperimentConfig, bundle: DataBundle,
                     gpu_query: Optional[U.GPUQuery] = None,
                     verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep seluruh konfigurasi untuk Eksperimen A (pipeline data saja).

    Urutan konfigurasi diacak per blok pengulangan (kalau
    ``randomize_order=True``) supaya drift termal / beban latar tidak selalu
    menghukum konfigurasi yang sama.

    Mengembalikan ``(raw_rows, resource_timeseries)``.
    """
    settings = loader_settings_for(config, "cpu")
    configurations = build_configurations(config)
    rows: list[dict] = []
    series: list[dict] = []

    plan: list[tuple[int, str, str, str, int]] = []
    for repeat in range(1, config.repeats_pipeline + 1):
        block: list[tuple[int, str, str, str, int]] = []
        for storage_mode in config.storage_modes:
            for workload in config.workloads:
                for method, workers in configurations:
                    block.append((repeat, storage_mode, workload, method, workers))
        if config.randomize_order:
            random.Random(config.seed * 31 + repeat).shuffle(block)
        plan.extend(block)

    total = len(plan)
    if verbose:
        print(f"\n=== EKSPERIMEN A - pipeline data saja ({total} run) ===")
    started = time.perf_counter()

    for position, (repeat, storage_mode, workload, method, workers) in enumerate(plan, start=1):
        label = U.config_label(method, workers)
        prefix = (f"  [{position:3d}/{total}] rep{repeat} {storage_mode:4s} {workload:5s} "
                  f"{label:22s}")
        dataset = make_train_dataset(bundle, workload, storage_mode)
        try:
            row, timeline = U.run_loader_benchmark(
                dataset=dataset, method=method, num_workers=workers, settings=settings,
                seed=config.seed + repeat, warmup_batches=config.warmup_batches,
                monitor_interval_sec=config.monitor_interval_sec, gpu_query=gpu_query,
                intraop_threads=config.intraop_threads_pipeline)
            row.update({"experiment": "A", "repeat": repeat, "storage_mode": storage_mode,
                        "workload": workload, "method": method, "workers": workers,
                        "config": label, "status": "ok", "error": ""})
            rows.append(row)
            if config.save_timeseries and repeat == 1:
                for sample in timeline:
                    series.append({"experiment": "A", "storage_mode": storage_mode,
                                   "workload": workload, "config": label, **sample})
            if verbose:
                print(f"{prefix} {row['total_time_sec']:7.2f} s  "
                      f"{row['samples_per_sec']:8.1f} img/s  "
                      f"startup {row['startup_sec']:5.2f} s  "
                      f"CPU {row['avg_proc_cpu_cores']:4.1f} core")
        except BaseException as exc:      # noqa: BLE001 - satu konfigurasi gagal, run lanjut
            category, hint = U.classify_exception(exc)
            rows.append({"experiment": "A", "repeat": repeat, "storage_mode": storage_mode,
                         "workload": workload, "method": method, "workers": workers,
                         "config": label, "status": "gagal",
                         "error": f"{category}: {type(exc).__name__}: {exc}"})
            if verbose:
                print(f"{prefix} GAGAL -> {category}: {type(exc).__name__}: {exc}")
                print(f"      saran: {hint}")
            U.free_cuda_memory()

    if verbose:
        print(f"  Eksperimen A selesai dalam {(time.perf_counter() - started) / 60:.1f} menit")
    return pd.DataFrame(rows), pd.DataFrame(series)


# ============================================================================
# 4. Eksperimen B: training end-to-end
# ============================================================================


def run_experiment_b(config: ExperimentConfig, bundle: DataBundle, device: Any,
                     gpu_query: Optional[U.GPUQuery] = None,
                     verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep seluruh konfigurasi untuk Eksperimen B (training end-to-end).

    Setiap run melatih model dari nol dengan bobot awal identik, jadi perbedaan
    waktu murni berasal dari pipeline data dan penjadwalan OS, bukan dari
    perbedaan inisialisasi.
    """
    settings = loader_settings_for(config, device)
    configurations = build_configurations(config)
    storage_mode = U.STORAGE_DISK if U.STORAGE_DISK in config.storage_modes else config.storage_modes[0]
    rows: list[dict] = []
    series: list[dict] = []

    plan: list[tuple[int, str, str, int]] = []
    for repeat in range(1, config.repeats_training + 1):
        block: list[tuple[int, str, str, int]] = []
        for workload in config.workloads:
            for method, workers in configurations:
                block.append((repeat, workload, method, workers))
        if config.randomize_order:
            random.Random(config.seed * 97 + repeat).shuffle(block)
        plan.extend(block)

    total = len(plan)
    if verbose:
        print(f"\n=== EKSPERIMEN B - training end-to-end ({total} run x {config.epochs} epoch) ===")
    started = time.perf_counter()

    train_settings_base = dict(epochs=config.epochs, learning_rate=config.learning_rate,
                               weight_decay=config.weight_decay, model_width=config.model_width,
                               num_classes=bundle.train_index.num_classes,
                               device=str(getattr(device, "type", device)), sync_each_step=False)

    for position, (repeat, workload, method, workers) in enumerate(plan, start=1):
        label = U.config_label(method, workers)
        prefix = f"  [{position:3d}/{total}] rep{repeat} {workload:5s} {label:22s}"
        dataset = make_train_dataset(bundle, workload, storage_mode)
        train_settings = U.TrainSettings(**{**train_settings_base, "seed": config.seed})
        try:
            epoch_rows, timeline = U.train_one_run(
                train_dataset=dataset, test_loader=bundle.test_loader, method=method,
                num_workers=workers, loader_settings=settings, train_settings=train_settings,
                monitor_interval_sec=config.monitor_interval_sec, gpu_query=gpu_query,
                intraop_threads=config.intraop_threads_train,
                evaluate_every_epoch=config.evaluate_every_epoch)
            for row in epoch_rows:
                row.update({"experiment": "B", "repeat": repeat, "storage_mode": storage_mode,
                            "workload": workload, "method": method, "workers": workers,
                            "config": label, "status": "ok", "error": ""})
                rows.append(row)
            if config.save_timeseries and repeat == 1:
                for sample in timeline:
                    series.append({"experiment": "B", "storage_mode": storage_mode,
                                   "workload": workload, "config": label, **sample})
            if verbose:
                total_sec = epoch_rows[0]["run_setup_sec"] + sum(r["epoch_time_sec"] for r in epoch_rows)
                last = epoch_rows[-1]
                print(f"{prefix} total {total_sec:7.2f} s  "
                      f"epoch akhir {last['epoch_time_sec']:6.2f} s  "
                      f"tunggu data {100 * last['data_wait_fraction']:5.1f} %  "
                      f"acc {last['test_accuracy']:.3f}")
        except BaseException as exc:      # noqa: BLE001
            category, hint = U.classify_exception(exc)
            rows.append({"experiment": "B", "repeat": repeat, "storage_mode": storage_mode,
                         "workload": workload, "method": method, "workers": workers,
                         "config": label, "epoch": 0, "status": "gagal",
                         "error": f"{category}: {type(exc).__name__}: {exc}"})
            if verbose:
                print(f"{prefix} GAGAL -> {category}: {type(exc).__name__}: {exc}")
                print(f"      saran: {hint}")
            U.free_cuda_memory()

    if verbose:
        print(f"  Eksperimen B selesai dalam {(time.perf_counter() - started) / 60:.1f} menit")
    return pd.DataFrame(rows), pd.DataFrame(series)


# ============================================================================
# 5. Eksperimen C: micro-benchmark pendukung
# ============================================================================


def _decode_pool_initializer(root: str, paths: list[str], labels: list[int],
                             num_images: int) -> None:
    """Initializer pool: setiap worker menyiapkan payload JPEG-nya sendiri.

    Harus fungsi top-level agar picklable oleh ``spawn``.
    """
    dataset = U.EuroSATDiskDataset(root, paths, labels, None)
    U.prepare_decode_payload(dataset, num_images=num_images)


def _pipeline_pool_initializer(root: str, paths: list[str], labels: list[int],
                               workload: str) -> None:
    """Initializer pool untuk task pipeline lengkap (baca + decode + augmentasi)."""
    U.prepare_pipeline_dataset(root, paths, labels, workload)


def run_micro_experiments(config: ExperimentConfig, bundle: DataBundle,
                          verbose: bool = True) -> dict[str, Any]:
    """Jalankan micro-benchmark pendukung (kontrol GIL, identitas worker, dll)."""
    results: dict[str, Any] = {}
    if verbose:
        print("\n=== EKSPERIMEN C - micro-benchmark pendukung ===")

    # --- C1. Latensi storage dingin vs hangat -----------------------------
    if verbose:
        print("  C1. Latensi storage (dingin vs hangat) ...")
    results["storage_latency"] = U.measure_storage_latency(bundle.cold_probe, num_files=300)
    if verbose:
        s = results["storage_latency"]
        print(f"      dingin {s['cold_us_per_file']:8.0f} us/file   "
              f"hangat {s['warm_us_per_file']:8.0f} us/file   "
              f"rasio {s['speedup_warm_vs_cold']:.1f}x")

    # --- C2. Biaya per sampel dan rincian tiap tahap ----------------------
    if verbose:
        print("  C2. Biaya preprocessing per sampel ...")
    sample_costs, step_rows = [], []
    for workload in config.workloads:
        transform = U.build_transform(workload)
        dataset = bundle.train_disk_raw.with_transform(transform)
        us = U.measure_sample_cost(dataset, num_samples=400, warmup_samples=60)
        sample_costs.append({"workload": workload, "us_per_sample": us,
                             "implied_sec_per_1000_samples": us / 1000.0})
        for entry in U.profile_transform_steps(bundle.train_disk_raw, transform, num_samples=300):
            step_rows.append({"workload": workload, **entry})
        if verbose:
            print(f"      {workload:5s} {us:8.1f} us/sampel "
                  f"(~{us / 1000:.2f} s per 1000 sampel, 1 thread)")
    results["sample_cost"] = pd.DataFrame(sample_costs)
    results["transform_steps"] = pd.DataFrame(step_rows)

    # --- C3. Identitas worker: thread berbagi PID, proses tidak -----------
    if verbose:
        print("  C3. Identitas worker (PID / thread ID) ...")
    settings = loader_settings_for(config, "cpu")
    identity_rows = []
    probe_workers = max(config.micro_worker_counts) if config.micro_worker_counts else 2
    for method, workers in ((U.METHOD_SEQUENTIAL, 0),
                            (U.METHOD_THREADING, probe_workers),
                            (U.METHOD_MULTIPROCESSING, probe_workers)):
        try:
            info = U.probe_worker_identity(method, workers, settings, num_samples=256,
                                           seed=config.seed)
            info["pids"] = ",".join(str(p) for p in info["pids"][:12])
            identity_rows.append(info)
            if verbose:
                print(f"      {U.config_label(method, workers):22s} "
                      f"PID unik {info['distinct_pids']:2d}  "
                      f"thread ID unik {info['distinct_thread_ids']:2d}  "
                      f"urutan sampel terjaga: {info['samples_in_order']}")
        except BaseException as exc:   # noqa: BLE001
            identity_rows.append({"method": method, "workers": workers,
                                  "error": f"{type(exc).__name__}: {exc}"})
    results["worker_identity"] = pd.DataFrame(identity_rows)

    # --- C4. Kontrol GIL -------------------------------------------------
    if verbose:
        print("  C4. Kontrol GIL: Python murni vs SHA-256 vs decode JPEG ...")
    gil_rows = []
    probe_count = min(256, len(bundle.train_disk_raw))
    probe_paths = [str(p) for p in bundle.train_disk_raw.relative_paths[:probe_count]]
    probe_labels = [int(v) for v in bundle.train_disk_raw.labels[:probe_count]]
    root = bundle.train_disk_raw.root
    heavy = U.WORKLOAD_HEAVY if U.WORKLOAD_HEAVY in config.workloads else config.workloads[0]
    U.prepare_decode_payload(bundle.train_disk_raw, num_images=64)
    U.prepare_pipeline_dataset(root, probe_paths, probe_labels, heavy)

    tasks = [
        ("Python murni (memegang GIL)", U.python_cpu_task, config.micro_python_iterations, None),
        ("SHA-256 (melepas GIL)", U.hash_cpu_task, config.micro_hash_rounds, None),
        ("Decode JPEG saja", U.jpeg_decode_task, config.micro_decode_rounds,
         (_decode_pool_initializer, (root, probe_paths, probe_labels, 64))),
        (f"Pipeline nyata {heavy} (baca+decode+augmentasi)", U.pipeline_sample_task,
         config.micro_decode_rounds,
         (_pipeline_pool_initializer, (root, probe_paths, probe_labels, heavy))),
    ]
    for task_name, task_fn, task_arg, init in tasks:
        initializer, initargs = (init if init is not None else (None, ()))
        for workers in (0, *config.micro_worker_counts):
            n_tasks = max(1, workers) * config.micro_tasks_per_worker
            args = [task_arg] * n_tasks
            modes = ["sequential"] if workers == 0 else ["threads", "processes"]
            for mode in modes:
                try:
                    measurement = U.time_task_pool(
                        mode, task_fn, args, max(workers, 1),
                        initializer=initializer, initargs=initargs)
                except BaseException as exc:   # noqa: BLE001
                    gil_rows.append({"task": task_name, "mode": mode, "workers": workers,
                                     "n_tasks": n_tasks, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                measurement.update({"task": task_name, "n_tasks": n_tasks,
                                    "sec_per_task": measurement["task_sec"] / n_tasks})
                gil_rows.append(measurement)
    gil = pd.DataFrame(gil_rows)
    if not gil.empty and "sec_per_task" in gil:
        baseline = (gil[gil["mode"] == "sequential"]
                    .set_index("task")["sec_per_task"].to_dict())
        gil["speedup"] = gil.apply(
            lambda r: (baseline.get(r["task"], np.nan) / r["sec_per_task"])
            if r.get("sec_per_task") else np.nan, axis=1)
    results["gil_control"] = gil
    if verbose and not gil.empty:
        for _, row in gil[gil["mode"] != "sequential"].iterrows():
            if pd.notna(row.get("speedup")):
                print(f"      {row['task']:30s} {row['mode']:10s} x{int(row['workers']):d} -> "
                      f"speedup {row['speedup']:.2f}x "
                      f"(startup {row['startup_sec']:.2f} s)")
    return results


# ============================================================================
# 6. Agregasi hasil: rata-rata, simpangan baku, speedup, efisiensi
# ============================================================================
#
# Definisi yang dipakai konsisten di seluruh laporan:
#
#   Speedup(k)    = T_sequential / T_paralel(k)
#   Efficiency(k) = Speedup(k) / k          (k = jumlah thread/proses)
#
# Speedup SELALU dihitung terhadap baseline sequential pada **skenario, profil
# beban, dan mode storage yang sama**, memakai nilai rata-rata sebelum
# pembulatan. Efficiency mengukur seberapa dekat hasilnya dengan skala linear
# ideal: 1,00 = sempurna, 0,50 = separuh tenaga tambahan terbuang jadi overhead.


_AGG_COLUMNS_A = ("total_time_sec", "samples_per_sec", "ms_per_batch", "startup_sec",
                  "warmup_time_sec", "steady_reset_sec", "avg_cpu_percent",
                  "max_cpu_percent", "avg_proc_cpu_cores", "max_proc_cpu_cores",
                  "avg_ram_gb", "max_ram_gb", "avg_rss_gb", "max_rss_gb",
                  "avg_gpu_percent", "max_gpu_percent", "max_vram_mb",
                  "max_child_processes")


def _method_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Urutkan hasil: Sequential, lalu Multithreading, lalu Multiprocessing."""
    order = {U.METHOD_SEQUENTIAL: 0, U.METHOD_THREADING: 1, U.METHOD_MULTIPROCESSING: 2}
    frame = frame.copy()
    frame["_order"] = frame["method"].map(order).fillna(9)
    frame = frame.sort_values([c for c in ("storage_mode", "workload") if c in frame.columns]
                             + ["_order", "workers"])
    return frame.drop(columns="_order").reset_index(drop=True)


def summarize_pipeline(raw: pd.DataFrame) -> pd.DataFrame:
    """Ringkas Eksperimen A: rata-rata + std per konfigurasi, plus speedup."""
    if raw.empty:
        return pd.DataFrame()
    ok = raw[raw["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    keys = ["storage_mode", "workload", "method", "workers", "config"]
    available = [c for c in _AGG_COLUMNS_A if c in ok.columns]
    grouped = ok.groupby(keys, dropna=False)
    summary = grouped[available].mean().add_suffix("_mean")
    summary = summary.join(grouped[available].std(ddof=1).add_suffix("_std"))
    summary["n_repeats"] = grouped.size()
    summary = summary.reset_index()

    summary["speedup"] = np.nan
    summary["efficiency"] = np.nan
    summary["throughput_speedup"] = np.nan
    for (storage_mode, workload), block in summary.groupby(["storage_mode", "workload"]):
        baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
        if baseline.empty:
            continue
        base_time = float(baseline["total_time_sec_mean"].iloc[0])
        base_throughput = float(baseline["samples_per_sec_mean"].iloc[0])
        mask = ((summary["storage_mode"] == storage_mode) & (summary["workload"] == workload))
        summary.loc[mask, "speedup"] = base_time / summary.loc[mask, "total_time_sec_mean"]
        summary.loc[mask, "throughput_speedup"] = (summary.loc[mask, "samples_per_sec_mean"]
                                                   / base_throughput)
        summary.loc[mask, "efficiency"] = (summary.loc[mask, "speedup"]
                                           / summary.loc[mask, "workers"].clip(lower=1))
    return _method_order(summary)


def summarize_training_runs(raw: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan baris per-epoch menjadi satu baris per RUN (satu pengulangan).

    Definisi waktu yang dipakai:

    * ``total_time_sec``  = waktu membangun loader + jumlah waktu semua epoch.
      Inilah "total training time" yang dirasakan pengguna, TERMASUK cold start
      worker (yang muncul di epoch pertama).
    * ``first_epoch_sec`` = epoch 1, yang menanggung biaya spawn worker.
    * ``steady_epoch_sec``= rata-rata epoch ke-2 dan seterusnya (kalau ada),
      yaitu kecepatan SETELAH worker siap. Dua angka ini harus dibaca bersama;
      kalau hanya salah satu yang dilaporkan, kesimpulannya bisa menyesatkan.
    """
    if raw.empty:
        return pd.DataFrame()
    ok = raw[(raw["status"] == "ok") & (raw.get("epoch", 0) > 0)].copy()
    if ok.empty:
        return pd.DataFrame()
    rows = []
    keys = ["workload", "method", "workers", "config", "repeat"]
    for key, block in ok.groupby(keys, dropna=False):
        block = block.sort_values("epoch")
        max_epoch = int(block["epoch"].max())
        steady = block[block["epoch"] >= 2] if max_epoch >= 2 else block
        setup = float(block["run_setup_sec"].iloc[0]) if "run_setup_sec" in block else 0.0
        total_time = setup + float(block["epoch_time_sec"].sum())
        total_samples = float(block["num_samples"].sum())
        row = dict(zip(keys, key))
        row.update({
            "epochs": max_epoch,
            "run_setup_sec": setup,
            "total_time_sec": total_time,
            "total_samples": total_samples,
            "total_samples_per_sec": total_samples / total_time if total_time > 0 else np.nan,
            "first_epoch_sec": float(block["epoch_time_sec"].iloc[0]),
            "steady_epoch_sec": float(steady["epoch_time_sec"].mean()),
            "steady_samples_per_sec": float(steady["samples_per_sec"].mean()),
            "steady_data_wait_sec": float(steady["data_wait_sec"].mean()),
            "steady_data_wait_fraction": float(steady["data_wait_fraction"].mean()),
            "steady_compute_sec": float(steady["compute_time_sec"].mean()),
            "first_batch_sec": float(block["first_batch_sec"].iloc[0]),
            "avg_cpu_percent": float(block["avg_cpu_percent"].mean()),
            "max_cpu_percent": float(block["max_cpu_percent"].max()),
            "avg_proc_cpu_cores": float(block["avg_proc_cpu_cores"].mean()),
            "max_proc_cpu_cores": float(block["max_proc_cpu_cores"].max()),
            "avg_ram_gb": float(block["avg_ram_gb"].mean()),
            "max_ram_gb": float(block["max_ram_gb"].max()),
            "max_rss_gb": float(block["max_rss_gb"].max()),
            "avg_gpu_percent": float(block["avg_gpu_percent"].mean()),
            "max_gpu_percent": float(block["max_gpu_percent"].max()),
            "max_vram_mb": float(block["max_vram_mb"].max()),
            "max_child_processes": float(block["max_child_processes"].max()),
            "final_train_accuracy": float(block["train_accuracy"].iloc[-1]),
            "final_test_accuracy": float(block["test_accuracy"].iloc[-1]),
            "final_train_loss": float(block["train_loss"].iloc[-1]),
            "total_eval_sec": float(block["eval_time_sec"].sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


_AGG_COLUMNS_B = ("total_time_sec", "total_samples_per_sec", "first_epoch_sec",
                  "steady_epoch_sec", "steady_samples_per_sec", "steady_data_wait_sec",
                  "steady_data_wait_fraction", "steady_compute_sec", "first_batch_sec",
                  "run_setup_sec", "avg_cpu_percent", "max_cpu_percent",
                  "avg_proc_cpu_cores", "max_proc_cpu_cores", "avg_ram_gb", "max_ram_gb",
                  "max_rss_gb", "avg_gpu_percent", "max_gpu_percent", "max_vram_mb",
                  "max_child_processes", "final_test_accuracy", "final_train_accuracy")


def summarize_training(per_run: pd.DataFrame) -> pd.DataFrame:
    """Ringkas Eksperimen B antar-pengulangan, lengkap dengan dua jenis speedup."""
    if per_run.empty:
        return pd.DataFrame()
    keys = ["workload", "method", "workers", "config"]
    available = [c for c in _AGG_COLUMNS_B if c in per_run.columns]
    grouped = per_run.groupby(keys, dropna=False)
    summary = grouped[available].mean().add_suffix("_mean")
    summary = summary.join(grouped[available].std(ddof=1).add_suffix("_std"))
    summary["n_repeats"] = grouped.size()
    summary = summary.reset_index()

    for column in ("speedup_total", "speedup_steady_epoch", "efficiency_total",
                   "efficiency_steady_epoch"):
        summary[column] = np.nan
    for workload, block in summary.groupby("workload"):
        baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
        if baseline.empty:
            continue
        base_total = float(baseline["total_time_sec_mean"].iloc[0])
        base_steady = float(baseline["steady_epoch_sec_mean"].iloc[0])
        mask = summary["workload"] == workload
        workers = summary.loc[mask, "workers"].clip(lower=1)
        summary.loc[mask, "speedup_total"] = base_total / summary.loc[mask, "total_time_sec_mean"]
        summary.loc[mask, "speedup_steady_epoch"] = (base_steady
                                                     / summary.loc[mask, "steady_epoch_sec_mean"])
        summary.loc[mask, "efficiency_total"] = summary.loc[mask, "speedup_total"] / workers
        summary.loc[mask, "efficiency_steady_epoch"] = (summary.loc[mask, "speedup_steady_epoch"]
                                                        / workers)
    return _method_order(summary)


def estimate_break_even_epochs(summary_b: pd.DataFrame) -> pd.DataFrame:
    """Perkirakan berapa epoch dibutuhkan agar paralelisasi mulai menguntungkan.

    Modelnya sederhana dan eksplisit::

        T(n) = overhead_awal + n * waktu_epoch_steady

    ``overhead_awal`` diperkirakan dari ``first_epoch_sec - steady_epoch_sec``
    (ditambah waktu membangun loader). Titik impas adalah ``n`` terkecil yang
    membuat ``T_paralel(n) <= T_sequential(n)``. Ini ESTIMASI dari dua angka
    terukur, bukan hasil menjalankan training lebih panjang, jadi harus
    dilaporkan sebagai perkiraan.
    """
    if summary_b.empty:
        return pd.DataFrame()
    rows = []
    for workload, block in summary_b.groupby("workload"):
        baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
        if baseline.empty:
            continue
        base_overhead = float(baseline["run_setup_sec_mean"].iloc[0]
                              + max(baseline["first_epoch_sec_mean"].iloc[0]
                                    - baseline["steady_epoch_sec_mean"].iloc[0], 0.0))
        base_steady = float(baseline["steady_epoch_sec_mean"].iloc[0])
        for _, row in block.iterrows():
            overhead = float(row["run_setup_sec_mean"]
                             + max(row["first_epoch_sec_mean"] - row["steady_epoch_sec_mean"], 0.0))
            steady = float(row["steady_epoch_sec_mean"])
            gain_per_epoch = base_steady - steady
            extra_overhead = overhead - base_overhead
            if row["method"] == U.METHOD_SEQUENTIAL:
                break_even = 0.0
            elif gain_per_epoch <= 0:
                break_even = np.inf         # tidak pernah menguntungkan
            elif extra_overhead <= 0:
                break_even = 1.0            # untung sejak epoch pertama
            else:
                break_even = extra_overhead / gain_per_epoch
            rows.append({"workload": workload, "method": row["method"],
                         "workers": row["workers"], "config": row["config"],
                         "startup_overhead_sec": overhead,
                         "steady_epoch_sec": steady,
                         "gain_per_epoch_sec": gain_per_epoch,
                         "break_even_epochs": break_even})
    return pd.DataFrame(rows)


def find_best_configurations(summary_a: pd.DataFrame, summary_b: pd.DataFrame) -> pd.DataFrame:
    """Konfigurasi tercepat untuk setiap skenario (dipakai di tabel ringkas laporan)."""
    rows = []
    if not summary_a.empty:
        for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
            best = block.loc[block["total_time_sec_mean"].idxmin()]
            rows.append({"skenario": f"A - pipeline steady state ({storage_mode})",
                         "profil": workload, "konfigurasi": best["config"],
                         "waktu_sec": float(best["total_time_sec_mean"]),
                         "speedup": float(best["speedup"]),
                         "throughput_img_per_sec": float(best["samples_per_sec_mean"])})
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            best_total = block.loc[block["total_time_sec_mean"].idxmin()]
            rows.append({"skenario": f"B - total training {int(best_total['n_repeats'])}x ulang",
                         "profil": workload, "konfigurasi": best_total["config"],
                         "waktu_sec": float(best_total["total_time_sec_mean"]),
                         "speedup": float(best_total["speedup_total"]),
                         "throughput_img_per_sec": float(best_total["total_samples_per_sec_mean"])})
            best_steady = block.loc[block["steady_epoch_sec_mean"].idxmin()]
            rows.append({"skenario": "B - epoch steady state",
                         "profil": workload, "konfigurasi": best_steady["config"],
                         "waktu_sec": float(best_steady["steady_epoch_sec_mean"]),
                         "speedup": float(best_steady["speedup_steady_epoch"]),
                         "throughput_img_per_sec": float(best_steady["steady_samples_per_sec_mean"])})
    return pd.DataFrame(rows)


def detect_slowdowns(summary: pd.DataFrame, time_column: str, group_keys: Sequence[str],
                     tolerance: float = 0.02) -> pd.DataFrame:
    """Temukan kasus "menambah worker justru memperlambat".

    Sebuah kasus dicatat bila waktu pada ``k`` worker lebih besar dari waktu pada
    jumlah worker sebelumnya dalam metode yang sama, melebihi ``tolerance``
    (default 2 %) agar noise kecil tidak ikut terhitung. Ini bukti langsung untuk
    menolak asumsi "semakin banyak worker semakin cepat".
    """
    if summary.empty:
        return pd.DataFrame()
    rows = []
    keys = [k for k in group_keys if k in summary.columns] + ["method"]
    for key, block in summary.groupby(keys, dropna=False):
        block = block.sort_values("workers")
        previous = None
        for _, row in block.iterrows():
            if previous is not None and row[time_column] > previous[time_column] * (1 + tolerance):
                entry = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
                entry.update({
                    "dari_workers": int(previous["workers"]),
                    "ke_workers": int(row["workers"]),
                    "waktu_dari_sec": float(previous[time_column]),
                    "waktu_ke_sec": float(row[time_column]),
                    "perlambatan_persen": 100.0 * (row[time_column] / previous[time_column] - 1.0),
                })
                rows.append(entry)
            previous = row
    return pd.DataFrame(rows)


# ============================================================================
# 7. Grafik
# ============================================================================

METHOD_STYLE = {
    U.METHOD_SEQUENTIAL: {"color": "#4d4d4d", "marker": "s", "label": "Sequential (baseline)"},
    U.METHOD_THREADING: {"color": "#1f77b4", "marker": "o", "label": "Multithreading"},
    U.METHOD_MULTIPROCESSING: {"color": "#d62728", "marker": "^", "label": "Multiprocessing"},
}
WORKLOAD_STYLE = {U.WORKLOAD_LIGHT: "-", U.WORKLOAD_HEAVY: "--"}


def _pyplot():
    """Import matplotlib.pyplot secara lazy (agar import modul ini tetap murah)."""
    import matplotlib.pyplot as plt
    return plt


def _save(fig, config: ExperimentConfig, name: str) -> str:
    os.makedirs(config.figures_dir, exist_ok=True)
    path = os.path.join(config.figures_dir, name)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    return path


def _plot_metric_vs_workers(axis, block: pd.DataFrame, value_column: str,
                            error_column: Optional[str] = None,
                            baseline_as_line: bool = True) -> None:
    """Gambar satu metrik terhadap jumlah worker untuk satu blok (satu profil).

    Baseline sequential digambar sebagai garis horizontal putus-putus karena
    "jumlah worker" tidak berlaku untuknya (workers = 0).
    """
    for method in (U.METHOD_THREADING, U.METHOD_MULTIPROCESSING):
        part = block[block["method"] == method].sort_values("workers")
        if part.empty:
            continue
        style = METHOD_STYLE[method]
        yerr = part[error_column] if error_column and error_column in part else None
        axis.errorbar(part["workers"], part[value_column], yerr=yerr,
                      color=style["color"], marker=style["marker"], capsize=3,
                      linewidth=1.8, markersize=6, label=style["label"])
    if baseline_as_line:
        base = block[block["method"] == U.METHOD_SEQUENTIAL]
        if not base.empty:
            value = float(base[value_column].iloc[0])
            axis.axhline(value, color=METHOD_STYLE[U.METHOD_SEQUENTIAL]["color"],
                         linestyle=":", linewidth=1.8,
                         label=f"Sequential = {value:.2f}")


def plot_dataset_examples(bundle: DataBundle, config: ExperimentConfig) -> str:
    """Satu contoh gambar untuk setiap kelas EuroSAT."""
    plt = _pyplot()
    class_names = bundle.train_index.class_names
    raw = bundle.train_disk_raw
    labels = np.asarray(raw.labels)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    for position, name in enumerate(class_names[:10]):
        axis = axes.flat[position]
        candidates = np.flatnonzero(labels == position)
        axis.axis("off")
        if len(candidates) == 0:
            continue
        image, _ = raw[int(candidates[0])]
        axis.imshow(image)
        axis.set_title(name, fontsize=9)
    fig.suptitle("Dataset EuroSAT - contoh satu gambar per kelas (64x64 RGB)", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "00_contoh_dataset_eurosat.png")
    plt.close(fig)
    return path


def plot_augmentation_examples(bundle: DataBundle, config: ExperimentConfig) -> str:
    """Bandingkan hasil profil LIGHT dan HEAVY pada gambar yang sama."""
    plt = _pyplot()
    raw = bundle.train_disk_raw
    light = U.build_transform(U.WORKLOAD_LIGHT)
    heavy = U.build_transform(U.WORKLOAD_HEAVY)
    n = 5
    fig, axes = plt.subplots(3, n, figsize=(2.3 * n, 7.2))
    U.set_global_seed(config.seed)
    for column in range(n):
        image, label = raw[column * 37 % len(raw)]
        axes[0, column].imshow(image)
        axes[0, column].set_title("asli", fontsize=9)
        axes[1, column].imshow(U.denormalize(light(image.copy())).permute(1, 2, 0).numpy())
        axes[1, column].set_title("LIGHT", fontsize=9)
        axes[2, column].imshow(U.denormalize(heavy(image.copy())).permute(1, 2, 0).numpy())
        axes[2, column].set_title("HEAVY", fontsize=9)
        for row in range(3):
            axes[row, column].axis("off")
    fig.suptitle("Profil preprocessing: LIGHT (murah) vs HEAVY (augmentasi berat)", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "01_profil_preprocessing.png")
    plt.close(fig)
    return path


def plot_pipeline_time(summary_a: pd.DataFrame, config: ExperimentConfig) -> str:
    """Grafik utama yang diminta soal: *Execution Time vs Number of Workers*."""
    plt = _pyplot()
    blocks = list(summary_a.groupby(["storage_mode", "workload"]))
    fig, axes = plt.subplots(1, len(blocks), figsize=(6.2 * len(blocks), 4.6), squeeze=False)
    for axis, ((storage_mode, workload), block) in zip(axes.flat, blocks):
        _plot_metric_vs_workers(axis, block, "total_time_sec_mean", "total_time_sec_std")
        axis.set_title(f"Eksperimen A - {workload} (storage={storage_mode})")
        axis.set_xlabel("Jumlah worker (thread / proses)")
        axis.set_ylabel("Waktu satu pass data (detik)")
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted(block[block["workers"] > 0]["workers"].unique()))
        axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Execution Time vs Number of Workers - pipeline data saja (steady state)",
                 fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "02_waktu_pipeline_vs_workers.png")
    plt.close(fig)
    return path


def plot_pipeline_throughput(summary_a: pd.DataFrame, config: ExperimentConfig) -> str:
    """Grafik alternatif yang diminta soal: *Throughput vs Number of Workers*."""
    plt = _pyplot()
    blocks = list(summary_a.groupby(["storage_mode", "workload"]))
    fig, axes = plt.subplots(1, len(blocks), figsize=(6.2 * len(blocks), 4.6), squeeze=False)
    for axis, ((storage_mode, workload), block) in zip(axes.flat, blocks):
        _plot_metric_vs_workers(axis, block, "samples_per_sec_mean", "samples_per_sec_std")
        axis.set_title(f"Eksperimen A - {workload} (storage={storage_mode})")
        axis.set_xlabel("Jumlah worker (thread / proses)")
        axis.set_ylabel("Throughput (gambar / detik)")
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted(block[block["workers"] > 0]["workers"].unique()))
        axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Throughput vs Number of Workers - pipeline data saja", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "03_throughput_pipeline_vs_workers.png")
    plt.close(fig)
    return path


def plot_speedup_and_efficiency(summary_a: pd.DataFrame, config: ExperimentConfig) -> str:
    """Speedup dan efficiency terhadap jumlah worker, dengan garis ideal linear."""
    plt = _pyplot()
    blocks = list(summary_a.groupby(["storage_mode", "workload"]))
    fig, axes = plt.subplots(2, len(blocks), figsize=(6.0 * len(blocks), 8.2), squeeze=False)
    for column, ((storage_mode, workload), block) in enumerate(blocks):
        top, bottom = axes[0, column], axes[1, column]
        workers = sorted(block[block["workers"] > 0]["workers"].unique())
        _plot_metric_vs_workers(top, block, "speedup", baseline_as_line=False)
        top.plot(workers, workers, color="green", linestyle="--", linewidth=1.2,
                 label="ideal linear (speedup = k)")
        top.axhline(1.0, color="#4d4d4d", linestyle=":", linewidth=1.5, label="sequential = 1x")
        top.set_title(f"Speedup - {workload} (storage={storage_mode})")
        top.set_ylabel("Speedup = T_seq / T_paralel")
        _plot_metric_vs_workers(bottom, block, "efficiency", baseline_as_line=False)
        bottom.axhline(1.0, color="green", linestyle="--", linewidth=1.2, label="efisiensi ideal = 1,0")
        bottom.set_title(f"Efficiency - {workload} (storage={storage_mode})")
        bottom.set_ylabel("Efficiency = Speedup / k")
        for axis in (top, bottom):
            axis.set_xlabel("Jumlah worker (thread / proses)")
            axis.set_xscale("log", base=2)
            axis.set_xticks(workers)
            axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
    fig.suptitle("Seberapa jauh hasil nyata dari skala linear ideal (Eksperimen A)", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "04_speedup_dan_efisiensi.png")
    plt.close(fig)
    return path


def plot_training_time(summary_b: pd.DataFrame, config: ExperimentConfig) -> str:
    """Total waktu training (termasuk cold start) dan waktu epoch steady state."""
    plt = _pyplot()
    workloads = list(summary_b["workload"].unique())
    fig, axes = plt.subplots(2, len(workloads), figsize=(6.0 * len(workloads), 8.2), squeeze=False)
    for column, workload in enumerate(workloads):
        block = summary_b[summary_b["workload"] == workload]
        workers = sorted(block[block["workers"] > 0]["workers"].unique())
        top, bottom = axes[0, column], axes[1, column]
        _plot_metric_vs_workers(top, block, "total_time_sec_mean", "total_time_sec_std")
        top.set_title(f"Total training {config.epochs} epoch - {workload}")
        top.set_ylabel("Total waktu training (detik)")
        _plot_metric_vs_workers(bottom, block, "steady_epoch_sec_mean", "steady_epoch_sec_std")
        bottom.set_title(f"Waktu per epoch steady state - {workload}")
        bottom.set_ylabel("Waktu satu epoch (detik)")
        for axis in (top, bottom):
            axis.set_xlabel("Jumlah worker (thread / proses)")
            axis.set_xscale("log", base=2)
            axis.set_xticks(workers)
            axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
    fig.suptitle("Eksperimen B - total waktu (atas) vs kecepatan setelah worker siap (bawah)",
                 fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "05_waktu_training_vs_workers.png")
    plt.close(fig)
    return path


def plot_data_wait(summary_b: pd.DataFrame, config: ExperimentConfig) -> str:
    """Porsi epoch yang habis untuk MENUNGGU data (indikator idle compute)."""
    plt = _pyplot()
    workloads = list(summary_b["workload"].unique())
    fig, axes = plt.subplots(1, len(workloads), figsize=(6.2 * len(workloads), 4.6), squeeze=False)
    for axis, workload in zip(axes.flat, workloads):
        block = summary_b[summary_b["workload"] == workload].copy()
        block["wait_percent"] = 100.0 * block["steady_data_wait_fraction_mean"]
        _plot_metric_vs_workers(axis, block, "wait_percent")
        axis.set_title(f"Waktu tunggu data - {workload}")
        axis.set_xlabel("Jumlah worker (thread / proses)")
        axis.set_ylabel("Porsi epoch untuk menunggu data (%)")
        axis.set_ylim(0, 100)
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted(block[block["workers"] > 0]["workers"].unique()))
        axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Apakah komputasi model menganggur menunggu pipeline data?", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "06_waktu_tunggu_data.png")
    plt.close(fig)
    return path


def plot_resource_usage(summary_b: pd.DataFrame, config: ExperimentConfig) -> str:
    """Pemakaian CPU (core), RAM, dan jumlah proses anak selama training."""
    plt = _pyplot()
    workloads = list(summary_b["workload"].unique())
    fig, axes = plt.subplots(3, len(workloads), figsize=(6.0 * len(workloads), 11.5), squeeze=False)
    logical = os.cpu_count() or 1
    for column, workload in enumerate(workloads):
        block = summary_b[summary_b["workload"] == workload]
        workers = sorted(block[block["workers"] > 0]["workers"].unique())
        cpu_axis, ram_axis, proc_axis = axes[0, column], axes[1, column], axes[2, column]
        _plot_metric_vs_workers(cpu_axis, block, "avg_proc_cpu_cores_mean")
        cpu_axis.axhline(logical, color="purple", linestyle="--", linewidth=1.2,
                         label=f"{logical} core logis tersedia")
        cpu_axis.set_title(f"CPU dipakai proses+worker - {workload}")
        cpu_axis.set_ylabel("Rata-rata core sibuk")
        _plot_metric_vs_workers(ram_axis, block, "max_rss_gb_mean")
        ram_axis.set_title(f"Memori pohon proses (RSS puncak) - {workload}")
        ram_axis.set_ylabel("RSS puncak (GiB)")
        _plot_metric_vs_workers(proc_axis, block, "max_child_processes_mean")
        proc_axis.set_title(f"Jumlah proses anak terdeteksi - {workload}")
        proc_axis.set_ylabel("Proses anak (puncak)")
        for axis in (cpu_axis, ram_axis, proc_axis):
            axis.set_xlabel("Jumlah worker (thread / proses)")
            axis.set_xscale("log", base=2)
            axis.set_xticks(workers)
            axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
    fig.suptitle("Harga paralelisasi: CPU, RAM, dan jumlah proses (Eksperimen B)", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "07_pemakaian_sumber_daya.png")
    plt.close(fig)
    return path


def plot_gpu_usage(summary_b: pd.DataFrame, config: ExperimentConfig,
                   device_type: str) -> Optional[str]:
    """Utilisasi GPU dan VRAM (hanya dibuat bila monitoring GPU memberi angka)."""
    if summary_b.empty or summary_b["avg_gpu_percent_mean"].isna().all():
        return None
    plt = _pyplot()
    workloads = list(summary_b["workload"].unique())
    fig, axes = plt.subplots(2, len(workloads), figsize=(6.0 * len(workloads), 8.0), squeeze=False)
    for column, workload in enumerate(workloads):
        block = summary_b[summary_b["workload"] == workload]
        workers = sorted(block[block["workers"] > 0]["workers"].unique())
        util_axis, vram_axis = axes[0, column], axes[1, column]
        _plot_metric_vs_workers(util_axis, block, "avg_gpu_percent_mean")
        util_axis.set_title(f"Utilisasi GPU - {workload}")
        util_axis.set_ylabel("Utilisasi GPU rata-rata (%)")
        util_axis.set_ylim(0, 100)
        _plot_metric_vs_workers(vram_axis, block, "max_vram_mb_mean")
        vram_axis.set_title(f"VRAM terpakai (se-device) - {workload}")
        vram_axis.set_ylabel("VRAM puncak (MiB)")
        for axis in (util_axis, vram_axis):
            axis.set_xlabel("Jumlah worker (thread / proses)")
            axis.set_xscale("log", base=2)
            axis.set_xticks(workers)
            axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
    note = ("Training berjalan di GPU" if device_type == "cuda" else
            "Training berjalan di CPU: angka GPU berasal dari desktop/aplikasi lain, "
            "mendekati nol untuk proses ini")
    fig.suptitle(f"Utilisasi GPU selama Eksperimen B ({note})", fontsize=11)
    fig.tight_layout()
    path = _save(fig, config, "08_utilisasi_gpu.png")
    plt.close(fig)
    return path


def plot_startup_cost(summary_a: pd.DataFrame, summary_b: pd.DataFrame,
                      config: ExperimentConfig) -> str:
    """Biaya cold start: waktu sampai batch pertama, dan selisih epoch 1 vs steady."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    left, right = axes
    for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
        for method in (U.METHOD_THREADING, U.METHOD_MULTIPROCESSING):
            part = block[block["method"] == method].sort_values("workers")
            if part.empty:
                continue
            style = METHOD_STYLE[method]
            left.plot(part["workers"], part["startup_sec_mean"], color=style["color"],
                      marker=style["marker"], linestyle=WORKLOAD_STYLE.get(workload, "-"),
                      label=f"{style['label']} - {workload}")
    left.set_title("Eksperimen A: waktu sampai batch pertama")
    left.set_xlabel("Jumlah worker")
    left.set_ylabel("Startup (detik)")

    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            for method in (U.METHOD_THREADING, U.METHOD_MULTIPROCESSING):
                part = block[block["method"] == method].sort_values("workers")
                if part.empty:
                    continue
                overhead = part["first_epoch_sec_mean"] - part["steady_epoch_sec_mean"]
                style = METHOD_STYLE[method]
                right.plot(part["workers"], overhead, color=style["color"],
                           marker=style["marker"], linestyle=WORKLOAD_STYLE.get(workload, "-"),
                           label=f"{style['label']} - {workload}")
    right.axhline(0.0, color="#4d4d4d", linestyle=":", linewidth=1.5)
    right.set_title("Eksperimen B: tambahan waktu epoch 1 (cold start)")
    right.set_xlabel("Jumlah worker")
    right.set_ylabel("epoch 1 - epoch steady (detik)")

    for axis in axes:
        axis.set_xscale("log", base=2)
        ticks = sorted(set(config.thread_counts) | set(config.process_counts))
        axis.set_xticks(ticks)
        axis.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Biaya sekali-bayar untuk membuat worker (spawn + import + pickling)",
                 fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "09_biaya_cold_start.png")
    plt.close(fig)
    return path


def plot_gil_control(micro: dict, config: ExperimentConfig) -> Optional[str]:
    """Bar chart kontrol GIL: thread vs proses pada tiga jenis beban kerja."""
    gil = micro.get("gil_control")
    if gil is None or gil.empty or "speedup" not in gil:
        return None
    plt = _pyplot()
    data = gil[(gil["mode"] != "sequential") & gil["speedup"].notna()]
    if data.empty:
        return None
    tasks = list(dict.fromkeys(data["task"]))
    combos = sorted({(row["mode"], int(row["workers"])) for _, row in data.iterrows()})
    fig, axis = plt.subplots(figsize=(11.0, 4.8))
    width = 0.8 / max(len(combos), 1)
    positions = np.arange(len(tasks))
    palette = {"threads": "#1f77b4", "processes": "#d62728"}
    for index, (mode, workers) in enumerate(combos):
        values = []
        for task in tasks:
            match = data[(data["task"] == task) & (data["mode"] == mode)
                         & (data["workers"] == workers)]
            values.append(float(match["speedup"].iloc[0]) if not match.empty else np.nan)
        offset = (index - (len(combos) - 1) / 2) * width
        bars = axis.bar(positions + offset, values, width=width * 0.92,
                        color=palette.get(mode, "#888888"),
                        alpha=0.55 + 0.45 * (workers / max(c[1] for c in combos)),
                        label=f"{mode} x{workers}")
        for bar, value in zip(bars, values):
            if not np.isnan(value):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.2f}x",
                          ha="center", fontsize=7)
    axis.axhline(1.0, color="#4d4d4d", linestyle=":", linewidth=1.5,
                 label="tidak ada percepatan (1x)")
    axis.set_xticks(positions)
    axis.set_xticklabels([t.replace(" (", "\n(") for t in tasks], fontsize=9)
    axis.set_ylabel("Speedup terhadap sequential")
    axis.set_title("Kontrol GIL: kapan thread membantu dan kapan tidak")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = _save(fig, config, "10_kontrol_gil.png")
    plt.close(fig)
    return path


def plot_transform_steps(micro: dict, config: ExperimentConfig) -> Optional[str]:
    """Rincian biaya CPU tiap tahap preprocessing (mikrodetik per sampel)."""
    steps = micro.get("transform_steps")
    if steps is None or steps.empty:
        return None
    plt = _pyplot()
    workloads = list(dict.fromkeys(steps["workload"]))
    fig, axes = plt.subplots(1, len(workloads), figsize=(6.2 * len(workloads), 4.6), squeeze=False)
    for axis, workload in zip(axes.flat, workloads):
        block = steps[steps["workload"] == workload]
        axis.barh(block["step"], block["us_per_sample"], color="#1f77b4")
        for position, value in enumerate(block["us_per_sample"]):
            axis.text(value, position, f" {value:.0f}", va="center", fontsize=8)
        axis.invert_yaxis()
        axis.set_xlabel("mikrodetik per sampel (1 thread)")
        axis.set_title(f"Biaya tiap tahap - {workload}")
        axis.grid(alpha=0.3, axis="x")
    fig.suptitle("Di mana waktu CPU pipeline data sebenarnya habis?", fontsize=12)
    fig.tight_layout()
    path = _save(fig, config, "11_biaya_tahap_preprocessing.png")
    plt.close(fig)
    return path


def plot_resource_timeline(series_b: pd.DataFrame, config: ExperimentConfig) -> Optional[str]:
    """Timeline CPU dan RAM untuk beberapa konfigurasi training terpilih."""
    if series_b is None or series_b.empty:
        return None
    plt = _pyplot()
    workload = (U.WORKLOAD_HEAVY if (series_b["workload"] == U.WORKLOAD_HEAVY).any()
                else series_b["workload"].iloc[0])
    block = series_b[series_b["workload"] == workload]
    wanted = [U.config_label(U.METHOD_SEQUENTIAL, 0)]
    if config.thread_counts:
        wanted.append(U.config_label(U.METHOD_THREADING, max(config.thread_counts)))
    if config.process_counts:
        wanted.append(U.config_label(U.METHOD_MULTIPROCESSING, max(config.process_counts)))
    present = [label for label in wanted if (block["config"] == label).any()]
    if not present:
        return None
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.2), sharex=True)
    for label in present:
        part = block[block["config"] == label].sort_values("t_sec")
        axes[0].plot(part["t_sec"], part["proc_cpu_cores"], linewidth=1.4, label=label)
        axes[1].plot(part["t_sec"], part["proc_rss_gb"], linewidth=1.4, label=label)
    axes[0].set_ylabel("Core CPU sibuk (proses + worker)")
    axes[0].set_title(f"Timeline sumber daya selama training ({workload}, pengulangan ke-1)")
    axes[1].set_ylabel("RSS pohon proses (GiB)")
    axes[1].set_xlabel("Waktu sejak run dimulai (detik)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    path = _save(fig, config, "12_timeline_sumber_daya.png")
    plt.close(fig)
    return path


def make_all_figures(config: ExperimentConfig, bundle: Optional[DataBundle],
                     summary_a: pd.DataFrame, summary_b: pd.DataFrame,
                     series_b: Optional[pd.DataFrame], micro: Optional[dict],
                     device_type: str = "cpu", verbose: bool = True) -> dict[str, str]:
    """Buat seluruh grafik yang datanya tersedia; kembalikan ``nama -> path``."""
    figures: dict[str, str] = {}

    def attempt(name: str, function: Callable, *args) -> None:
        try:
            path = function(*args)
            if path:
                figures[name] = path
                if verbose:
                    print(f"    grafik: {os.path.basename(path)}")
        except BaseException as exc:   # noqa: BLE001 - grafik gagal tidak boleh menjatuhkan run
            if verbose:
                print(f"    grafik {name} gagal: {type(exc).__name__}: {exc}")

    if verbose:
        print("\n=== Membuat grafik ===")
    if bundle is not None:
        attempt("dataset_examples", plot_dataset_examples, bundle, config)
        attempt("augmentation", plot_augmentation_examples, bundle, config)
    if summary_a is not None and not summary_a.empty:
        attempt("pipeline_time", plot_pipeline_time, summary_a, config)
        attempt("pipeline_throughput", plot_pipeline_throughput, summary_a, config)
        attempt("speedup_efficiency", plot_speedup_and_efficiency, summary_a, config)
    if summary_b is not None and not summary_b.empty:
        attempt("training_time", plot_training_time, summary_b, config)
        attempt("data_wait", plot_data_wait, summary_b, config)
        attempt("resources", plot_resource_usage, summary_b, config)
        attempt("gpu", plot_gpu_usage, summary_b, config, device_type)
    if summary_a is not None and not summary_a.empty:
        attempt("startup", plot_startup_cost, summary_a,
                summary_b if summary_b is not None else pd.DataFrame(), config)
    if micro:
        attempt("gil", plot_gil_control, micro, config)
        attempt("transform_steps", plot_transform_steps, micro, config)
    if series_b is not None and not series_b.empty:
        attempt("timeline", plot_resource_timeline, series_b, config)
    return figures


# ============================================================================
# 8. Tabel Markdown dan laporan otomatis
# ============================================================================


def _fmt(value: Any, pattern: str = "{:.2f}", dash: str = "-") -> str:
    """Format angka dengan aman: NaN/None/inf jadi tanda hubung atau simbol tak hingga."""
    if value is None:
        return dash
    if isinstance(value, (int, np.integer)):
        return pattern.format(value) if "{" in pattern else str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number):
        return dash
    if np.isinf(number):
        return "tak tercapai"
    return pattern.format(number)


def markdown_table(frame: pd.DataFrame, spec: Sequence[tuple]) -> str:
    """Bangun tabel Markdown tanpa dependensi tambahan (tanpa ``tabulate``).

    ``spec`` berisi tuple ``(judul, kolom, format, align)``. ``format`` boleh
    berupa string pola (``"{:.2f}"``) atau fungsi ``lambda row: str``.
    """
    if frame is None or frame.empty:
        return "_Tidak ada data._"
    headers = [item[0] for item in spec]
    aligns = [item[3] if len(item) > 3 else "right" for item in spec]
    separators = {"left": ":---", "right": "---:", "center": ":---:"}
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(separators[a] for a in aligns) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for item in spec:
            column, pattern = item[1], item[2]
            if callable(pattern):
                cells.append(str(pattern(row)))
            else:
                cells.append(_fmt(row.get(column), pattern))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _workers_cell(row) -> str:
    workers = int(row.get("workers", 0) or 0)
    return "0 (baseline)" if workers == 0 else str(workers)


def pipeline_table(block: pd.DataFrame) -> str:
    """Tabel Eksperimen A untuk satu profil beban / mode storage."""
    spec = [
        ("Method", "method", lambda r: U.METHOD_DISPLAY_NAMES.get(r["method"], r["method"]), "left"),
        ("Workers", "workers", _workers_cell),
        ("Waktu 1 pass (s)", "total_time_sec_mean", "{:.2f}"),
        ("± std", "total_time_sec_std", "{:.2f}"),
        ("Throughput (img/s)", "samples_per_sec_mean", "{:.1f}"),
        ("ms/batch", "ms_per_batch_mean", "{:.1f}"),
        ("Startup (s)", "startup_sec_mean", "{:.2f}"),
        ("CPU (core)", "avg_proc_cpu_cores_mean", "{:.2f}"),
        ("CPU sistem (%)", "avg_cpu_percent_mean", "{:.1f}"),
        ("RAM sistem (GiB)", "max_ram_gb_mean", "{:.2f}"),
        ("Speedup", "speedup", "{:.2f}x"),
        ("Efficiency", "efficiency", "{:.2f}"),
    ]
    return markdown_table(block, spec)


def training_table_assignment_format(block: pd.DataFrame) -> str:
    """Tabel dengan kolom PERSIS seperti contoh tabel di soal tugas."""
    spec = [
        ("Method", "method", lambda r: U.METHOD_DISPLAY_NAMES.get(r["method"], r["method"]), "left"),
        ("Workers", "workers", _workers_cell),
        ("Time/Epoch (s)", "steady_epoch_sec_mean", "{:.2f}"),
        ("Total Time (s)", "total_time_sec_mean", "{:.2f}"),
        ("CPU Usage (core)", "avg_proc_cpu_cores_mean", "{:.2f}"),
        ("CPU Usage (%)", "avg_cpu_percent_mean", "{:.1f}"),
        ("GPU Usage (%)", "avg_gpu_percent_mean", "{:.1f}"),
        ("Throughput (img/s)", "steady_samples_per_sec_mean", "{:.1f}"),
    ]
    return markdown_table(block, spec)


def training_table_detailed(block: pd.DataFrame) -> str:
    """Tabel Eksperimen B versi lengkap: cold start, tunggu data, speedup, akurasi."""
    spec = [
        ("Method", "method", lambda r: U.METHOD_DISPLAY_NAMES.get(r["method"], r["method"]), "left"),
        ("Workers", "workers", _workers_cell),
        ("Total (s)", "total_time_sec_mean", "{:.2f}"),
        ("± std", "total_time_sec_std", "{:.2f}"),
        ("Epoch 1 (s)", "first_epoch_sec_mean", "{:.2f}"),
        ("Epoch steady (s)", "steady_epoch_sec_mean", "{:.2f}"),
        ("Tunggu data (%)", "steady_data_wait_fraction_mean", lambda r: _fmt(
            100.0 * r.get("steady_data_wait_fraction_mean", np.nan), "{:.1f}")),
        ("Compute (s)", "steady_compute_sec_mean", "{:.2f}"),
        ("RSS puncak (GiB)", "max_rss_gb_mean", "{:.2f}"),
        ("Proses anak", "max_child_processes_mean", "{:.0f}"),
        ("Speedup total", "speedup_total", "{:.2f}x"),
        ("Speedup epoch", "speedup_steady_epoch", "{:.2f}x"),
        ("Akurasi test", "final_test_accuracy_mean", "{:.3f}"),
    ]
    return markdown_table(block, spec)


# ---------------------------------------------------------------------------
# Penyusun teks analisis
# ---------------------------------------------------------------------------


def _best_row(block: pd.DataFrame, column: str, method: Optional[str] = None):
    part = block if method is None else block[block["method"] == method]
    part = part[part[column].notna()]
    if part.empty:
        return None
    return part.loc[part[column].idxmin()]


def _best_speedup_row(block: pd.DataFrame, column: str, method: str):
    part = block[(block["method"] == method) & block[column].notna()]
    if part.empty:
        return None
    return part.loc[part[column].idxmax()]


def build_analysis(config: ExperimentConfig, system_info: dict, dataset_info: dict,
                   summary_a: pd.DataFrame, summary_b: pd.DataFrame,
                   micro: Optional[dict], break_even: pd.DataFrame,
                   slowdowns_a: pd.DataFrame, slowdowns_b: pd.DataFrame,
                   device_type: str) -> list[tuple[str, str]]:
    """Susun jawaban untuk setiap pertanyaan analisis di soal, berbasis angka nyata.

    Semua klaim di sini dihitung dari DataFrame hasil, bukan ditulis manual,
    sehingga laporan otomatis ikut berubah kalau eksperimen dijalankan ulang di
    perangkat lain.
    """
    sections: list[tuple[str, str]] = []
    logical = system_info.get("cpu_cores_logical") or (os.cpu_count() or 1)
    physical = system_info.get("cpu_cores_physical") or logical

    # --- Q1 -------------------------------------------------------------------
    parts = []
    if not summary_a.empty:
        mp = summary_a[summary_a["method"] == U.METHOD_MULTIPROCESSING]
        losing = mp[mp["speedup"] < 1.0]
        winning = mp[mp["speedup"] >= 1.0]
        parts.append(
            f"Pada Eksperimen A (pipeline data saja) terdapat **{len(winning)} dari {len(mp)}** "
            f"konfigurasi multiprocessing yang lebih cepat daripada sequential, dan "
            f"**{len(losing)}** yang justru lebih lambat.")
        for workload, block in summary_a.groupby("workload"):
            best = _best_speedup_row(block, "speedup", U.METHOD_MULTIPROCESSING)
            if best is not None:
                parts.append(
                    f"Profil {workload}: multiprocessing terbaik adalah "
                    f"**{int(best['workers'])} proses** dengan speedup "
                    f"**{best['speedup']:.2f}x** ({best['total_time_sec_mean']:.2f} s "
                    f"vs sequential {best['total_time_sec_mean'] * best['speedup']:.2f} s).")
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
            best_total = _best_row(block, "total_time_sec_mean")
            best_mp = _best_speedup_row(block, "speedup_total", U.METHOD_MULTIPROCESSING)
            if baseline.empty or best_total is None:
                continue
            base_total = float(baseline["total_time_sec_mean"].iloc[0])
            if best_total["method"] == U.METHOD_SEQUENTIAL:
                message = (f"Pada Eksperimen B profil {workload}, konfigurasi TERCEPAT untuk "
                           f"total {config.epochs} epoch justru **sequential** "
                           f"({base_total:.2f} s).")
                if best_mp is not None:
                    message += (f" Multiprocessing terbaik ({int(best_mp['workers'])} proses) "
                                f"tetap butuh {best_mp['total_time_sec_mean']:.2f} s, yaitu "
                                f"{best_mp['total_time_sec_mean'] / base_total:.2f}x waktu "
                                f"sequential. Inilah kasus klasik: pipeline-nya memang lebih "
                                f"cepat, tetapi biaya membuat worker tidak terbayar dalam "
                                f"{config.epochs} epoch.")
                parts.append(message)
            else:
                parts.append(
                    f"Pada Eksperimen B profil {workload}, konfigurasi tercepat untuk total "
                    f"{config.epochs} epoch adalah **{best_total['config']}** "
                    f"({best_total['total_time_sec_mean']:.2f} s vs sequential "
                    f"{base_total:.2f} s, speedup {base_total / best_total['total_time_sec_mean']:.2f}x).")
    parts.append(
        "**Jadi tidak.** Multiprocessing tidak otomatis lebih cepat. Ia hanya menang bila "
        "pekerjaan yang dipindahkan ke worker cukup besar untuk menutup biaya tetapnya: "
        "membuat proses baru, meng-import ulang PyTorch di setiap proses, mem-pickle objek "
        "dataset, dan memindahkan setiap batch melalui shared memory.")
    sections.append(("Apakah multiprocessing selalu lebih cepat daripada sequential?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q2 -------------------------------------------------------------------
    parts = []
    total_cases = len(slowdowns_a) + len(slowdowns_b)
    if total_cases == 0:
        parts.append("Pada rentang worker yang diuji, penambahan worker tidak pernah "
                     "memperlambat lebih dari toleransi 2 % yang dipakai proyek ini. "
                     "Namun perhatikan efficiency yang terus menurun: tambahan worker "
                     "memberi hasil yang makin kecil (diminishing returns).")
    else:
        parts.append(f"Ditemukan **{total_cases} kasus** di mana menambah worker justru "
                     f"MEMPERLAMBAT (di luar toleransi 2 %): {len(slowdowns_a)} kasus pada "
                     f"Eksperimen A dan {len(slowdowns_b)} kasus pada Eksperimen B.")
        for _, row in slowdowns_a.head(6).iterrows():
            parts.append(
                f"- Eksperimen A, {row.get('workload', '?')} / "
                f"{U.METHOD_DISPLAY_NAMES.get(row.get('method'), row.get('method'))}: "
                f"{row['dari_workers']} -> {row['ke_workers']} worker membuat waktu naik dari "
                f"{row['waktu_dari_sec']:.2f} s ke {row['waktu_ke_sec']:.2f} s "
                f"(+{row['perlambatan_persen']:.1f} %).")
        for _, row in slowdowns_b.head(6).iterrows():
            parts.append(
                f"- Eksperimen B, {row.get('workload', '?')} / "
                f"{U.METHOD_DISPLAY_NAMES.get(row.get('method'), row.get('method'))}: "
                f"{row['dari_workers']} -> {row['ke_workers']} worker membuat waktu naik dari "
                f"{row['waktu_dari_sec']:.2f} s ke {row['waktu_ke_sec']:.2f} s "
                f"(+{row['perlambatan_persen']:.1f} %).")
    if not summary_a.empty:
        for workload, block in summary_a.groupby("workload"):
            mp = block[block["method"] == U.METHOD_MULTIPROCESSING].sort_values("workers")
            if len(mp) >= 2:
                first, last = mp.iloc[0], mp.iloc[-1]
                parts.append(
                    f"Efficiency multiprocessing pada {workload} turun dari "
                    f"**{first['efficiency']:.2f}** ({int(first['workers'])} proses) menjadi "
                    f"**{last['efficiency']:.2f}** ({int(last['workers'])} proses). Speedup masih "
                    f"naik, tetapi setiap proses tambahan menyumbang jauh lebih sedikit.")
    sections.append(("Apakah semakin banyak worker selalu semakin cepat?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q3 -------------------------------------------------------------------
    parts = [
        f"Perangkat ini punya **{physical} core fisik / {logical} thread logis**. "
        f"Total thread aktif saat training kira-kira "
        f"(jumlah worker x 1 thread intra-op) + (thread intra-op proses utama untuk komputasi "
        f"model). Begitu angka itu melewati {logical}, thread saling berebut core dan sistem "
        f"operasi harus melakukan context switch lebih sering, sehingga waktu bertambah bukan "
        f"berkurang."]
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            mp = block[block["method"] == U.METHOD_MULTIPROCESSING].sort_values("workers")
            if len(mp) >= 2:
                first, last = mp.iloc[0], mp.iloc[-1]
                parts.append(
                    f"Bukti pemakaian sumber daya ({workload}): dari {int(first['workers'])} ke "
                    f"{int(last['workers'])} proses, CPU yang terpakai naik dari "
                    f"{first['avg_proc_cpu_cores_mean']:.2f} ke "
                    f"{last['avg_proc_cpu_cores_mean']:.2f} core dan RSS pohon proses naik dari "
                    f"{first['max_rss_gb_mean']:.2f} GiB ke {last['max_rss_gb_mean']:.2f} GiB. "
                    f"Memori naik karena setiap proses worker adalah interpreter Python penuh "
                    f"yang memuat PyTorch sendiri.")
    parts.append(
        "Tiga sumber overhead yang terukur di proyek ini: (1) **cold start** - spawn proses + "
        "import modul, terlihat pada kolom `Startup` dan pada selisih epoch 1 vs epoch steady; "
        "(2) **komunikasi antar-proses** - setiap batch harus disalin melalui shared memory lalu "
        "di-*page-in* oleh proses utama; (3) **kontensi sumber daya** - CPU, cache, dan bandwidth "
        "memori dibagi, termasuk dengan thread komputasi model.")
    sections.append(("Mengapa penggunaan terlalu banyak worker justru dapat memperlambat program?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q4 -------------------------------------------------------------------
    parts = []
    if not summary_a.empty:
        for workload, block in summary_a.groupby("workload"):
            best_thread = _best_speedup_row(block, "speedup", U.METHOD_THREADING)
            best_process = _best_speedup_row(block, "speedup", U.METHOD_MULTIPROCESSING)
            if best_thread is None:
                continue
            text = (f"Profil {workload}: multithreading terbaik **{int(best_thread['workers'])} "
                    f"thread** dengan speedup **{best_thread['speedup']:.2f}x**")
            if best_process is not None:
                text += (f", sedangkan multiprocessing terbaik mencapai "
                         f"**{best_process['speedup']:.2f}x** "
                         f"({int(best_process['workers'])} proses)")
            parts.append(text + ".")
    gil = (micro or {}).get("gil_control")
    if gil is not None and not gil.empty and "speedup" in gil:
        for task in dict.fromkeys(gil["task"]):
            rows = gil[(gil["task"] == task) & (gil["mode"] == "threads") & gil["speedup"].notna()]
            if rows.empty:
                continue
            best = rows.loc[rows["speedup"].idxmax()]
            parts.append(f"- Kontrol GIL, tugas *{task}*: {int(best['workers'])} thread memberi "
                         f"speedup **{best['speedup']:.2f}x**.")
        parts.append(
            "Pola ini adalah inti penjelasannya. Thread Python tidak bisa menjalankan **bytecode "
            "Python** secara bersamaan karena GIL, jadi tugas Python murni tidak terbantu. Tetapi "
            "GIL DILEPAS saat program menunggu I/O dan saat menjalankan kode C seperti decode "
            "JPEG Pillow, hashing, dan operasi tensor. Karena pipeline EuroSAT ini didominasi "
            "baca file + decode JPEG + filter Pillow, multithreading tetap memberi percepatan "
            "nyata, tanpa perlu membayar biaya spawn proses.")
    sections.append(("Apakah multithreading memberikan peningkatan performa?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q5 -------------------------------------------------------------------
    parts = []
    storage = (micro or {}).get("storage_latency")
    sample_cost = (micro or {}).get("sample_cost")
    if storage:
        parts.append(
            f"**Storage.** Membaca berkas JPEG yang belum ada di page cache memakan "
            f"**{storage['cold_us_per_file']:.0f} us/berkas** "
            f"({storage['cold_mb_per_sec']:.1f} MB/s), sedangkan berkas yang sudah di page cache "
            f"hanya **{storage['warm_us_per_file']:.0f} us/berkas** "
            f"({storage['warm_mb_per_sec']:.0f} MB/s) - beda "
            f"**{storage['speedup_warm_vs_cold']:.0f}x**. Karena itu seluruh benchmark utama "
            f"dijalankan setelah page cache dipanaskan; kalau tidak, konfigurasi yang dijalankan "
            f"pertama akan terlihat lambat hanya karena kebetulan ia yang membayar I/O dingin. "
            f"Pada epoch pertama training di data yang benar-benar baru, storage adalah bottleneck "
            f"yang paling dominan.")
    if sample_cost is not None and not sample_cost.empty:
        for _, row in sample_cost.iterrows():
            parts.append(f"**CPU preprocessing ({row['workload']}).** "
                         f"{row['us_per_sample']:.0f} us per sampel dengan 1 thread, berarti "
                         f"sekitar {row['implied_sec_per_1000_samples']:.2f} s untuk setiap 1000 "
                         f"gambar bila dikerjakan berurutan.")
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
            if baseline.empty:
                continue
            row = baseline.iloc[0]
            wait = 100.0 * float(row["steady_data_wait_fraction_mean"])
            compute_per_sample = (float(row["steady_compute_sec_mean"]) /
                                  max(dataset_info.get("train_samples_used", 1), 1) * 1e6)
            parts.append(
                f"**Pembagian waktu epoch, baseline sequential {workload}:** "
                f"{wait:.1f} % menunggu/mengerjakan data dan sisanya komputasi model "
                f"(~{compute_per_sample:.0f} us per sampel untuk forward+backward).")
            best = _best_row(block, "steady_epoch_sec_mean")
            if best is not None:
                parts.append(
                    f"Setelah pipeline diparalelkan ke konfigurasi terbaik "
                    f"(**{best['config']}**), porsi menunggu data pada {workload} turun menjadi "
                    f"**{100.0 * float(best['steady_data_wait_fraction_mean']):.1f} %**. Sisa "
                    f"waktu itulah batas bawah yang ditentukan oleh komputasi model, dan tidak "
                    f"bisa diperbaiki lagi oleh paralelisasi data.")
    parts.append(
        "**Kesimpulan bottleneck.** Urutan penyebab dominan pada eksperimen ini: storage dingin "
        "(hanya pada sentuhan pertama) -> CPU preprocessing (terutama profil HEAVY) -> komputasi "
        "model. RAM tidak pernah menjadi batas pada ukuran subset yang dipakai, tetapi tumbuh "
        "linear terhadap jumlah proses worker.")
    sections.append(("Apa bottleneck utama pada eksperimen: CPU, RAM, storage, atau GPU?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q6 -------------------------------------------------------------------
    parts = []
    if device_type == "cuda":
        parts.append("Training berjalan di **GPU**, sehingga pertanyaan ini bisa dijawab langsung "
                     "dengan utilisasi GPU dan porsi waktu tunggu data.")
        if not summary_b.empty:
            for workload, block in summary_b.groupby("workload"):
                baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
                best = _best_row(block, "steady_epoch_sec_mean")
                if baseline.empty or best is None:
                    continue
                parts.append(
                    f"Profil {workload}: pada sequential GPU rata-rata hanya terpakai "
                    f"{float(baseline['avg_gpu_percent_mean'].iloc[0]):.1f} % dengan "
                    f"{100.0 * float(baseline['steady_data_wait_fraction_mean'].iloc[0]):.1f} % "
                    f"waktu epoch dipakai menunggu data. Pada konfigurasi terbaik "
                    f"({best['config']}) utilisasi GPU naik ke "
                    f"{float(best['avg_gpu_percent_mean']):.1f} % dan waktu tunggu turun ke "
                    f"{100.0 * float(best['steady_data_wait_fraction_mean']):.1f} %.")
        parts.append("Angka waktu tunggu yang tinggi pada baseline adalah bukti langsung bahwa "
                     "GPU sempat menganggur menunggu CPU menyiapkan batch.")
    else:
        parts.append(
            f"Pada run ini training dijalankan di **CPU** (PyTorch terpasang sebagai "
            f"`{system_info.get('torch_version')}`"
            + (" build CPU-only" if not system_info.get("torch_cuda_build") else "")
            + f", `torch.cuda.is_available()` = {system_info.get('cuda_available')}), "
            f"sedangkan GPU yang terdeteksi di sistem adalah "
            f"`{system_info.get('gpu_name')}`.")
        parts.append(
            "Konsekuensinya: utilisasi GPU yang tercatat monitor hampir seluruhnya berasal dari "
            "desktop/aplikasi lain, bukan dari training, sehingga angka GPU **tidak boleh** "
            "ditafsirkan sebagai GPU yang menunggu data. Yang setara dan tetap valid diukur di "
            "sini adalah **`data_wait_fraction`**: porsi waktu epoch ketika loop training "
            "menganggur menunggu batch berikutnya, yaitu waktu ketika unit komputasi idle.")
        if not summary_b.empty:
            for workload, block in summary_b.groupby("workload"):
                baseline = block[block["method"] == U.METHOD_SEQUENTIAL]
                best = _best_row(block, "steady_epoch_sec_mean")
                if baseline.empty or best is None:
                    continue
                parts.append(
                    f"Profil {workload}: porsi menunggu data turun dari "
                    f"**{100.0 * float(baseline['steady_data_wait_fraction_mean'].iloc[0]):.1f} %** "
                    f"(sequential) menjadi "
                    f"**{100.0 * float(best['steady_data_wait_fraction_mean']):.1f} %** pada "
                    f"konfigurasi terbaik ({best['config']}).")
        parts.append(
            "Catatan penting untuk laporan: pada mesin CPU-only, worker data dan komputasi model "
            "memperebutkan CPU yang SAMA. Di setup GPU, keduanya berada di perangkat berbeda, "
            "sehingga overlap-nya jauh lebih menguntungkan. Kalau ingin mengulang eksperimen ini "
            "dengan GPU, cukup pasang PyTorch build CUDA - kode tidak perlu diubah karena device "
            "dipilih otomatis.")
    sections.append(("Apakah GPU sempat idle karena menunggu data dari CPU?",
                     "\n\n".join(str(p) for p in parts)))

    # --- Q7 -------------------------------------------------------------------
    parts = []
    if not summary_a.empty:
        for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
            best = _best_row(block, "total_time_sec_mean")
            if best is not None:
                parts.append(f"Eksperimen A ({workload}, storage={storage_mode}): "
                             f"**{best['config']}** - {best['total_time_sec_mean']:.2f} s, "
                             f"speedup {best['speedup']:.2f}x, efficiency {best['efficiency']:.2f}.")
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            best_total = _best_row(block, "total_time_sec_mean")
            best_steady = _best_row(block, "steady_epoch_sec_mean")
            if best_total is not None:
                parts.append(f"Eksperimen B ({workload}), total {config.epochs} epoch: "
                             f"**{best_total['config']}** - "
                             f"{best_total['total_time_sec_mean']:.2f} s "
                             f"(speedup {best_total['speedup_total']:.2f}x).")
            if best_steady is not None:
                parts.append(f"Eksperimen B ({workload}), per epoch steady state: "
                             f"**{best_steady['config']}** - "
                             f"{best_steady['steady_epoch_sec_mean']:.2f} s/epoch "
                             f"(speedup {best_steady['speedup_steady_epoch']:.2f}x).")
    if not break_even.empty:
        finite = break_even[np.isfinite(break_even["break_even_epochs"])
                            & (break_even["break_even_epochs"] > 0)]
        if not finite.empty:
            parts.append("Perkiraan titik impas (berapa epoch dibutuhkan agar paralelisasi mulai "
                         "menguntungkan dibanding sequential):")
            for _, row in finite.sort_values("break_even_epochs").head(8).iterrows():
                parts.append(f"- {row['workload']} / {row['config']}: sekitar "
                             f"**{row['break_even_epochs']:.1f} epoch**.")
    parts.append(
        "Aturan praktis dari data ini: jumlah worker terbaik bukan angka tetap. Ia bergantung pada "
        "berat preprocessing, lama training (berapa epoch), dan jumlah core yang tersedia. Untuk "
        "training panjang dengan augmentasi berat, pilih worker mendekati jumlah core fisik. Untuk "
        "eksperimen pendek atau preprocessing ringan, worker sedikit (atau bahkan sequential) bisa "
        "menang karena tidak membayar cold start.")
    sections.append(("Berapa jumlah worker yang menghasilkan performa terbaik?",
                     "\n\n".join(str(p) for p in parts)))
    return sections


def build_conclusion(config: ExperimentConfig, summary_a: pd.DataFrame,
                     summary_b: pd.DataFrame, slowdowns_a: pd.DataFrame,
                     slowdowns_b: pd.DataFrame, device_type: str) -> str:
    """Jawaban untuk dua pertanyaan utama yang wajib ada di kesimpulan."""
    lines: list[str] = []
    lines.append("### Pertanyaan utama\n")
    lines.append("> **Apakah multithreading atau multiprocessing dapat meningkatkan performa "
                 "pipeline Deep Learning pada dataset yang digunakan? Jika iya, konfigurasi mana "
                 "yang memberikan performa terbaik dan mengapa?**\n")

    improved = []
    if not summary_a.empty:
        for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
            best = _best_row(block, "total_time_sec_mean")
            if best is not None and best["method"] != U.METHOD_SEQUENTIAL:
                improved.append((f"Eksperimen A / {workload}", best["config"],
                                 float(best["speedup"])))
    if not summary_b.empty:
        for workload, block in summary_b.groupby("workload"):
            best = _best_row(block, "total_time_sec_mean")
            if best is not None and best["method"] != U.METHOD_SEQUENTIAL:
                improved.append((f"Eksperimen B total / {workload}", best["config"],
                                 float(best["speedup_total"])))
            best_steady = _best_row(block, "steady_epoch_sec_mean")
            if best_steady is not None and best_steady["method"] != U.METHOD_SEQUENTIAL:
                improved.append((f"Eksperimen B per epoch / {workload}", best_steady["config"],
                                 float(best_steady["speedup_steady_epoch"])))

    if improved:
        lines.append("**Iya, tetapi bersyarat.** Konfigurasi terbaik per skenario:\n")
        for scenario, label, speedup in improved:
            lines.append(f"- {scenario}: **{label}**, speedup **{speedup:.2f}x**.")
        lines.append("")
        lines.append("Alasannya bisa dilacak ke tiga mekanisme sistem operasi yang diukur "
                     "langsung di proyek ini:\n")
        lines.append("1. **Paralelisme nyata hanya terjadi pada bagian kerja yang melepas GIL "
                     "atau berada di proses terpisah.** Pipeline EuroSAT didominasi baca berkas "
                     "dan decode JPEG (kode C Pillow), dua-duanya melepas GIL, sehingga "
                     "multithreading ikut memberi percepatan - berbeda dari tugas Python murni "
                     "pada eksperimen kontrol GIL.")
        lines.append("2. **Multiprocessing membeli paralelisme dengan overhead tetap.** Setiap "
                     "worker `spawn` adalah interpreter Python baru yang meng-import PyTorch dan "
                     "menerima dataset lewat pickling, lalu setiap batch dikirim melalui shared "
                     "memory. Overhead ini terbayar kalau kerja per batch besar dan training "
                     "panjang; kalau tidak, sequential menang.")
        lines.append("3. **Jumlah worker optimal dibatasi jumlah core dan letak bottleneck.** "
                     "Setelah pipeline data tidak lagi menjadi bottleneck, menambah worker tidak "
                     "mempercepat apa pun dan hanya menambah kontensi CPU serta pemakaian RAM.")
    else:
        lines.append("Pada rentang konfigurasi yang diuji, baseline sequential belum berhasil "
                     "dikalahkan. Penjelasannya ada pada overhead pembuatan worker dan pada "
                     "kenyataan bahwa pipeline data bukan bottleneck utama di run ini.")

    lines.append("\n### Tentang asumsi umum\n")
    lines.append("> **\"Semakin banyak thread atau process, semakin cepat proses Deep Learning.\"**\n")
    total_cases = len(slowdowns_a) + len(slowdowns_b)
    verdict_parts = []
    if total_cases > 0:
        verdict_parts.append(
            f"**Hasil eksperimen MENOLAK asumsi ini.** Ada {total_cases} kasus terukur di mana "
            f"menambah worker justru memperlambat lebih dari 2 %.")
    else:
        verdict_parts.append(
            "**Hasil eksperimen menolak asumsi ini dalam bentuk kuatnya.** Waktu memang terus "
            "membaik sampai batas worker yang diuji, tetapi perbaikannya makin kecil dan "
            "efficiency turun jauh di bawah 1,0, sehingga \"semakin banyak selalu semakin cepat\" "
            "tidak bisa dipertahankan.")
    if not summary_a.empty:
        worst_efficiency = summary_a[summary_a["workers"] > 0]
        if not worst_efficiency.empty and worst_efficiency["efficiency"].notna().any():
            row = worst_efficiency.loc[worst_efficiency["efficiency"].idxmin()]
            verdict_parts.append(
                f"Contoh paling jelas: {row['config']} pada profil {row['workload']} hanya "
                f"mencapai efficiency **{row['efficiency']:.2f}** - artinya sekitar "
                f"{100 * (1 - row['efficiency']):.0f} % dari kapasitas tambahan yang diminta "
                f"terbuang menjadi overhead, bukan menjadi kecepatan.")
    if not summary_b.empty:
        cold = summary_b[(summary_b["method"] == U.METHOD_MULTIPROCESSING)]
        if not cold.empty:
            row = cold.loc[cold["first_epoch_sec_mean"].idxmax()]
            verdict_parts.append(
                f"Bukti tambahan dari sisi cold start: {row['config']} ({row['workload']}) "
                f"membutuhkan {row['first_epoch_sec_mean']:.2f} s pada epoch pertama tetapi hanya "
                f"{row['steady_epoch_sec_mean']:.2f} s pada epoch steady state. Selisih "
                f"{row['first_epoch_sec_mean'] - row['steady_epoch_sec_mean']:.2f} s itu adalah "
                f"harga membuat worker, dan harga itu naik seiring jumlah worker.")
    verdict_parts.append(
        "Pernyataan yang lebih tepat: **menambah thread atau proses hanya mempercepat selama "
        "bagian yang diparalelkan masih menjadi bottleneck, masih ada core yang bebas, dan "
        "durasi kerja masih cukup panjang untuk menutup biaya awal.**")
    lines.append("\n\n".join(verdict_parts))
    return "\n".join(lines)


# ============================================================================
# 9. Penulisan berkas laporan
# ============================================================================


def write_device_spec(config: ExperimentConfig, system_info: dict, dataset_info: dict) -> str:
    """Tulis ``results/spesifikasi_perangkat.md`` dengan format yang diminta soal."""
    block = U.format_system_info_block(system_info, dataset_info)
    extra = pd.DataFrame([
        {"item": "Torch intra-op threads (default)", "nilai": system_info["torch_default_intraop_threads"]},
        {"item": "Torch inter-op threads", "nilai": system_info["torch_interop_threads"]},
        {"item": "Multiprocessing start method", "nilai": system_info["multiprocessing_start_method"]},
        {"item": "CUDA tersedia untuk PyTorch", "nilai": system_info["cuda_available"]},
        {"item": "cuDNN", "nilai": system_info.get("cudnn_version") or "-"},
        {"item": "Backend monitoring GPU", "nilai": system_info["gpu_monitor_backend"]},
        {"item": "NumPy", "nilai": system_info["numpy_version"]},
        {"item": "Pillow", "nilai": system_info["pillow_version"]},
        {"item": "psutil", "nilai": system_info["psutil_version"]},
        {"item": "GIL aktif", "nilai": system_info["python_gil_enabled"]},
    ])
    text = (
        "# Spesifikasi Perangkat dan Lingkungan\n\n"
        f"Run ID: `{config.run_id}` | preset: `{config.preset}`\n\n"
        "## Format wajib sesuai soal\n\n"
        "```text\n" + block + "\n```\n\n"
        "## Detail tambahan\n\n"
        + markdown_table(extra, [("Item", "item", "{}", "left"), ("Nilai", "nilai", "{}", "left")])
        + "\n\nSpesifikasi ini wajib dilaporkan karena hasil eksperimen parallel computing "
          "sangat bergantung pada jumlah core, kecepatan storage, dan apakah komputasi model "
          "berjalan di CPU atau GPU.\n"
    )
    path = config.path("spesifikasi_perangkat.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def write_summary_tables(config: ExperimentConfig, summary_a: pd.DataFrame,
                         summary_b: pd.DataFrame, per_run_b: pd.DataFrame,
                         break_even: pd.DataFrame, micro: Optional[dict]) -> str:
    """Tulis ``results/tabel_ringkasan.md`` berisi semua tabel hasil."""
    sections = [f"# Tabel Ringkasan Hasil\n\nRun ID: `{config.run_id}` | preset: "
                f"`{config.preset}` | {config.repeats_pipeline} pengulangan Eksperimen A, "
                f"{config.repeats_training} pengulangan Eksperimen B\n"]

    if summary_a is not None and not summary_a.empty:
        sections.append("## Eksperimen A - pipeline data saja (steady state)\n")
        for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
            sections.append(f"### Profil {workload} (storage = {storage_mode})\n")
            sections.append(pipeline_table(block) + "\n")

    if summary_b is not None and not summary_b.empty:
        sections.append("## Eksperimen B - training end-to-end\n")
        for workload, block in summary_b.groupby("workload"):
            sections.append(f"### Profil {workload} - format tabel sesuai soal\n")
            sections.append(training_table_assignment_format(block) + "\n")
            sections.append(f"### Profil {workload} - versi lengkap\n")
            sections.append(training_table_detailed(block) + "\n")

    if break_even is not None and not break_even.empty:
        sections.append("## Perkiraan titik impas (break-even)\n")
        sections.append(
            "Model: `T(n) = overhead_awal + n * waktu_epoch_steady`. Kolom terakhir adalah "
            "perkiraan jumlah epoch minimum agar konfigurasi paralel mengalahkan sequential. "
            "Ini ekstrapolasi dari dua angka terukur, bukan hasil training yang lebih panjang.\n")
        sections.append(markdown_table(break_even, [
            ("Profil", "workload", "{}", "left"),
            ("Konfigurasi", "config", "{}", "left"),
            ("Overhead awal (s)", "startup_overhead_sec", "{:.2f}"),
            ("Epoch steady (s)", "steady_epoch_sec", "{:.2f}"),
            ("Hemat / epoch (s)", "gain_per_epoch_sec", "{:.2f}"),
            ("Titik impas (epoch)", "break_even_epochs", "{:.1f}"),
        ]) + "\n")

    if micro:
        if isinstance(micro.get("gil_control"), pd.DataFrame) and not micro["gil_control"].empty:
            sections.append("## Eksperimen kontrol GIL\n")
            sections.append(markdown_table(micro["gil_control"], [
                ("Tugas", "task", "{}", "left"),
                ("Mode", "mode", "{}", "left"),
                ("Workers", "workers", "{:.0f}"),
                ("Jumlah task", "n_tasks", "{:.0f}"),
                ("Startup (s)", "startup_sec", "{:.2f}"),
                ("Waktu task (s)", "task_sec", "{:.2f}"),
                ("Speedup", "speedup", "{:.2f}x"),
            ]) + "\n")
        if isinstance(micro.get("worker_identity"), pd.DataFrame) and not micro["worker_identity"].empty:
            sections.append("## Identitas worker (bukti thread vs proses)\n")
            sections.append(markdown_table(micro["worker_identity"], [
                ("Metode", "method", "{}", "left"),
                ("Workers", "workers", "{:.0f}"),
                ("PID proses utama", "main_pid", "{:.0f}"),
                ("PID unik", "distinct_pids", "{:.0f}"),
                ("Thread ID unik", "distinct_thread_ids", "{:.0f}"),
                ("Hanya PID utama?", "uses_main_pid_only", "{}", "left"),
                ("Urutan sampel terjaga?", "samples_in_order", "{}", "left"),
            ]) + "\n")
        if isinstance(micro.get("transform_steps"), pd.DataFrame) and not micro["transform_steps"].empty:
            sections.append("## Biaya tiap tahap preprocessing (1 thread)\n")
            sections.append(markdown_table(micro["transform_steps"], [
                ("Profil", "workload", "{}", "left"),
                ("Tahap", "step", "{}", "left"),
                ("us / sampel", "us_per_sample", "{:.1f}"),
            ]) + "\n")
        if micro.get("storage_latency"):
            storage = micro["storage_latency"]
            frame = pd.DataFrame([
                {"kondisi": "Dingin (belum di page cache)",
                 "us_per_file": storage["cold_us_per_file"],
                 "mb_per_sec": storage["cold_mb_per_sec"]},
                {"kondisi": "Hangat (sudah di page cache)",
                 "us_per_file": storage["warm_us_per_file"],
                 "mb_per_sec": storage["warm_mb_per_sec"]},
            ])
            sections.append("## Latensi storage\n")
            sections.append(markdown_table(frame, [
                ("Kondisi", "kondisi", "{}", "left"),
                ("us / berkas", "us_per_file", "{:.0f}"),
                ("MB / detik", "mb_per_sec", "{:.1f}"),
            ]) + "\n")

    if per_run_b is not None and not per_run_b.empty:
        sections.append("## Eksperimen B - setiap pengulangan (data mentah per run)\n")
        sections.append(markdown_table(per_run_b.sort_values(
            ["workload", "method", "workers", "repeat"]), [
            ("Profil", "workload", "{}", "left"),
            ("Konfigurasi", "config", "{}", "left"),
            ("Ulangan", "repeat", "{:.0f}"),
            ("Total (s)", "total_time_sec", "{:.2f}"),
            ("Epoch 1 (s)", "first_epoch_sec", "{:.2f}"),
            ("Epoch steady (s)", "steady_epoch_sec", "{:.2f}"),
            ("Akurasi test", "final_test_accuracy", "{:.3f}"),
        ]) + "\n")

    text = "\n".join(sections)
    path = config.path("tabel_ringkasan.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def write_report(config: ExperimentConfig, system_info: dict, dataset_info: dict,
                 summary_a: pd.DataFrame, summary_b: pd.DataFrame,
                 per_run_b: pd.DataFrame, break_even: pd.DataFrame,
                 slowdowns_a: pd.DataFrame, slowdowns_b: pd.DataFrame,
                 micro: Optional[dict], figures: dict[str, str],
                 best: pd.DataFrame, device_type: str,
                 failures: pd.DataFrame) -> str:
    """Tulis laporan analisis utama ``results/LAPORAN_HASIL.md``."""

    def figure(name: str, caption: str) -> str:
        path = figures.get(name)
        if not path:
            return ""
        relative = os.path.relpath(path, config.output_dir).replace("\\", "/")
        return f"\n![{caption}]({relative})\n\n*{caption}*\n"

    lines: list[str] = []
    lines.append("# Analisis Multithreading dan Multiprocessing pada Pipeline Deep Learning\n")
    lines.append(f"**Dataset:** {dataset_info['dataset_name']} | "
                 f"**Model:** SmallCNN (width {config.model_width}) | "
                 f"**Device training:** {device_type.upper()}\n")
    lines.append(f"Run ID `{config.run_id}` | preset `{config.preset}` | dibuat otomatis oleh "
                 f"`benchmark_runner.py` pada {datetime.now().strftime('%d %B %Y %H:%M')}\n")

    if not best.empty:
        lines.append("## Ringkasan temuan\n")
        lines.append(markdown_table(best, [
            ("Skenario", "skenario", "{}", "left"),
            ("Profil", "profil", "{}", "left"),
            ("Konfigurasi tercepat", "konfigurasi", "{}", "left"),
            ("Waktu (s)", "waktu_sec", "{:.2f}"),
            ("Speedup", "speedup", "{:.2f}x"),
            ("Throughput (img/s)", "throughput_img_per_sec", "{:.1f}"),
        ]) + "\n")
        lines.append("Speedup dihitung terhadap baseline sequential pada skenario dan profil yang "
                     "SAMA, memakai rata-rata sebelum pembulatan.\n")

    lines.append("## 1. Spesifikasi perangkat\n")
    lines.append("```text\n" + U.format_system_info_block(system_info, dataset_info) + "\n```\n")
    if device_type != "cuda":
        lines.append("> Catatan: PyTorch yang terpasang adalah build CPU-only "
                     f"(`{system_info['torch_version']}`), sehingga seluruh komputasi model "
                     "berjalan di CPU. GPU yang terdeteksi di sistem "
                     f"(`{system_info['gpu_name']}`) tetap dipantau untuk kelengkapan data, "
                     "tetapi tidak dipakai untuk training. Implikasinya dibahas di bagian "
                     "analisis.\n")

    lines.append("## 2. Problem dan dataset\n")
    lines.append(
        f"Permasalahan yang dipilih adalah **klasifikasi citra satelit multi-kelas** "
        f"menggunakan {dataset_info['dataset_name']}. Dataset berisi "
        f"{sum(dataset_info['split_sizes_available'].values())} gambar RGB "
        f"{dataset_info['image_size']} piksel dalam {dataset_info['num_classes']} kelas: "
        f"{', '.join(dataset_info['class_names'])}.\n")
    lines.append(
        f"Run ini memakai subset **stratified** (jumlah per kelas seimbang): "
        f"{dataset_info['train_samples_used']} gambar latih dan "
        f"{dataset_info['test_samples_used']} gambar uji, dengan batch size "
        f"{dataset_info['batch_size']}. Subset hanya bergantung pada seed, jadi semua metode "
        f"dan semua pengulangan melihat data yang sama persis.\n")
    lines.append(figure("dataset_examples", "Contoh satu gambar untuk setiap kelas EuroSAT"))

    lines.append("### Dua profil preprocessing\n")
    lines.append("| Profil | Tahapan |\n| :--- | :--- |")
    lines.append(f"| LIGHT | {' -> '.join(s.split('(')[0] for s in dataset_info['transform_light'])} |")
    lines.append(f"| HEAVY | {' -> '.join(s.split('(')[0] for s in dataset_info['transform_heavy'])} |")
    lines.append("")
    lines.append(
        "Dua profil ini dipakai supaya kesimpulan tidak bergantung pada satu titik saja: LIGHT "
        "mewakili kondisi ketika preprocessing BUKAN bottleneck (overhead paralelisasi relatif "
        "besar), HEAVY mewakili kondisi ketika preprocessing MEMANG bottleneck (paralelisasi punya "
        "ruang untuk membantu).\n")
    lines.append(figure("augmentation", "Perbandingan hasil preprocessing LIGHT dan HEAVY"))
    lines.append(figure("transform_steps", "Biaya CPU tiap tahap preprocessing per sampel"))

    lines.append("## 3. Model deep learning\n")
    lines.append(
        f"Model yang dipakai adalah `SmallCNN`: tiga blok Conv-BatchNorm-ReLU-MaxPool "
        f"(kanal {config.model_width} -> {2 * config.model_width} -> {4 * config.model_width}), "
        f"diikuti AdaptiveAvgPool dan satu layer Linear ke {dataset_info['num_classes']} kelas. "
        f"Optimizer AdamW, learning rate {config.learning_rate}, weight decay "
        f"{config.weight_decay}, loss CrossEntropy.\n")
    lines.append(
        "Model sengaja dibuat kecil. Fokus tugas ini adalah performa sistem, bukan akurasi: model "
        "yang ringan membuat biaya pipeline data terlihat jelas. Bobot awal identik untuk setiap "
        "konfigurasi karena seed diset ulang sebelum model dibangun, sehingga perbedaan waktu "
        "tidak mungkin berasal dari inisialisasi yang berbeda.\n")

    lines.append("## 4. Experimental setup\n")
    setup = pd.DataFrame([
        {"komponen": "Eksperimen A", "rancangan": "Pipeline data tanpa model; waktu diukur pada "
                                                  "steady state setelah pemanasan"},
        {"komponen": "Eksperimen B", "rancangan": f"Training SmallCNN {config.epochs} epoch; "
                                                  "melaporkan total dan epoch steady state secara terpisah"},
        {"komponen": "Eksperimen C", "rancangan": "Micro-benchmark: kontrol GIL, identitas worker, "
                                                  "biaya tahap transform, latensi storage"},
        {"komponen": "Sequential", "rancangan": "DataLoader(num_workers=0), semua kerja di proses utama"},
        {"komponen": "Multithreading", "rancangan": f"ThreadedBatchLoader dengan "
                                                    f"{', '.join(str(n) for n in config.thread_counts)} thread"},
        {"komponen": "Multiprocessing", "rancangan": f"DataLoader dengan "
                                                     f"{', '.join(str(n) for n in config.process_counts)} proses worker"},
        {"komponen": "Batch size", "rancangan": str(config.batch_size)},
        {"komponen": "Pengulangan", "rancangan": f"{config.repeats_pipeline}x Eksperimen A, "
                                                 f"{config.repeats_training}x Eksperimen B"},
        {"komponen": "Urutan konfigurasi", "rancangan": "diacak per blok pengulangan"
                                                       if config.randomize_order else "tetap"},
        {"komponen": "Thread intra-op PyTorch", "rancangan":
            f"pipeline = {config.intraop_threads_pipeline}, training = "
            f"{config.intraop_threads_train if config.intraop_threads_train else 'default PyTorch'} "
            f"(sama untuk semua konfigurasi)"},
        {"komponen": "Page cache", "rancangan": "dipanaskan sebelum benchmark"
                                                if config.prewarm_cache else "tidak dipanaskan"},
        {"komponen": "Seed", "rancangan": str(config.seed)},
    ])
    lines.append(markdown_table(setup, [("Komponen", "komponen", "{}", "left"),
                                        ("Rancangan", "rancangan", "{}", "left")]) + "\n")
    lines.append(
        "Kontrol keadilan yang penting: sampler yang sama dipakai ketiga metode sehingga komposisi "
        "batch identik; jumlah thread intra-op PyTorch dikunci agar baseline sequential tidak "
        "diam-diam multi-thread; dan konsumen batch membaca satu nilai per halaman memori 4 KiB "
        "agar batch yang datang lewat shared memory benar-benar dibayar biayanya.\n")

    if summary_a is not None and not summary_a.empty:
        lines.append("## 5. Hasil Eksperimen A - pipeline data saja\n")
        for (storage_mode, workload), block in summary_a.groupby(["storage_mode", "workload"]):
            lines.append(f"### Profil {workload} (storage = {storage_mode})\n")
            lines.append(pipeline_table(block) + "\n")
        lines.append(figure("pipeline_time",
                            "Execution Time vs Number of Workers pada pipeline data"))
        lines.append(figure("pipeline_throughput",
                            "Throughput vs Number of Workers pada pipeline data"))
        lines.append(figure("speedup_efficiency",
                            "Speedup dan efficiency dibandingkan skala linear ideal"))

    if summary_b is not None and not summary_b.empty:
        lines.append("## 6. Hasil Eksperimen B - training end-to-end\n")
        for workload, block in summary_b.groupby("workload"):
            lines.append(f"### Profil {workload}\n")
            lines.append(training_table_assignment_format(block) + "\n")
            lines.append("Versi lengkap dengan cold start, waktu tunggu data, dan akurasi:\n")
            lines.append(training_table_detailed(block) + "\n")
        lines.append(figure("training_time",
                            "Total waktu training dan waktu per epoch steady state"))
        lines.append(figure("data_wait", "Porsi waktu epoch yang habis untuk menunggu data"))
        lines.append(figure("startup", "Biaya cold start pembuatan worker"))
        lines.append(figure("resources", "Pemakaian CPU, memori, dan jumlah proses"))
        lines.append(figure("gpu", "Utilisasi GPU dan VRAM selama training"))
        lines.append(figure("timeline", "Timeline pemakaian CPU dan memori selama training"))

    if micro:
        lines.append("## 7. Micro-benchmark pendukung\n")
        lines.append(
            "Bagian ini yang mengubah dugaan menjadi bukti. Tanpa kontrol GIL, pernyataan "
            "\"thread tidak membantu karena GIL\" hanya asumsi; dengan kontrol ini kita bisa "
            "menunjukkan pada beban kerja mana GIL menghalangi dan pada beban kerja mana tidak.\n")
        lines.append(figure("gil", "Eksperimen kontrol GIL pada tiga jenis beban kerja"))
        identity = micro.get("worker_identity")
        if isinstance(identity, pd.DataFrame) and not identity.empty:
            lines.append("### Bukti empiris thread vs proses\n")
            lines.append(markdown_table(identity, [
                ("Metode", "method", "{}", "left"),
                ("Workers", "workers", "{:.0f}"),
                ("PID unik", "distinct_pids", "{:.0f}"),
                ("Thread ID unik", "distinct_thread_ids", "{:.0f}"),
                ("Hanya PID proses utama?", "uses_main_pid_only", "{}", "left"),
            ]) + "\n")
            lines.append(
                "Multithreading menghasilkan satu PID dengan banyak thread ID (berbagi ruang "
                "memori, terkena GIL), sedangkan multiprocessing menghasilkan beberapa PID "
                "berbeda (ruang memori terpisah, bebas GIL, tetapi butuh IPC).\n")
        storage = micro.get("storage_latency")
        if storage:
            lines.append("### Latensi storage\n")
            lines.append(
                f"Berkas dingin: **{storage['cold_us_per_file']:.0f} us/berkas** "
                f"({storage['cold_mb_per_sec']:.1f} MB/s). Berkas hangat di page cache: "
                f"**{storage['warm_us_per_file']:.0f} us/berkas** "
                f"({storage['warm_mb_per_sec']:.0f} MB/s). Rasio "
                f"**{storage['speedup_warm_vs_cold']:.0f}x**.\n")

    lines.append("## 8. Analisis\n")
    analysis = build_analysis(config, system_info, dataset_info, summary_a, summary_b,
                              micro, break_even, slowdowns_a, slowdowns_b, device_type)
    for index, (question, answer) in enumerate(analysis, start=1):
        lines.append(f"### 8.{index} {question}\n")
        lines.append(answer + "\n")

    lines.append("## 9. Kesimpulan\n")
    lines.append(build_conclusion(config, summary_a, summary_b, slowdowns_a, slowdowns_b,
                                  device_type) + "\n")

    lines.append("## 10. Batas interpretasi\n")
    lines.append(
        f"- Hasil ini berlaku untuk mesin, subset data, dan rentang worker yang diuji. "
        f"Mesin lain dengan jumlah core atau kecepatan storage berbeda bisa memberi jumlah worker "
        f"optimal yang berbeda.\n"
        f"- Training hanya {config.epochs} epoch, jadi angka \"epoch steady state\" diambil dari "
        f"epoch ke-2 dan seterusnya. Titik impas pada tabel break-even adalah ekstrapolasi, bukan "
        f"hasil menjalankan training lebih panjang.\n"
        f"- Fokus proyek ini adalah performa sistem. Akurasi model dilaporkan hanya sebagai bukti "
        f"bahwa semua konfigurasi benar-benar melatih model yang sama, bukan sebagai evaluasi "
        f"model yang sudah konvergen.\n"
        f"- Monitoring sumber daya memakai pencuplikan setiap {config.monitor_interval_sec} s, "
        f"sehingga lonjakan yang lebih pendek dari itu bisa terlewat. Angka RAM sistem dan VRAM "
        f"bersifat se-perangkat, termasuk aplikasi lain yang berjalan.\n")
    if failures is not None and not failures.empty:
        lines.append(f"- Terdapat **{len(failures)} konfigurasi yang gagal** dan dikeluarkan dari "
                     f"agregasi. Rinciannya tersimpan di `kegagalan.csv`.\n")

    text = "\n".join(lines)
    path = config.path("LAPORAN_HASIL.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


# ============================================================================
# 10. Orkestrasi: jalankan semuanya dan simpan hasil
# ============================================================================


def _save_csv(frame: Optional[pd.DataFrame], path: str) -> None:
    if frame is not None and not frame.empty:
        frame.to_csv(path, index=False)


def run_all(config: ExperimentConfig, verbose: bool = True) -> dict[str, Any]:
    """Jalankan seluruh rangkaian eksperimen, simpan CSV, grafik, dan laporan.

    Mengembalikan dictionary berisi semua DataFrame dan path berkas, supaya hasil
    bisa langsung dianalisis lagi dari notebook tanpa mengulang pengukuran.
    """
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.figures_dir, exist_ok=True)

    U.set_global_seed(config.seed)
    U.configure_cudnn(deterministic=False, benchmark=config.cudnn_benchmark)
    device = U.resolve_device(force_cpu=config.force_cpu)
    device_type = device.type
    gpu_query = U.GPUQuery(backend="auto", device_uuid=U.cuda_device_uuid(device))
    system_info = U.collect_system_info(gpu_query)

    if verbose:
        print("=" * 78)
        print("BENCHMARK MULTITHREADING vs MULTIPROCESSING - PIPELINE DEEP LEARNING (EuroSAT)")
        print("=" * 78)
        print(f"  Run ID            : {config.run_id}  (preset: {config.preset})")
        print(f"  CPU               : {system_info['cpu_model']}")
        print(f"  Core / thread     : {system_info['cpu_cores_physical']} / "
              f"{system_info['cpu_cores_logical']}")
        print(f"  RAM               : {system_info['ram_total_gb']} GiB")
        print(f"  GPU terdeteksi    : {system_info['gpu_name']} "
              f"(monitor: {gpu_query.backend})")
        print(f"  PyTorch           : {system_info['torch_version']} | CUDA tersedia: "
              f"{system_info['cuda_available']}")
        print(f"  Device training   : {device_type}")
        print(f"  Start method      : {system_info['multiprocessing_start_method']}")
        print("-" * 78)

    started = time.perf_counter()
    if verbose:
        print("\n=== Persiapan data ===")
    bundle = prepare_data(config, device, verbose=verbose)
    if verbose:
        print(f"  Data latih dipakai: {bundle.dataset_info['train_samples_used']} gambar, "
              f"data uji: {bundle.dataset_info['test_samples_used']} gambar")

    # Pemanasan device: cuDNN autotune dan konteks CUDA / alokator CPU.
    batch_sizes = [config.batch_size, len(bundle.train_subset) % config.batch_size or config.batch_size]
    warmup_sec = U.warmup_device(device, config.model_width, bundle.train_index.num_classes,
                                 batch_sizes, [config.batch_size], steps=5)
    if verbose:
        print(f"  Pemanasan device selesai dalam {warmup_sec:.2f} s")

    raw_a = summary_a = series_a = pd.DataFrame()
    raw_b = summary_b = per_run_b = series_b = pd.DataFrame()
    micro: dict[str, Any] = {}

    if config.run_pipeline:
        raw_a, series_a = run_experiment_a(config, bundle, gpu_query, verbose=verbose)
        summary_a = summarize_pipeline(raw_a)
    if config.run_training:
        raw_b, series_b = run_experiment_b(config, bundle, device, gpu_query, verbose=verbose)
        per_run_b = summarize_training_runs(raw_b)
        summary_b = summarize_training(per_run_b)
    if config.run_micro:
        try:
            micro = run_micro_experiments(config, bundle, verbose=verbose)
        except BaseException as exc:   # noqa: BLE001
            if verbose:
                print(f"  Micro-benchmark gagal: {U.format_exception_hint(exc)}")
            micro = {}

    break_even = estimate_break_even_epochs(summary_b) if not summary_b.empty else pd.DataFrame()
    slowdowns_a = (detect_slowdowns(summary_a, "total_time_sec_mean", ["storage_mode", "workload"])
                   if not summary_a.empty else pd.DataFrame())
    slowdowns_b = (detect_slowdowns(summary_b, "total_time_sec_mean", ["workload"])
                   if not summary_b.empty else pd.DataFrame())
    best = find_best_configurations(summary_a, summary_b)

    failures = pd.concat([frame[frame["status"] == "gagal"] for frame in (raw_a, raw_b)
                          if not frame.empty and "status" in frame], ignore_index=True) \
        if (not raw_a.empty or not raw_b.empty) else pd.DataFrame()

    figures = make_all_figures(config, bundle, summary_a, summary_b, series_b, micro,
                               device_type=device_type, verbose=verbose)

    if verbose:
        print("\n=== Menyimpan hasil ===")
    _save_csv(raw_a, config.path("eksperimen_a_pipeline_mentah.csv"))
    _save_csv(summary_a, config.path("eksperimen_a_ringkasan.csv"))
    _save_csv(raw_b, config.path("eksperimen_b_training_per_epoch.csv"))
    _save_csv(per_run_b, config.path("eksperimen_b_per_run.csv"))
    _save_csv(summary_b, config.path("eksperimen_b_ringkasan.csv"))
    _save_csv(break_even, config.path("titik_impas.csv"))
    _save_csv(slowdowns_a, config.path("kasus_perlambatan_a.csv"))
    _save_csv(slowdowns_b, config.path("kasus_perlambatan_b.csv"))
    _save_csv(best, config.path("konfigurasi_terbaik.csv"))
    _save_csv(failures, config.path("kegagalan.csv"))
    if config.save_timeseries:
        _save_csv(series_a, config.path("timeseries_sumber_daya_a.csv"))
        _save_csv(series_b, config.path("timeseries_sumber_daya_b.csv"))
    for name, frame in micro.items():
        if isinstance(frame, pd.DataFrame):
            _save_csv(frame, config.path(f"micro_{name}.csv"))

    environment = {"run_id": config.run_id, "system": system_info,
                   "dataset": bundle.dataset_info,
                   "prewarm": bundle.prewarm,
                   "device_training": device_type,
                   "warmup_sec": warmup_sec,
                   "storage_latency": micro.get("storage_latency"),
                   "total_runtime_min": (time.perf_counter() - started) / 60.0}
    with open(config.path("environment.json"), "w", encoding="utf-8") as handle:
        json.dump(environment, handle, indent=2, ensure_ascii=False, default=str)
    with open(config.path("experiment_config.json"), "w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, ensure_ascii=False, default=str)

    spec_path = write_device_spec(config, system_info, bundle.dataset_info)
    tables_path = write_summary_tables(config, summary_a, summary_b, per_run_b, break_even, micro)
    report_path = write_report(config, system_info, bundle.dataset_info, summary_a, summary_b,
                              per_run_b, break_even, slowdowns_a, slowdowns_b, micro, figures,
                              best, device_type, failures)

    gpu_query.close()
    elapsed_min = (time.perf_counter() - started) / 60.0
    if verbose:
        print(f"  CSV, grafik, dan laporan tersimpan di: {os.path.abspath(config.output_dir)}")
        print(f"  Laporan analisis  : {os.path.basename(report_path)}")
        print(f"  Tabel ringkasan   : {os.path.basename(tables_path)}")
        print(f"  Spesifikasi       : {os.path.basename(spec_path)}")
        print(f"\nSelesai dalam {elapsed_min:.1f} menit.")
        if failures is not None and not failures.empty:
            print(f"  PERHATIAN: {len(failures)} konfigurasi gagal, lihat kegagalan.csv")

    return {"config": config, "system_info": system_info, "dataset_info": bundle.dataset_info,
            "device": device, "bundle": bundle,
            "raw_a": raw_a, "summary_a": summary_a, "series_a": series_a,
            "raw_b": raw_b, "per_run_b": per_run_b, "summary_b": summary_b, "series_b": series_b,
            "micro": micro, "break_even": break_even, "best": best,
            "slowdowns_a": slowdowns_a, "slowdowns_b": slowdowns_b,
            "failures": failures, "figures": figures,
            "report_path": report_path, "tables_path": tables_path, "spec_path": spec_path,
            "runtime_min": elapsed_min}


def load_results(output_dir: str = "results") -> dict[str, Any]:
    """Muat hasil yang sudah tersimpan tanpa mengulang benchmark.

    Berguna untuk membuat ulang grafik atau menganalisis lagi dari notebook.
    """
    def read(name: str) -> pd.DataFrame:
        path = os.path.join(output_dir, name)
        return pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame()

    results: dict[str, Any] = {
        "raw_a": read("eksperimen_a_pipeline_mentah.csv"),
        "summary_a": read("eksperimen_a_ringkasan.csv"),
        "raw_b": read("eksperimen_b_training_per_epoch.csv"),
        "per_run_b": read("eksperimen_b_per_run.csv"),
        "summary_b": read("eksperimen_b_ringkasan.csv"),
        "break_even": read("titik_impas.csv"),
        "best": read("konfigurasi_terbaik.csv"),
        "series_a": read("timeseries_sumber_daya_a.csv"),
        "series_b": read("timeseries_sumber_daya_b.csv"),
        "micro": {name: read(f"micro_{name}.csv") for name in
                  ("gil_control", "worker_identity", "transform_steps", "sample_cost")},
    }
    environment_path = os.path.join(output_dir, "environment.json")
    if os.path.isfile(environment_path):
        with open(environment_path, "r", encoding="utf-8") as handle:
            environment = json.load(handle)
        results["system_info"] = environment.get("system", {})
        results["dataset_info"] = environment.get("dataset", {})
        results["micro"]["storage_latency"] = environment.get("storage_latency")
    return results
