"""
os_parallel_utils.py
====================

Modul inti untuk tugas Sistem Operasi:
**Analisis Multithreading dan Multiprocessing pada Pipeline Deep Learning**
dengan dataset **EuroSAT** (klasifikasi citra satelit, 10 kelas, 64x64 RGB).

Mengapa semua kelas/fungsi "berat" diletakkan di FILE ini, bukan di notebook
-----------------------------------------------------------------------------
Di Windows, ``multiprocessing`` memakai start method **spawn**: setiap worker
adalah interpreter Python BARU yang meng-*import ulang* modul dan menerima objek
(Dataset, transform, fungsi) melalui **pickling**. Objek yang didefinisikan di
dalam sel notebook hidup di modul ``__main__`` milik kernel Jupyter dan TIDAK
bisa dilihat oleh interpreter baru, sehingga muncul error seperti::

    AttributeError: Can't get attribute 'EuroSATDiskDataset' on <module '__main__'>

Karena itu semua objek yang harus menyeberangi batas proses didefinisikan di
file importable ini.

Aturan desain
-------------
* Import modul ini harus MURAH dan bebas efek samping, karena setiap worker
  meng-importnya. Library opsional (pynvml, winreg) diimpor secara lazy.
* Semua objek yang diberikan ke worker adalah kelas/fungsi top-level yang
  picklable (tanpa lambda, tanpa closure).
* Tidak ada dataset yang dimuat dan tidak ada GPU yang disentuh saat import.
* **Tidak memakai torchvision.** Seluruh transform ditulis manual dengan PIL +
  NumPy + torch supaya proyek hanya butuh ``torch``, ``numpy``, ``pillow``,
  ``pandas``, ``matplotlib``, ``psutil``. Ini juga membuat biaya CPU tiap tahap
  preprocessing terlihat jelas dan bisa diprofil.

Struktur file
-------------
1.  Konstanta dan label konfigurasi
2.  Reproducibility (seed, kontrol thread intra-op PyTorch)
3.  Transform preprocessing (implementasi PIL, profil LIGHT dan HEAVY)
4.  Dataset EuroSAT (mode DISK dan mode RAM) + pemilihan subset
5.  Sampler bersama (komposisi batch identik antar-metode)
6.  LoaderSettings, ThreadedBatchLoader, factory loader
7.  Monitoring sumber daya (CPU, RAM, proses anak, GPU, VRAM)
8.  Model SmallCNN + utilitas device
9.  Kernel pengukuran Eksperimen A (pipeline data saja)
10. Kernel pengukuran Eksperimen B (training end-to-end)
11. Micro-benchmark: biaya per sampel, profil tahap transform, kontrol GIL
12. Informasi sistem (spesifikasi perangkat wajib dilaporkan)
13. Klasifikasi error (pesan bantuan, bukan notebook yang mati)
"""

from __future__ import annotations

import gc
import hashlib
import io
import itertools
import json
import math
import multiprocessing
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np
import psutil
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate

# ============================================================================
# 1. Konstanta dan label konfigurasi
# ============================================================================

#: Rata-rata dan simpangan baku per kanal RGB untuk EuroSAT (skala 0..1).
#: Nilai ini dipakai luas untuk EuroSAT RGB. Fungsi
#: :func:`compute_channel_stats` bisa dipakai untuk menghitung ulang dari subset
#: data yang benar-benar dipakai (hasilnya dicatat di results/environment.json).
EUROSAT_MEAN = (0.3444, 0.3803, 0.4078)
EUROSAT_STD = (0.2037, 0.1366, 0.1148)

#: Ukuran gambar EuroSAT (RGB version) = 64 x 64 piksel.
IMAGE_SIZE = 64

METHOD_SEQUENTIAL = "sequential"
METHOD_THREADING = "threading"
METHOD_MULTIPROCESSING = "multiprocessing"
METHODS = (METHOD_SEQUENTIAL, METHOD_THREADING, METHOD_MULTIPROCESSING)
METHOD_DISPLAY_NAMES = {
    METHOD_SEQUENTIAL: "Sequential",
    METHOD_THREADING: "Multithreading",
    METHOD_MULTIPROCESSING: "Multiprocessing",
}

WORKLOAD_LIGHT = "LIGHT"
WORKLOAD_HEAVY = "HEAVY"
WORKLOADS = (WORKLOAD_LIGHT, WORKLOAD_HEAVY)

STORAGE_DISK = "disk"   # gambar dibaca+didecode dari file JPEG setiap akses
STORAGE_RAM = "ram"     # gambar sudah didecode dan disimpan sebagai array uint8

BYTES_PER_GB = 1024 ** 3   # GB di proyek ini = GiB (seperti Task Manager)
BYTES_PER_MB = 1024 ** 2   # MB = MiB (unit yang dipakai nvidia-smi)
NAN = float("nan")


def config_label(method: str, workers: int) -> str:
    """Label konfigurasi yang enak dibaca, contoh ``'Multiprocessing (4)'``."""
    return f"{METHOD_DISPLAY_NAMES.get(method, method)} ({int(workers)})"


# ============================================================================
# 2. Reproducibility dan kontrol jumlah thread
# ============================================================================

def set_global_seed(seed: int) -> None:
    """Seed ``random``, NumPy, PyTorch CPU, dan semua device CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cudnn(deterministic: bool = False, benchmark: bool = True) -> None:
    """Pilih antara kernel cuDNN yang reproducible atau yang cepat.

    Untuk studi *performa sistem* biasanya ``deterministic=False``: hasil GPU
    yang identik bit-per-bit tidak dibutuhkan, sedangkan kernel deterministik
    bisa lebih lambat sehingga menodai pengukuran waktu.
    """
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(benchmark) and not deterministic


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` untuk worker DataLoader (resep resmi PyTorch).

    PyTorch sudah menyeed RNG torch tiap worker dengan ``base_seed + worker_id``;
    di sini nilai yang sama diteruskan ke NumPy dan ``random`` supaya augmentasi
    berbasis dua library itu juga reproducible.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_torch_generator(seed: int) -> torch.Generator:
    """Buat ``torch.Generator`` CPU yang diseed dengan ``seed``."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


class torch_intraop_threads:
    """Context manager yang mengubah sementara jumlah thread intra-op PyTorch.

    PyTorch bisa memecah SATU operasi tensor (misal ``normalize`` element-wise)
    ke banyak thread OpenMP. Worker DataLoader selalu berjalan dengan 1 thread
    intra-op, tetapi proses utama tidak. Tanpa kontrol ini baseline "sequential"
    diam-diam sudah multi-thread, dan thread pool akan meng-*oversubscribe* CPU
    (N thread x M thread OpenMP).

    ``None`` berarti biarkan nilai sekarang. Nilai yang aktif saat masuk selalu
    dipulihkan saat keluar, jadi satu run tidak pernah membocorkan setelan ke
    run berikutnya.
    """

    def __init__(self, num_threads: Optional[int]):
        self.num_threads = num_threads
        self._previous: Optional[int] = None

    def __enter__(self) -> "torch_intraop_threads":
        self._previous = torch.get_num_threads()
        if self.num_threads is not None:
            torch.set_num_threads(max(1, int(self.num_threads)))
        return self

    def __exit__(self, *exc_info) -> None:
        if self._previous is not None:
            torch.set_num_threads(self._previous)


def _single_intraop_thread() -> None:
    """Initializer thread pool: 1 thread intra-op per thread loader, sama persis
    seperti perilaku worker proses ``torch.utils.data`` (mencegah N x M thread)."""
    torch.set_num_threads(1)


# ============================================================================
# 3. Transform preprocessing (implementasi PIL, tanpa torchvision)
# ============================================================================
#
# Setiap transform adalah kelas top-level yang picklable. Semua memakai modul
# ``random`` standar, yang sudah diseed per worker oleh :func:`seed_worker`,
# sehingga augmentasi tetap reproducible pada sequential, thread, maupun proses.


class Compose:
    """Rangkaikan beberapa transform: ``Compose([a, b])(x) == b(a(x))``."""

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, image):
        for step in self.transforms:
            image = step(image)
        return image

    def __repr__(self) -> str:
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class ToTensor:
    """PIL RGB -> ``torch.float32`` tensor CHW dengan nilai di rentang [0, 1]."""

    def __call__(self, image: Image.Image) -> torch.Tensor:
        # np.array(..., copy=True) penting: array hasil np.asarray(PIL) bersifat
        # read-only, dan torch.from_numpy() atas array read-only memicu warning
        # "non-writable tensor". Salinan ini juga yang nanti dimodifikasi in-place
        # oleh Normalize, jadi tidak ada salinan tambahan yang terbuang.
        array = np.array(image, dtype=np.uint8, copy=True)
        if array.ndim == 2:                       # citra grayscale -> 3 kanal
            array = np.stack([array] * 3, axis=-1)
        tensor = torch.from_numpy(array)
        return tensor.permute(2, 0, 1).to(torch.float32).div_(255.0)

    def __repr__(self) -> str:
        return "ToTensor()"


class Normalize:
    """``(x - mean) / std`` per kanal, dikerjakan in-place pada tensor float."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, dtype=tensor.dtype).view(-1, 1, 1)
        std = torch.tensor(self.std, dtype=tensor.dtype).view(-1, 1, 1)
        return tensor.sub_(mean).div_(std)

    def __repr__(self) -> str:
        return f"Normalize(mean={self.mean}, std={self.std})"


class RandomCrop:
    """Padding nol di empat sisi, lalu potong jendela ``size x size`` acak.

    Ini resep augmentasi standar untuk citra kecil: model dipaksa mengenali
    objek walaupun posisinya bergeser beberapa piksel.
    """

    def __init__(self, size: int = IMAGE_SIZE, padding: int = 8):
        self.size = int(size)
        self.padding = int(padding)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.padding > 0:
            image = ImageOps.expand(image, border=self.padding, fill=0)
        width, height = image.size
        if width == self.size and height == self.size:
            return image
        left = random.randint(0, max(0, width - self.size))
        top = random.randint(0, max(0, height - self.size))
        return image.crop((left, top, left + self.size, top + self.size))

    def __repr__(self) -> str:
        return f"RandomCrop(size={self.size}, padding={self.padding})"


class RandomHorizontalFlip:
    """Cermin kiri-kanan dengan peluang ``p``."""

    def __init__(self, p: float = 0.5):
        self.p = float(p)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return image.transpose(Image.FLIP_LEFT_RIGHT)
        return image

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(p={self.p})"


def _adjust_hue(image: Image.Image, hue_factor: float) -> Image.Image:
    """Geser kanal Hue (rentang -0.5 .. 0.5) melalui ruang warna HSV."""
    if abs(hue_factor) < 1e-6:
        return image
    original_mode = image.mode
    hue, saturation, value = image.convert("HSV").split()
    hue_array = np.asarray(hue, dtype=np.int16)
    offset = int(round(hue_factor * 255.0))
    hue_array = ((hue_array + offset) % 256).astype(np.uint8)  # Hue melingkar
    hue = Image.fromarray(hue_array, mode="L")
    return Image.merge("HSV", (hue, saturation, value)).convert(original_mode)


class ColorJitter:
    """Ubah brightness, contrast, saturation, dan hue secara acak.

    Urutan operasi dibuat TETAP (brightness -> contrast -> saturation -> hue)
    supaya beban CPU tiap sampel mudah diprofil dan identik antar-metode.
    Tiga operasi pertama memakai ``PIL.ImageEnhance`` (kode C yang melepas GIL),
    operasi hue memakai konversi HSV + NumPy.
    """

    def __init__(self, brightness: float = 0.4, contrast: float = 0.4,
                 saturation: float = 0.4, hue: float = 0.1):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.brightness > 0:
            factor = random.uniform(max(0.0, 1 - self.brightness), 1 + self.brightness)
            image = ImageEnhance.Brightness(image).enhance(factor)
        if self.contrast > 0:
            factor = random.uniform(max(0.0, 1 - self.contrast), 1 + self.contrast)
            image = ImageEnhance.Contrast(image).enhance(factor)
        if self.saturation > 0:
            factor = random.uniform(max(0.0, 1 - self.saturation), 1 + self.saturation)
            image = ImageEnhance.Color(image).enhance(factor)
        if self.hue > 0:
            image = _adjust_hue(image, random.uniform(-self.hue, self.hue))
        return image

    def __repr__(self) -> str:
        return (f"ColorJitter(brightness={self.brightness}, contrast={self.contrast}, "
                f"saturation={self.saturation}, hue={self.hue})")


class GaussianBlur:
    """Blur Gaussian dengan radius acak (konvolusi di kode C milik Pillow)."""

    def __init__(self, radius: tuple[float, float] = (0.1, 1.5)):
        self.radius = (float(radius[0]), float(radius[1]))

    def __call__(self, image: Image.Image) -> Image.Image:
        radius = random.uniform(*self.radius)
        return image.filter(ImageFilter.GaussianBlur(radius=radius))

    def __repr__(self) -> str:
        return f"GaussianBlur(radius={self.radius})"


class RandomRotation:
    """Rotasi acak +-``degrees`` derajat dengan interpolasi bilinear.

    Tahap ini sengaja ditambahkan pada profil HEAVY: rotasi adalah salah satu
    operasi paling mahal di CPU, sehingga membuat pipeline benar-benar
    *CPU-bound* dan efek paralelisasi terlihat jelas.
    """

    def __init__(self, degrees: float = 15.0):
        self.degrees = float(degrees)

    def __call__(self, image: Image.Image) -> Image.Image:
        angle = random.uniform(-self.degrees, self.degrees)
        return image.rotate(angle, resample=Image.BILINEAR, expand=False)

    def __repr__(self) -> str:
        return f"RandomRotation(degrees={self.degrees})"


def build_transform(profile: str, mean: Sequence[float] = EUROSAT_MEAN,
                    std: Sequence[float] = EUROSAT_STD) -> Compose:
    """Kembalikan pipeline preprocessing untuk satu profil beban kerja.

    ``LIGHT`` : ToTensor -> Normalize
        Hampir tanpa kerja CPU. Dipakai untuk melihat kondisi ketika
        preprocessing BUKAN bottleneck, sehingga overhead paralelisasi
        (spawn proses, pickling, IPC) menjadi relatif besar.

    ``HEAVY`` : RandomCrop -> RandomHorizontalFlip -> RandomRotation ->
        ColorJitter -> GaussianBlur -> ToTensor -> Normalize
        Augmentasi realistis yang berat di CPU. Dipakai untuk melihat kondisi
        ketika preprocessing MEMANG bottleneck, sehingga paralelisasi punya
        ruang untuk memberi speedup.

    Objek pipeline bertipe sama dipakai oleh loader sequential, threading, dan
    multiprocessing, jadi beban kerja logisnya identik antar-metode.
    """
    profile = str(profile).upper()
    normalize = Normalize(mean, std)
    if profile == WORKLOAD_LIGHT:
        return Compose([ToTensor(), normalize])
    if profile == WORKLOAD_HEAVY:
        return Compose([
            RandomCrop(IMAGE_SIZE, padding=8),
            RandomHorizontalFlip(p=0.5),
            RandomRotation(degrees=15.0),
            ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            GaussianBlur(radius=(0.1, 1.5)),
            ToTensor(),
            normalize,
        ])
    raise ValueError(f"Profil beban kerja {profile!r} tidak dikenal; pilih salah satu dari {WORKLOADS}")


def build_eval_transform(mean: Sequence[float] = EUROSAT_MEAN,
                         std: Sequence[float] = EUROSAT_STD) -> Compose:
    """Pipeline untuk data uji: tanpa augmentasi acak (evaluasi harus stabil)."""
    return Compose([ToTensor(), Normalize(mean, std)])


def describe_transform(transform: Any) -> list[str]:
    """Daftar tahap sebuah ``Compose`` sebagai string yang bisa dibaca."""
    steps = getattr(transform, "transforms", [transform])
    return [repr(step) for step in steps]


def denormalize(image: torch.Tensor, mean: Sequence[float] = EUROSAT_MEAN,
                std: Sequence[float] = EUROSAT_STD) -> torch.Tensor:
    """Batalkan ``Normalize`` supaya tensor bisa ditampilkan (hasil di [0, 1])."""
    mean_t = torch.as_tensor(mean, dtype=image.dtype).view(-1, 1, 1)
    std_t = torch.as_tensor(std, dtype=image.dtype).view(-1, 1, 1)
    return (image * std_t + mean_t).clamp(0.0, 1.0)


# ============================================================================
# 4. Dataset EuroSAT: indeks, mode DISK, mode RAM, subset
# ============================================================================

@dataclass
class EuroSATIndex:
    """Daftar file dan label satu split EuroSAT, hasil membaca CSV resmi split."""

    root: str                    # folder yang memuat subfolder kelas
    relative_paths: np.ndarray   # array string, contoh 'Forest/Forest_12.jpg'
    labels: np.ndarray           # int64
    class_names: tuple[str, ...]
    split: str = ""

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def class_distribution(self) -> dict[str, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {self.class_names[int(v)]: int(c) for v, c in zip(values, counts)}


def load_label_map(root: str) -> tuple[str, ...]:
    """Baca ``label_map.json`` -> tuple nama kelas terurut berdasarkan indeks."""
    with open(os.path.join(root, "label_map.json"), "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    ordered = sorted(mapping.items(), key=lambda item: int(item[1]))
    return tuple(name for name, _ in ordered)


def load_eurosat_index(root: str, split: str = "train") -> EuroSATIndex:
    """Muat indeks satu split dari ``train.csv`` / ``validation.csv`` / ``test.csv``.

    CSV punya kolom: indeks tanpa nama, ``Filename`` (relatif terhadap ``root``),
    ``Label`` (int), dan ``ClassName``. Fungsi ini TIDAK membuka satu pun gambar,
    jadi murah dipanggil dari proses mana saja.
    """
    import pandas as pd  # lazy: worker spawn tidak perlu pandas

    csv_name = {"train": "train.csv", "val": "validation.csv",
                "validation": "validation.csv", "test": "test.csv"}[split.lower()]
    csv_path = os.path.join(root, csv_name)
    frame = pd.read_csv(csv_path)
    paths = frame["Filename"].astype(str).to_numpy()
    labels = frame["Label"].astype(np.int64).to_numpy()
    class_names = load_label_map(root)
    return EuroSATIndex(root=os.path.abspath(root), relative_paths=paths,
                        labels=labels, class_names=class_names, split=split)


def stratified_subset_indices(labels: Sequence[int], num_samples: Optional[int], seed: int) -> np.ndarray:
    """Pilih ``num_samples`` indeks dengan jumlah per kelas (hampir) sama.

    ``None`` atau nilai >= ukuran data mengembalikan semua indeks. Hasilnya
    terurut dan hanya bergantung pada ``seed``, sehingga SETIAP metode dan
    SETIAP pengulangan melihat subset yang sama persis.
    """
    labels = np.asarray(labels)
    total = len(labels)
    if num_samples is None or num_samples >= total:
        return np.arange(total)
    if num_samples <= 0:
        raise ValueError("num_samples harus positif")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class, remainder = divmod(int(num_samples), len(classes))
    chosen = []
    for position, cls in enumerate(classes):
        class_indices = np.flatnonzero(labels == cls)
        take = min(len(class_indices), per_class + (1 if position < remainder else 0))
        chosen.append(rng.choice(class_indices, size=take, replace=False))
    return np.sort(np.concatenate(chosen))


class EuroSATDiskDataset(Dataset):
    """Dataset map-style yang membaca file **JPEG dari disk** pada setiap akses.

    ``__getitem__`` melakukan tiga hal:

    1. **Baca file** dari disk (I/O; melepas GIL saat menunggu OS),
    2. **Decode JPEG** ke bitmap RGB (kode C Pillow; melepas GIL),
    3. **Transform** sesuai profil beban kerja.

    Mode ini paling realistis untuk pipeline Deep Learning sesungguhnya dan
    penting untuk analisis: karena langkah 1 dan 2 melepas GIL, **multithreading
    pun bisa memberi speedup di sini**, berbeda dari kerja Python murni.

    Objek ini sangat murah dipickle (hanya array string path + transform), jadi
    biaya start-up worker ``spawn`` tetap kecil. Bandingkan dengan
    :class:`EuroSATMemoryDataset`.
    """

    def __init__(self, root: str, relative_paths: Sequence[str], labels: Sequence[int],
                 transform: Optional[Callable] = None):
        self.root = str(root)
        self.relative_paths = np.asarray(relative_paths, dtype=object)
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.relative_paths) != len(self.labels):
            raise ValueError("relative_paths dan labels harus sama panjang")
        self.transform = transform

    @classmethod
    def from_index(cls, index: EuroSATIndex, subset: Optional[Sequence[int]] = None,
                   transform: Optional[Callable] = None) -> "EuroSATDiskDataset":
        paths, labels = index.relative_paths, index.labels
        if subset is not None:
            subset = np.asarray(subset, dtype=np.int64)
            paths, labels = paths[subset], labels[subset]
        return cls(index.root, paths, labels, transform)

    def with_transform(self, transform: Optional[Callable]) -> "EuroSATDiskDataset":
        """Dataset yang sama dengan pipeline transform berbeda (tanpa menyalin data)."""
        return EuroSATDiskDataset(self.root, self.relative_paths, self.labels, transform)

    def __len__(self) -> int:
        return len(self.labels)

    def path_of(self, index: int) -> str:
        return os.path.join(self.root, str(self.relative_paths[index]))

    def __getitem__(self, index: int):
        with open(self.path_of(index), "rb") as handle:
            raw = handle.read()                       # (1) baca file: I/O
        image = Image.open(io.BytesIO(raw))
        image = image.convert("RGB")                  # (2) decode JPEG: kode C
        if self.transform is not None:
            image = self.transform(image)             # (3) preprocessing
        return image, int(self.labels[index])

    @property
    def storage_mode(self) -> str:
        return STORAGE_DISK


class EuroSATMemoryDataset(Dataset):
    """Dataset map-style di atas array uint8 ``(N, 64, 64, 3)`` yang sudah didecode.

    Hanya gambar mentah yang disimpan di RAM; transform tetap dijalankan
    on-the-fly di ``__getitem__``, jadi tensor hasil augmentasi tidak pernah
    ditimbun dan pemakaian memori tetap terbatas berapa pun jumlah epoch.

    Perhatikan konsekuensi ``spawn``: setiap worker menerima **salinan sendiri**
    array ``images`` melalui pickling. Biaya salin itu adalah bagian dari
    overhead start-up worker yang diukur benchmark ini, dan menjadi penjelasan
    utama mengapa multiprocessing bisa kalah pada training pendek.
    """

    def __init__(self, images: np.ndarray, labels: Sequence[int],
                 transform: Optional[Callable] = None):
        images = np.asarray(images)
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
            raise ValueError(f"Butuh array uint8 berbentuk (N, H, W, 3); diterima {images.dtype} {images.shape}")
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.images) != len(self.labels):
            raise ValueError("images dan labels harus sama panjang")
        self.transform = transform

    def with_transform(self, transform: Optional[Callable]) -> "EuroSATMemoryDataset":
        return EuroSATMemoryDataset(self.images, self.labels, transform)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])   # HWC uint8 -> PIL (tanpa decode JPEG)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])

    @property
    def raw_nbytes(self) -> int:
        return int(self.images.nbytes)

    @property
    def storage_mode(self) -> str:
        return STORAGE_RAM


def preload_to_memory(disk_dataset: EuroSATDiskDataset, num_workers: int = 0,
                      progress_every: int = 0) -> EuroSATMemoryDataset:
    """Decode seluruh gambar milik ``disk_dataset`` ke satu array uint8 di RAM.

    Dijalankan SEBELUM benchmark dimulai (jadi tidak masuk hitungan waktu).
    ``num_workers > 0`` memakai thread untuk mempercepat decode, karena decode
    JPEG Pillow melepas GIL.
    """
    count = len(disk_dataset)
    images = np.empty((count, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    def decode(position: int) -> int:
        with open(disk_dataset.path_of(position), "rb") as handle:
            raw = handle.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        images[position] = np.asarray(image, dtype=np.uint8)
        return position

    if num_workers and num_workers > 1:
        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            for done, _ in enumerate(pool.map(decode, range(count)), start=1):
                if progress_every and done % progress_every == 0:
                    print(f"\r  preload {done}/{count}", end="", flush=True)
    else:
        for position in range(count):
            decode(position)
            if progress_every and (position + 1) % progress_every == 0:
                print(f"\r  preload {position + 1}/{count}", end="", flush=True)
    if progress_every:
        print(f"\r  preload {count}/{count} selesai")
    return EuroSATMemoryDataset(images, disk_dataset.labels, disk_dataset.transform)


def compute_channel_stats(dataset: Dataset, max_samples: int = 2000, seed: int = 0) -> dict:
    """Hitung mean/std per kanal RGB (skala 0..1) dari sebagian sampel.

    Dipakai sekali untuk mencatat statistik dataset di laporan; bukan bagian
    dari region yang diukur waktunya.
    """
    base = dataset.with_transform(None) if hasattr(dataset, "with_transform") else dataset
    total = len(base)
    rng = np.random.default_rng(seed)
    picks = rng.choice(total, size=min(int(max_samples), total), replace=False)
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixels = 0
    for position in picks:
        image, _ = base[int(position)]
        array = np.asarray(image, dtype=np.float64) / 255.0
        channel_sum += array.sum(axis=(0, 1))
        channel_sq_sum += (array ** 2).sum(axis=(0, 1))
        pixels += array.shape[0] * array.shape[1]
    mean = channel_sum / pixels
    std = np.sqrt(np.maximum(channel_sq_sum / pixels - mean ** 2, 0.0))
    return {"n_samples": int(len(picks)), "mean": [float(v) for v in mean],
            "std": [float(v) for v in std]}


class WorkerIdentityDataset(Dataset):
    """Dataset mini yang melaporkan *siapa* yang memproses setiap sampel.

    Setiap item adalah ``tensor([pid, native_thread_id, index])``. Dipakai untuk
    membuktikan secara empiris bahwa thread berbagi satu PID, sedangkan worker
    DataLoader adalah proses terpisah dengan PID masing-masing. ``time.sleep``
    singkat melepas GIL sehingga pekerjaan terlihat menyebar ke banyak thread.
    """

    def __init__(self, num_samples: int = 512, delay_sec: float = 0.0005):
        self.num_samples = int(num_samples)
        self.delay_sec = float(delay_sec)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return torch.tensor([os.getpid(), threading.get_native_id(), index], dtype=torch.int64)


# ============================================================================
# 5. Sampler bersama: komposisi batch identik di semua metode
# ============================================================================

class EpochSeededSampler(Sampler[int]):
    """Pengacakan yang hanya bergantung pada ``(seed, epoch)``.

    DataLoader sequential, ThreadedBatchLoader, dan DataLoader multiprocessing
    memakai sampler ini, jadi pada setiap epoch ketiganya mengunjungi sampel
    yang sama dalam urutan yang sama. Panggil :meth:`set_epoch` sebelum tiap
    epoch. Sampler selalu berjalan di proses utama, termasuk saat memakai
    ``persistent_workers``.
    """

    def __init__(self, num_samples: int, seed: int, shuffle: bool = True):
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self.num_samples))
        generator = make_torch_generator(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.num_samples, generator=generator).tolist())

    def __len__(self) -> int:
        return self.num_samples


# ============================================================================
# 6. LoaderSettings, ThreadedBatchLoader, dan factory loader
# ============================================================================

@dataclass
class LoaderSettings:
    """Setelan yang harus IDENTIK untuk ketiga strategi (adil secara konstruksi)."""

    batch_size: int = 128
    prefetch_factor: int = 2            # jumlah batch "in flight" per worker/thread
    persistent_workers: bool = True     # hanya berlaku saat num_workers > 0
    pin_memory: bool = False            # memori host page-locked -> transfer H2D lebih cepat
    multiprocessing_context: Optional[str] = None  # None = default OS ("spawn" di Windows)
    timeout_sec: float = 300.0          # batas waktu per batch untuk worker proses
    drop_last: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _pin_memory_recursive(batch: Any) -> Any:
    """Pin semua tensor di dalam struktur batch (mungkin bersarang)."""
    if isinstance(batch, torch.Tensor):
        return batch.pin_memory()
    if isinstance(batch, (list, tuple)):
        return type(batch)(_pin_memory_recursive(item) for item in batch)
    if isinstance(batch, dict):
        return {key: _pin_memory_recursive(value) for key, value in batch.items()}
    return batch


class ThreadedBatchLoader:
    """Loader mini-batch multithreading sejati berbasis ``ThreadPoolExecutor``.

    Dirancang meniru ``torch.utils.data.DataLoader`` sedekat mungkin supaya
    satu-satunya perbedaan terhadap varian multiprocessing adalah
    **thread vs proses**:

    * indeks berasal dari :class:`EpochSeededSampler` yang sama;
    * satu task = satu batch lengkap (``batch_size`` kali ``dataset[i]``
      dilanjutkan ``default_collate``), persis seperti kerja satu worker
      DataLoader;
    * paling banyak ``num_threads * prefetch_factor`` batch berada in-flight:
      task disubmit lewat jendela terbatas, bukan seluruh epoch sekaligus,
      sehingga pemakaian memori tetap terbatas;
    * batch dikembalikan dalam urutan sampler, jadi label selalu cocok dengan
      gambarnya.

    Semua thread hidup di dalam SATU proses dan berbagi memori (tanpa pickling,
    tanpa IPC), tetapi bytecode Python di thread-thread itu diserialkan oleh
    **GIL**. Karena ``open()``/``read()`` dan decode JPEG Pillow melepas GIL,
    loader ini tetap bisa memberi speedup pada dataset berbasis file.
    """

    def __init__(self, dataset: Dataset, batch_size: int, num_threads: int,
                 sampler: Optional[Sampler] = None, prefetch_factor: int = 2,
                 pin_memory: bool = False, drop_last: bool = False,
                 collate_fn: Callable = default_collate):
        if num_threads < 1:
            raise ValueError("num_threads harus >= 1")
        if prefetch_factor < 1:
            raise ValueError("prefetch_factor harus >= 1")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_threads = int(num_threads)
        self.sampler = sampler if sampler is not None else range(len(dataset))
        self.prefetch_factor = int(prefetch_factor)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn

    @property
    def max_in_flight(self) -> int:
        """Batas atas jumlah batch yang sudah disubmit tetapi belum dikonsumsi."""
        return self.num_threads * self.prefetch_factor

    def __len__(self) -> int:
        n = len(self.sampler)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def _batch_indices(self) -> Iterator[list[int]]:
        iterator = iter(self.sampler)
        while True:
            chunk = list(itertools.islice(iterator, self.batch_size))
            if not chunk or (self.drop_last and len(chunk) < self.batch_size):
                return
            yield chunk

    def _load_batch(self, indices: list[int]):
        """Berjalan di dalam worker thread: fetch -> transform -> collate (-> pin)."""
        batch = self.collate_fn([self.dataset[i] for i in indices])
        if self.pin_memory:
            batch = _pin_memory_recursive(batch)
        return batch

    def __iter__(self):
        executor = ThreadPoolExecutor(max_workers=self.num_threads,
                                      thread_name_prefix="loader-thread",
                                      initializer=_single_intraop_thread)
        pending: deque = deque()
        batch_source = self._batch_indices()
        try:
            for indices in itertools.islice(batch_source, self.max_in_flight):
                pending.append(executor.submit(self._load_batch, indices))
            while pending:
                batch = pending.popleft().result()   # meneruskan exception dari thread
                next_indices = next(batch_source, None)
                if next_indices is not None:        # jaga jendela prefetch tetap penuh
                    pending.append(executor.submit(self._load_batch, next_indices))
                yield batch
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)


def create_loader(method: str, num_workers: int, dataset: Dataset, sampler: Sampler,
                  settings: LoaderSettings, seed: int = 0):
    """Bangun loader untuk satu konfigurasi eksperimen.

    ``sequential``      -> ``DataLoader(num_workers=0)``: semua kerja di proses utama.
    ``threading``       -> :class:`ThreadedBatchLoader` dengan ``num_workers`` thread.
    ``multiprocessing`` -> ``DataLoader(num_workers=N)``: N proses worker.
    """
    method = str(method).lower()
    if method == METHOD_SEQUENTIAL:
        if num_workers != 0:
            raise ValueError("Baseline sequential wajib memakai num_workers=0")
        return DataLoader(dataset, batch_size=settings.batch_size, sampler=sampler,
                          num_workers=0, pin_memory=settings.pin_memory,
                          drop_last=settings.drop_last, generator=make_torch_generator(seed))
    if method == METHOD_THREADING:
        return ThreadedBatchLoader(dataset, batch_size=settings.batch_size,
                                   num_threads=num_workers, sampler=sampler,
                                   prefetch_factor=settings.prefetch_factor,
                                   pin_memory=settings.pin_memory, drop_last=settings.drop_last)
    if method == METHOD_MULTIPROCESSING:
        if num_workers < 1:
            raise ValueError("multiprocessing butuh num_workers >= 1")
        return DataLoader(dataset, batch_size=settings.batch_size, sampler=sampler,
                          num_workers=num_workers,
                          persistent_workers=settings.persistent_workers,
                          prefetch_factor=settings.prefetch_factor,
                          pin_memory=settings.pin_memory, drop_last=settings.drop_last,
                          worker_init_fn=seed_worker, generator=make_torch_generator(seed),
                          multiprocessing_context=settings.multiprocessing_context,
                          timeout=settings.timeout_sec)
    raise ValueError(f"Metode {method!r} tidak dikenal; pilih salah satu dari {METHODS}")


def close_loader(loader: Any) -> None:
    """Matikan worker persisten supaya tidak mengganggu pengukuran berikutnya."""
    if loader is None or isinstance(loader, ThreadedBatchLoader):
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        try:
            iterator._shutdown_workers()
        except Exception:   # worker sudah mati: tidak ada yang perlu dibersihkan
            pass
        loader._iterator = None


def effective_start_method(settings: Optional[LoaderSettings] = None) -> str:
    """Start method yang benar-benar dipakai worker (mis. ``'spawn'`` di Windows)."""
    requested = settings.multiprocessing_context if settings is not None else None
    if requested:
        return str(requested)
    return (multiprocessing.get_start_method(allow_none=True)
            or multiprocessing.get_context().get_start_method())


def probe_worker_identity(method: str, num_workers: int, settings: LoaderSettings,
                          num_samples: int = 256, seed: int = 0) -> dict:
    """Jalankan :class:`WorkerIdentityDataset` lewat loader, hitung PID dan thread ID.

    Ini bukti empiris untuk laporan: ``threading`` -> 1 PID dengan banyak thread
    ID, ``multiprocessing`` -> beberapa PID berbeda dari PID proses utama.
    """
    dataset = WorkerIdentityDataset(num_samples)
    sampler = EpochSeededSampler(len(dataset), seed, shuffle=False)
    probe_settings = LoaderSettings(**{**settings.to_dict(), "batch_size": 32,
                                       "pin_memory": False, "persistent_workers": False})
    loader = create_loader(method, num_workers, dataset, sampler, probe_settings, seed)
    try:
        rows = torch.cat([batch for batch in loader])
    finally:
        close_loader(loader)
    pids = sorted(set(rows[:, 0].tolist()))
    thread_ids = sorted(set(rows[:, 1].tolist()))
    in_order = bool(torch.equal(rows[:, 2], torch.arange(num_samples)))
    return {"method": method, "workers": int(num_workers), "main_pid": os.getpid(),
            "distinct_pids": len(pids), "pids": pids,
            "distinct_thread_ids": len(thread_ids),
            "uses_main_pid_only": pids == [os.getpid()],
            "samples_in_order": in_order}


# ============================================================================
# 7. Monitoring sumber daya (CPU, RAM, proses anak, GPU, VRAM)
# ============================================================================

def nvidia_smi_path() -> Optional[str]:
    """Path absolut ``nvidia-smi`` atau ``None`` bila tidak terpasang."""
    return shutil.which("nvidia-smi")


def cuda_device_uuid(device: Any) -> Optional[str]:
    """UUID gaya NVML (``'GPU-...'``) untuk device CUDA, atau ``None``."""
    try:
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    except Exception:
        return None


class GPUQuery:
    """Baca utilisasi GPU (%) dan VRAM terpakai (MB) untuk satu GPU NVIDIA.

    Backend dicoba berurutan untuk ``backend="auto"``:

    1. ``nvml``       : NVIDIA Management Library via ``pynvml``
                        (paket ``nvidia-ml-py``). Data sama dengan nvidia-smi,
                        jauh lebih murah dipanggil berulang.
    2. ``nvidia-smi`` : program command-line, dipanggil lewat ``subprocess``.
    3. ``none``       : tidak ada tooling NVIDIA; :meth:`read` -> ``(nan, nan)``.

    Tidak pernah melempar exception: driver yang tidak ada cukup menghasilkan
    NaN sehingga eksperimen tetap jalan.

    Catatan penting untuk laporan: nilai ini adalah utilisasi GPU SE-DEVICE
    (termasuk desktop dan aplikasi lain), dan tetap terbaca meskipun PyTorch
    berjalan di CPU. Kalau training memakai CPU, angka GPU mendekati 0 dan itu
    justru bukti bahwa GPU tidak dipakai.
    """

    #: Nama proses helper yang TIDAK boleh dihitung sebagai worker eksperimen.
    HELPER_PROCESS_NAMES = ("nvidia-smi", "nvidia-smi.exe", "conhost", "conhost.exe")

    def __init__(self, backend: str = "auto", device_index: int = 0,
                 device_uuid: Optional[str] = None, min_interval_sec: float = 1.0):
        self.requested_backend = (backend or "auto").lower()
        self.device_index = int(device_index)
        self.device_uuid = device_uuid
        # Membaca lewat nvidia-smi berarti MEMBUAT PROSES BARU setiap kali (puluhan
        # milidetik). Kalau dipanggil tiap cuplikan monitor, biayanya terlihat di
        # hasil pengukuran. Karena itu hasil bacaan di-cache minimal
        # ``min_interval_sec`` detik. Backend NVML jauh lebih murah; pasang paket
        # ``nvidia-ml-py`` agar backend itu yang terpakai.
        self.min_interval_sec = float(min_interval_sec)
        self.backend = "none"
        self._nvml = None
        self._handle = None
        self._cached: tuple[float, float] = (NAN, NAN)
        self._cached_at = -math.inf
        if self.requested_backend in ("auto", "nvml") and self._init_nvml():
            self.backend = "nvml"
            self.min_interval_sec = 0.0        # NVML murah, tidak perlu cache
        elif self.requested_backend in ("auto", "nvidia-smi") and nvidia_smi_path() is not None:
            if not math.isnan(self._read_nvidia_smi()[0]):
                self.backend = "nvidia-smi"

    @property
    def available(self) -> bool:
        return self.backend != "none"

    def _init_nvml(self) -> bool:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml   # paket "nvidia-ml-py"
            pynvml.nvmlInit()
            self._handle = (pynvml.nvmlDeviceGetHandleByUUID(self.device_uuid)
                            if self.device_uuid
                            else pynvml.nvmlDeviceGetHandleByIndex(self.device_index))
            self._nvml = pynvml
            return True
        except Exception:
            self._nvml, self._handle = None, None
            return False

    def _read_nvidia_smi(self) -> tuple[float, float]:
        executable = nvidia_smi_path()
        if executable is None:
            return NAN, NAN
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # tanpa kedip konsol
        try:
            result = subprocess.run(
                [executable, f"--id={self.device_uuid or self.device_index}",
                 "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, creationflags=creationflags)
            util_text, mem_text = result.stdout.strip().splitlines()[0].split(",")[:2]
            return float(util_text), float(mem_text)
        except Exception:
            return NAN, NAN

    def read(self) -> tuple[float, float]:
        """Kembalikan ``(utilisasi_gpu_persen, vram_terpakai_mb)``; NaN bila tidak ada.

        Hasil di-cache selama ``min_interval_sec`` supaya pembacaan yang mahal
        (nvidia-smi) tidak ikut terhitung sebagai waktu eksperimen.
        """
        if self.backend == "none":
            return NAN, NAN
        now = time.perf_counter()
        if now - self._cached_at < self.min_interval_sec:
            return self._cached
        if self.backend == "nvml":
            try:
                utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                value = (float(utilization.gpu), float(memory.used) / BYTES_PER_MB)
            except Exception:
                value = (NAN, NAN)
        else:
            value = self._read_nvidia_smi()
        self._cached, self._cached_at = value, time.perf_counter()
        return value

    def name(self) -> Optional[str]:
        """Nama GPU yang dipantau (untuk laporan spesifikasi perangkat)."""
        if self.backend == "nvml":
            try:
                value = self._nvml.nvmlDeviceGetName(self._handle)
                return value.decode() if isinstance(value, bytes) else str(value)
            except Exception:
                return None
        executable = nvidia_smi_path()
        if executable is None:
            return None
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            result = subprocess.run([executable, "--query-gpu=name",
                                     "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=5,
                                    creationflags=creationflags)
            return result.stdout.strip().splitlines()[0].strip() or None
        except Exception:
            return None

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml, self._handle = None, None
            self.backend = "none"


def _cpu_busy_and_total(times: Any) -> tuple[float, float]:
    """Detik CPU sibuk dan total dari ``psutil.cpu_times()`` (rumus psutil sendiri)."""
    total = sum(times) - getattr(times, "guest", 0.0) - getattr(times, "guest_nice", 0.0)
    busy = total - times.idle - getattr(times, "iowait", 0.0)
    return busy, total


class ResourceMonitor:
    """Thread latar yang mencuplik pemakaian sumber daya setiap ``interval_sec``.

    Setiap cuplikan mewakili tepat satu interval sejak cuplikan sebelumnya dan
    mencatat:

    * ``cpu_percent``      : utilisasi CPU seluruh sistem (100 % = semua core
      logis sibuk), dihitung dari delta ``psutil.cpu_times()`` yang disimpan di
      objek ini, jadi benar dari thread mana pun cuplikan diambil;
    * ``proc_cpu_cores``   : CPU yang dipakai EKSPERIMEN INI saja (proses utama +
      seluruh proses anak/worker), dalam satuan "core sibuk";
    * ``main_cpu_cores``   : CPU proses utama saja (seluruh thread-nya);
    * ``ram_used_gb``      : RAM sistem yang terpakai (``psutil.virtual_memory``);
    * ``proc_rss_gb``      : resident memory (working set) pohon proses ini;
    * ``n_child_processes``: jumlah proses anak yang hidup (bukti multiprocessing);
    * ``gpu_percent`` / ``vram_mb`` : dari :class:`GPUQuery` (NaN bila tidak ada).

    Pakai sebagai context manager, atau panggil :meth:`start` / :meth:`stop`.
    Ringkasan atas suatu jendela waktu memberi bobot tiap cuplikan sebesar
    panjang interval yang diwakilinya.

    Overhead: satu thread Python bangun setiap ``interval_sec``. Daftar proses
    anak diperbarui paling cepat setiap ``children_refresh_sec`` karena
    enumerasi proses di Windows adalah bagian yang mahal.
    """

    def __init__(self, interval_sec: float = 0.25, gpu_query: Optional[GPUQuery] = None,
                 track_process_tree: bool = True, children_refresh_sec: float = 1.0):
        self.interval_sec = float(interval_sec)
        self.gpu_query = gpu_query
        self.track_process_tree = track_process_tree
        self.children_refresh_sec = float(children_refresh_sec)
        self.samples: list[dict] = []
        self.marks: list[tuple[float, str]] = []
        self.errors = 0
        self.last_error: Optional[str] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._process = psutil.Process(os.getpid())
        self._children: dict[int, psutil.Process] = {}
        self._children_listed_at = -math.inf
        self._cpu_seconds: dict[int, float] = {}
        self._wall_t0 = 0.0
        self._cpu_prev: Optional[tuple[float, float]] = None
        self._t_last: Optional[float] = None
        self.t0: Optional[float] = None

    # -- daur hidup ----------------------------------------------------------
    def start(self) -> "ResourceMonitor":
        if self._thread is not None:
            raise RuntimeError("ResourceMonitor sudah berjalan")
        with self._lock:
            self._wall_t0 = time.time()
            self._children_listed_at = -math.inf
            self._cpu_seconds = {}
            self._process_tree(dt_sec=0.0)   # siapkan baseline proses utama + worker persisten
            self._cpu_prev = _cpu_busy_and_total(psutil.cpu_times())
            self.t0 = self._t_last = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="ResourceMonitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "ResourceMonitor":
        if self._thread is None:
            return self
        self._stop_event.set()
        self._thread.join(timeout=max(5.0, 4 * self.interval_sec))
        self._thread = None
        self.sample_now()   # tutup interval terakhir (parsial)
        return self

    def __enter__(self) -> "ResourceMonitor":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def refresh_children(self) -> None:
        """Paksa daftar proses anak diperbarui pada cuplikan berikutnya."""
        self._children_listed_at = -math.inf

    # -- pencuplikan ---------------------------------------------------------
    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            self.sample_now()

    def _system_cpu_percent(self) -> float:
        busy, total = _cpu_busy_and_total(psutil.cpu_times())
        previous, self._cpu_prev = self._cpu_prev, (busy, total)
        if previous is None or total - previous[1] <= 0:
            return NAN
        return min(100.0, max(0.0, 100.0 * (busy - previous[0]) / (total - previous[1])))

    @staticmethod
    def _cpu_seconds_of(process: psutil.Process) -> float:
        times = process.cpu_times()
        return times.user + times.system

    def _process_tree(self, dt_sec: float) -> tuple[float, float, float, int]:
        """``(core pohon, core proses utama, RSS pohon GB, jumlah anak)``.

        CPU dihitung dari akumulasi detik CPU, jadi tidak ada yang hilang antar
        cuplikan: worker yang dibuat setelah :meth:`start` dihitung sejak
        pembuatannya (biaya spawn + import-nya masuk ke cuplikan pertama yang
        melihatnya).
        """
        cpu_seconds_used, main_seconds_used, rss_bytes = 0.0, NAN, 0
        try:
            current = self._cpu_seconds_of(self._process)
            main_seconds_used = current - self._cpu_seconds.get(self._process.pid, current)
            self._cpu_seconds[self._process.pid] = current
            cpu_seconds_used += main_seconds_used
            rss_bytes += self._process.memory_info().rss
        except psutil.Error:
            pass
        now = time.perf_counter()
        if now - self._children_listed_at >= self.children_refresh_sec:
            try:
                listed = {}
                for child in self._process.children(recursive=True):
                    # Proses helper monitoring (nvidia-smi) BUKAN worker eksperimen;
                    # kalau ikut dihitung, CPU-nya salah dibebankan ke pipeline data.
                    try:
                        if child.name().lower() in GPUQuery.HELPER_PROCESS_NAMES:
                            continue
                    except psutil.Error:
                        continue
                    listed[child.pid] = child
            except psutil.Error:
                listed = dict(self._children)
            for pid, child in listed.items():
                if pid in self._children:
                    continue
                try:
                    created_after_start = child.create_time() >= self._wall_t0 - 0.05
                    self._cpu_seconds[pid] = 0.0 if created_after_start else self._cpu_seconds_of(child)
                except psutil.Error:
                    continue
                self._children[pid] = child
            for pid in list(self._children):
                if pid not in listed:
                    del self._children[pid]
                    self._cpu_seconds.pop(pid, None)
            self._children_listed_at = now
        alive = 0
        for pid, child in list(self._children.items()):
            try:
                current = self._cpu_seconds_of(child)
                cpu_seconds_used += current - self._cpu_seconds.get(pid, current)
                self._cpu_seconds[pid] = current
                rss_bytes += child.memory_info().rss
                alive += 1
            except psutil.Error:   # worker mati di antara dua enumerasi
                del self._children[pid]
                self._cpu_seconds.pop(pid, None)
        cores = cpu_seconds_used / dt_sec if dt_sec > 0 else NAN
        main_cores = main_seconds_used / dt_sec if dt_sec > 0 else NAN
        return cores, main_cores, rss_bytes / BYTES_PER_GB, alive

    def sample_now(self, include_gpu: bool = True) -> Optional[float]:
        """Ambil satu cuplikan sekarang (thread-safe); mengembalikan timestamp.

        ``include_gpu=False`` dipakai untuk cuplikan BATAS yang diambil dari
        thread utama tepat sebelum/sesudah region yang diukur. Pembacaan GPU lewat
        ``nvidia-smi`` bisa memakan puluhan milidetik, dan waktu itu akan dipakai
        worker untuk menyiapkan batch, sehingga metode paralel mendapat "start
        gratis" dan hasilnya terlihat lebih cepat dari kenyataan.
        """
        with self._lock:
            try:
                now = time.perf_counter()
                dt_sec = now - (self._t_last or now)
                cpu_percent = self._system_cpu_percent()
                memory = psutil.virtual_memory()
                if self.track_process_tree:
                    proc_cores, main_cores, rss_gb, children = self._process_tree(dt_sec)
                else:
                    proc_cores, main_cores, rss_gb, children = NAN, NAN, NAN, 0
                gpu_percent, vram_mb = (self.gpu_query.read()
                                        if (include_gpu and self.gpu_query is not None)
                                        else (NAN, NAN))
                self.samples.append({
                    "t_abs": now,
                    "t_sec": now - (self.t0 or now),
                    "dt_sec": dt_sec,
                    "cpu_percent": cpu_percent,
                    "ram_used_gb": (memory.total - memory.available) / BYTES_PER_GB,
                    "proc_cpu_cores": proc_cores,
                    "main_cpu_cores": main_cores,
                    "proc_rss_gb": rss_gb,
                    "n_child_processes": children,
                    "gpu_percent": gpu_percent,
                    "vram_mb": vram_mb,
                })
                self._t_last = now
                return now
            except Exception as exc:   # monitoring tidak boleh menjatuhkan eksperimen
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                return None

    def mark(self, label: str) -> None:
        """Simpan timestamp berlabel (misal batas epoch) untuk grafik timeline."""
        self.marks.append((time.perf_counter() - (self.t0 or time.perf_counter()), label))

    # -- ringkasan -----------------------------------------------------------
    def summarize(self, start: Optional[float] = None, end: Optional[float] = None) -> dict:
        """Agregasi cuplikan yang intervalnya berakhir di dalam ``(start, end]``.

        Berikan ``end`` berupa timestamp hasil :meth:`sample_now` tepat setelah
        region yang diukur, supaya interval terakhir (parsial) ikut terhitung.
        """
        with self._lock:
            samples = list(self.samples)
        if start is not None:
            samples = [s for s in samples if s["t_abs"] > start]
        if end is not None:
            inside = [s for s in samples if s["t_abs"] <= end + 1e-9]
            samples = inside or samples[:1]
        summary = {"n_monitor_samples": len(samples)}

        def valid(value) -> bool:
            return value is not None and not (isinstance(value, float) and math.isnan(value))

        def weighted_mean(key: str) -> float:
            pairs = [(s[key], max(s["dt_sec"], 1e-6)) for s in samples if valid(s.get(key))]
            if not pairs:
                return NAN
            total_weight = sum(weight for _, weight in pairs)
            return sum(value * weight for value, weight in pairs) / total_weight

        # Interval penutup yang sangat pendek (beberapa ms) dikuantisasi oleh tick
        # OS (~15,6 ms di Windows) dan bisa terbaca 0 % atau beberapa "core";
        # interval seperti itu tidak boleh menentukan nilai maksimum.
        long_enough = [s for s in samples if s["dt_sec"] >= 0.2 * self.interval_sec] or samples

        def maximum(key: str) -> float:
            values = [s[key] for s in long_enough if valid(s.get(key))]
            return max(values) if values else NAN

        summary.update({
            "avg_cpu_percent": weighted_mean("cpu_percent"),
            "max_cpu_percent": maximum("cpu_percent"),
            "avg_proc_cpu_cores": weighted_mean("proc_cpu_cores"),
            "max_proc_cpu_cores": maximum("proc_cpu_cores"),
            "avg_main_cpu_cores": weighted_mean("main_cpu_cores"),
            "avg_ram_gb": weighted_mean("ram_used_gb"),
            "max_ram_gb": maximum("ram_used_gb"),
            "avg_rss_gb": weighted_mean("proc_rss_gb"),
            "max_rss_gb": maximum("proc_rss_gb"),
            "avg_gpu_percent": weighted_mean("gpu_percent"),
            "max_gpu_percent": maximum("gpu_percent"),
            "max_vram_mb": maximum("vram_mb"),
            "max_child_processes": maximum("n_child_processes"),
        })
        return summary

    def timeline(self) -> list[dict]:
        """Salinan semua cuplikan (untuk grafik time-series / ekspor CSV)."""
        with self._lock:
            return [dict(s) for s in self.samples]


# ============================================================================
# 8. Model dan utilitas device
# ============================================================================

class SmallCNN(nn.Module):
    """CNN ringkas untuk EuroSAT 64x64: 3 blok (Conv-BN-ReLU-MaxPool) + head.

    64 -> 32 -> 16 -> 8 piksel, lalu ``AdaptiveAvgPool2d(1)`` dan satu ``Linear``.
    ``width`` menskalakan jumlah kanal (width, 2*width, 4*width).

    Model sengaja dibuat KECIL: komputasi model yang singkat membuat efek
    pipeline data terlihat jelas. Menaikkan ``width`` menggeser bottleneck ke
    sisi komputasi (GPU/CPU) - ini bisa dipakai sebagai eksperimen tambahan.
    """

    def __init__(self, num_classes: int = 10, width: int = 32):
        super().__init__()
        c1, c2, c3 = width, 2 * width, 4 * width
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.pool(self.features(x)), 1))


def count_parameters(model: nn.Module) -> int:
    """Jumlah parameter yang dilatih."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def synchronize(device: torch.device) -> None:
    """Tunggu kernel CUDA yang masih dalam antrean supaya ``perf_counter`` valid.

    Tanpa ini, pengukuran waktu di GPU menyesatkan: panggilan CUDA bersifat
    asynchronous, jadi Python bisa "selesai" padahal GPU masih bekerja.
    """
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def free_cuda_memory() -> None:
    """Lepaskan cache memori CUDA (dipakai setelah out-of-memory)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_device(force_cpu: bool = False) -> torch.device:
    """Pilih device: CUDA bila tersedia dan tidak dipaksa CPU."""
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def warmup_device(device: torch.device, model_width: int, num_classes: int,
                  train_batch_sizes: Sequence[int], eval_batch_sizes: Sequence[int] = (),
                  steps: int = 5) -> float:
    """Latih beberapa step pada data acak dengan semua bentuk batch yang dipakai.

    Dengan ``cudnn.benchmark=True`` cuDNN mengautotune kernel PER bentuk input,
    dan konteks CUDA diinisialisasi secara lazy. Pemanasan dengan batch penuh,
    batch terakhir (parsial), dan batch evaluasi memastikan tidak ada konfigurasi
    terukur yang menanggung biaya sekali-pakai tersebut. Di CPU, pemanasan ini
    juga menghangatkan alokator dan cache. Mengembalikan detik yang terpakai.
    """
    device = torch.device(device)
    model, optimizer = None, None
    try:
        model = SmallCNN(num_classes=num_classes, width=model_width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        synchronize(device)
        start = time.perf_counter()
        model.train()
        for batch_size in sorted({int(b) for b in train_batch_sizes if int(b) > 0}):
            images = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            labels = torch.randint(0, num_classes, (batch_size,), device=device)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                criterion(model(images), labels).backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            for batch_size in sorted({int(b) for b in eval_batch_sizes if int(b) > 0}):
                for _ in range(2):
                    model(torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE,
                                      device=device)).argmax(dim=1)
        synchronize(device)
        return time.perf_counter() - start
    finally:
        del model, optimizer
        free_cuda_memory()


@torch.inference_mode()
def evaluate_accuracy(model: nn.Module, loader: Any, device: torch.device) -> float:
    """Akurasi top-1 ``model`` pada ``loader`` (dijalankan di luar region terukur)."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


# ============================================================================
# 9. Eksperimen A: pengukuran pipeline data saja (tanpa model)
# ============================================================================

def iterate_loader(loader: Any, max_batches: Optional[int] = None) -> dict:
    """Konsumsi ``loader`` (satu pass penuh, atau hanya ``max_batches``) dan ukur waktunya.

    Tidak ada model yang terlibat: ini murni mengukur pipeline data. Konsumen
    membaca satu nilai dari setiap halaman 4 KiB tiap batch gambar, identik untuk
    semua metode, supaya batch yang datang melalui shared memory
    (multiprocessing) benar-benar di-*page-in* seperti kalau disalin ke GPU.
    Tanpa langkah ini multiprocessing akan terlihat lebih cepat dari
    kenyataannya, karena biaya baca memori bersama ditunda.

    Waktu yang dikembalikan (dihitung dari sesaat sebelum ``iter(loader)``):

    * ``iter_sec``       - membuat/mereset iterator. Untuk DataLoader
      multiprocessing persisten, ini termasuk menunggu pekerjaan sisa dari pass
      sebelumnya yang dipotong.
    * ``consume_sec``    - sampai batch terakhir diterima (tanpa pembersihan).
    * ``elapsed_sec``    - semuanya, termasuk pembersihan setelah berhenti dini.
    * ``first_batch_sec``- sampai batch PERTAMA tiba; untuk multiprocessing ini
      mencakup waktu spawn proses worker (indikator cold start).
    """
    start = time.perf_counter()
    first_batch_sec = NAN
    n_batches, n_samples, label_sum, touched = 0, 0, 0, 0.0
    iterator = iter(loader)
    iter_ready = time.perf_counter()
    last_batch_at = iter_ready
    try:
        for images, labels in iterator:
            if n_batches == 0:
                first_batch_sec = time.perf_counter() - start
            if images.shape[0] != labels.shape[0]:
                raise RuntimeError("ukuran batch images dan labels tidak sama")
            touched += float(images.reshape(-1)[::1024].sum())   # 1 float32 per 4 KiB
            n_batches += 1
            n_samples += int(labels.shape[0])
            label_sum += int(labels.sum())
            last_batch_at = time.perf_counter()
            if max_batches is not None and n_batches >= max_batches:
                break
    finally:
        close = getattr(iterator, "close", None)   # menghentikan thread ThreadedBatchLoader
        if callable(close):
            close()
        del iterator
    return {"elapsed_sec": time.perf_counter() - start,
            "iter_sec": iter_ready - start,
            "consume_sec": last_batch_at - start,
            "first_batch_sec": first_batch_sec,
            "n_batches": n_batches, "n_samples": n_samples,
            "label_sum": label_sum, "checksum": touched}


def run_loader_benchmark(dataset: Dataset, method: str, num_workers: int,
                         settings: LoaderSettings, seed: int,
                         warmup_batches: Optional[int] = 8,
                         monitor_interval_sec: float = 0.25,
                         gpu_query: Optional[GPUQuery] = None,
                         intraop_threads: Optional[int] = 1) -> tuple[dict, list[dict]]:
    """Ukur SATU konfigurasi Eksperimen A (pipeline data saja).

    Prosedur (dua fase, ini penting untuk analisis):

    1. **Cold start / pemanasan** (epoch 0): bangun loader lalu konsumsi
       ``warmup_batches`` batch. ``startup_sec`` = waktu dari konstruksi loader
       sampai batch pertama diterima; untuk multiprocessing ini termasuk spawn
       proses worker, import ulang modul, dan pickling dataset.
    2. **Steady state** (epoch 1): satu pass penuh yang dimonitor. Dengan
       ``persistent_workers=True`` proses worker sudah hidup, sehingga fase ini
       mengukur kecepatan pipeline SETELAH biaya awal terlewati. Pekerjaan sisa
       dari pemanasan yang dipotong dikeluarkan dari jendela pengukuran dan
       dilaporkan terpisah sebagai ``steady_reset_sec``.

    Memisahkan dua fase ini yang membuat kita bisa menjawab: "pipeline-nya lebih
    cepat, tapi apakah total waktunya juga lebih cepat?"

    Mengembalikan ``(baris_hasil, cuplikan_monitor)``.
    """
    sampler = EpochSeededSampler(len(dataset), seed)
    expected_label_sum = int(np.asarray(dataset.labels).sum())
    loader = None
    monitor = ResourceMonitor(monitor_interval_sec, gpu_query)
    with torch_intraop_threads(intraop_threads):
        try:
            construct_start = time.perf_counter()
            loader = create_loader(method, num_workers, dataset, sampler, settings, seed)
            construct_sec = time.perf_counter() - construct_start

            sampler.set_epoch(0)
            cold = iterate_loader(loader, max_batches=warmup_batches)

            sampler.set_epoch(1)
            persistent = getattr(loader, "_iterator", None) is not None
            with monitor:
                reset_start = time.perf_counter()
                # DataLoader persisten: iter() menguras pekerjaan sisa pemanasan.
                # Pengurasan itu diukur terpisah, di luar jendela steady state.
                source = iter(loader) if persistent else loader
                # URUTAN PENTING: cuplikan monitor diambil DULU, baru stopwatch
                # jendela pengukuran dimulai. Kalau dibalik, waktu yang dipakai
                # monitor (psutil, dan dahulu juga nvidia-smi) menjadi waktu gratis
                # bagi worker untuk menyiapkan batch di latar belakang.
                monitor.sample_now(include_gpu=False)
                reset_end = time.perf_counter()
                steady = iterate_loader(source)
                window_end = monitor.sample_now(include_gpu=False) or time.perf_counter()
            resources = monitor.summarize(start=reset_end, end=window_end)
        finally:
            close_loader(loader)

    n_samples, n_batches = steady["n_samples"], steady["n_batches"]
    elapsed = steady["elapsed_sec"]
    steady_reset_sec = (reset_end - reset_start) if persistent else 0.0
    cold_sec = construct_sec + cold["consume_sec"]
    row = {
        "num_samples": n_samples,
        "num_batches": n_batches,
        "total_time_sec": elapsed,
        "samples_per_sec": n_samples / elapsed if elapsed > 0 else NAN,
        "ms_per_batch": 1000.0 * elapsed / max(n_batches, 1),
        "startup_sec": construct_sec + cold["first_batch_sec"],
        "steady_reset_sec": steady_reset_sec,
        "warmup_batches": cold["n_batches"],
        "warmup_time_sec": cold_sec,
        "cold_samples_per_sec": cold["n_samples"] / cold_sec if cold_sec > 0 else NAN,
        "labels_ok": bool(steady["label_sum"] == expected_label_sum and n_samples == len(dataset)),
        "intraop_threads": torch.get_num_threads() if intraop_threads is None else int(intraop_threads),
        **resources,
    }
    return row, monitor.timeline()


# ============================================================================
# 10. Eksperimen B: pengukuran training end-to-end
# ============================================================================

@dataclass
class TrainSettings:
    """Hyper-parameter yang WAJIB identik untuk setiap konfigurasi pipeline.

    Kalau salah satu berbeda antar-konfigurasi, perbandingan waktunya tidak
    valid lagi. Karena itu semuanya dikumpulkan di satu tempat.
    """

    epochs: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    model_width: int = 32
    num_classes: int = 10
    device: str = "cpu"
    seed: int = 42
    sync_each_step: bool = False   # True = pemisahan wait/compute lebih tepat, sedikit lebih lambat

    def to_dict(self) -> dict:
        return asdict(self)


def train_one_run(train_dataset: Dataset, test_loader: Any, method: str, num_workers: int,
                  loader_settings: LoaderSettings, train_settings: TrainSettings,
                  monitor_interval_sec: float = 0.25,
                  gpu_query: Optional[GPUQuery] = None,
                  intraop_threads: Optional[int] = None,
                  evaluate_every_epoch: bool = True,
                  progress: Optional[Callable[[dict], None]] = None) -> tuple[list[dict], list[dict]]:
    """Latih SmallCNN yang baru diinisialisasi memakai satu konfigurasi pipeline.

    Per epoch diukur:

    * ``epoch_time_sec``  : wall-clock satu epoch;
    * ``data_wait_sec``   : total waktu loop training MENUNGGU batch berikutnya.
      Inilah angka kunci untuk menjawab "apakah GPU/CPU compute idle karena
      menunggu data?". Diukur dengan menutup pemanggilan ``next(iterator)``
      dengan ``perf_counter``;
    * ``compute_time_sec``: sisa waktu epoch (forward + backward + optimizer);
    * ``data_wait_fraction`` : porsi epoch yang habis untuk menunggu data;
    * throughput, first_batch_sec, loss, akurasi train, akurasi test,
      dan ringkasan sumber daya dari :class:`ResourceMonitor`.

    Akurasi test dihitung SETELAH setiap epoch dan DI LUAR region terukur,
    sehingga tidak mencemari waktu epoch. Bobot awal model identik untuk setiap
    konfigurasi karena ``set_global_seed`` dipanggil sebelum model dibuat.

    Mengembalikan ``(baris_per_epoch, cuplikan_monitor)``.
    """
    device = torch.device(train_settings.device)
    non_blocking = loader_settings.pin_memory and device.type == "cuda"
    thread_control = torch_intraop_threads(intraop_threads)
    monitor = ResourceMonitor(monitor_interval_sec, gpu_query)
    loader, model, optimizer, batch_iterator = None, None, None, None
    rows: list[dict] = []
    thread_control.__enter__()
    try:
        set_global_seed(train_settings.seed)   # bobot awal identik di semua konfigurasi
        model = SmallCNN(num_classes=train_settings.num_classes,
                         width=train_settings.model_width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=train_settings.learning_rate,
                                      weight_decay=train_settings.weight_decay)
        criterion = nn.CrossEntropyLoss()
        sampler = EpochSeededSampler(len(train_dataset), train_settings.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        monitor.start()
        run_start = time.perf_counter()
        loader = create_loader(method, num_workers, train_dataset, sampler,
                               loader_settings, train_settings.seed)
        run_setup_sec = time.perf_counter() - run_start
        for epoch in range(train_settings.epochs):
            sampler.set_epoch(epoch)
            model.train()
            loss_sum = torch.zeros((), device=device)
            correct = torch.zeros((), device=device, dtype=torch.long)
            seen, n_batches = 0, 0
            data_wait_sec, first_batch_sec = 0.0, NAN

            synchronize(device)
            # Cuplikan batas diambil tanpa pembacaan GPU (lihat sample_now) supaya
            # tidak memberi waktu persiapan gratis bagi worker.
            monitor.sample_now(include_gpu=False)
            monitor.mark(f"epoch {epoch + 1} start")
            epoch_start = time.perf_counter()

            wait_start = epoch_start
            batch_iterator = iter(loader)    # bisa memulai (atau memulai ulang) proses worker
            monitor.refresh_children()       # hitung worker baru dari cuplikan berikutnya
            while True:
                try:
                    images, labels = next(batch_iterator)
                except StopIteration:
                    data_wait_sec += time.perf_counter() - wait_start
                    break
                data_wait_sec += time.perf_counter() - wait_start
                if n_batches == 0:
                    first_batch_sec = time.perf_counter() - epoch_start

                images = images.to(device, non_blocking=non_blocking)
                labels = labels.to(device, non_blocking=non_blocking)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                batch_size = labels.shape[0]
                loss_sum += loss.detach() * batch_size   # tetap di device: tanpa sync per step
                correct += (logits.argmax(dim=1) == labels).sum()
                seen += batch_size
                n_batches += 1
                if train_settings.sync_each_step:
                    synchronize(device)
                wait_start = time.perf_counter()

            synchronize(device)
            epoch_end = time.perf_counter()
            window_end = monitor.sample_now(include_gpu=False) or epoch_end
            monitor.mark(f"epoch {epoch + 1} end")
            epoch_time_sec = epoch_end - epoch_start
            resources = monitor.summarize(epoch_start, window_end)

            train_loss = (loss_sum / max(seen, 1)).item()
            train_accuracy = correct.item() / max(seen, 1)
            eval_start = time.perf_counter()
            test_accuracy = (evaluate_accuracy(model, test_loader, device)
                             if evaluate_every_epoch else NAN)
            eval_time_sec = time.perf_counter() - eval_start

            row = {
                "epoch": epoch + 1,
                "num_samples": seen,
                "num_batches": n_batches,
                "epoch_time_sec": epoch_time_sec,
                "data_wait_sec": data_wait_sec,
                "compute_time_sec": max(epoch_time_sec - data_wait_sec, 0.0),
                "data_wait_fraction": data_wait_sec / epoch_time_sec if epoch_time_sec > 0 else NAN,
                "samples_per_sec": seen / epoch_time_sec if epoch_time_sec > 0 else NAN,
                "first_batch_sec": first_batch_sec,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "eval_time_sec": eval_time_sec,
                # Waktu membangun objek loader (BUKAN spawn worker: worker baru
                # dibuat saat iter() dipanggil di dalam epoch, sehingga biaya
                # spawn masuk ke epoch_time_sec epoch pertama - itulah yang
                # membuat epoch 1 multiprocessing jauh lebih lambat).
                "run_setup_sec": run_setup_sec,
                "wall_since_run_start_sec": epoch_end - run_start,
                "intraop_threads": torch.get_num_threads(),
                **resources,
            }
            row["torch_peak_vram_mb"] = (torch.cuda.max_memory_allocated(device) / BYTES_PER_MB
                                         if device.type == "cuda" else NAN)
            rows.append(row)
            if progress is not None:
                progress(row)
    finally:
        monitor.stop()
        if batch_iterator is not None:   # run terhenti: hentikan thread / worker non-persisten
            for name in ("close", "_shutdown_workers"):
                closer = getattr(batch_iterator, name, None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:
                        pass
            batch_iterator = None
        close_loader(loader)
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        thread_control.__exit__(None, None, None)
    return rows, monitor.timeline()


# ============================================================================
# 11. Micro-benchmark: biaya per sampel, profil transform, dan kontrol GIL
# ============================================================================

def measure_sample_cost(dataset: Dataset, num_samples: int = 500,
                        warmup_samples: int = 50) -> float:
    """Rata-rata mikrodetik yang dibutuhkan ``dataset[i]`` di thread pemanggil.

    ``warmup_samples`` panggilan pertama (alokator dan cache OS sedang hangat)
    tidak dihitung. Angka ini dipakai untuk memperkirakan apakah pipeline
    CPU-bound: ``us_per_sample x jumlah_sampel`` kira-kira sama dengan waktu
    sequential.
    """
    total = len(dataset)
    for index in range(min(int(warmup_samples), total)):
        dataset[index]
    n = min(int(num_samples), total)
    start = time.perf_counter()
    for index in range(n):
        dataset[index]
    return (time.perf_counter() - start) / max(n, 1) * 1e6


def profile_transform_steps(dataset: Dataset, transform: Any,
                            num_samples: int = 300) -> list[dict]:
    """Mikrodetik per sampel untuk setiap tahap pipeline ``Compose``.

    Termasuk tahap "baca file + decode JPEG" di depan, supaya terlihat bagian
    mana yang benar-benar mahal (dan bagian mana yang melepas GIL).
    """
    base = dataset.with_transform(None) if hasattr(dataset, "with_transform") else dataset
    n = min(int(num_samples), len(base))
    start = time.perf_counter()
    current = [base[i][0] for i in range(n)]
    results = [{"step": "baca file + decode JPEG",
                "us_per_sample": (time.perf_counter() - start) / n * 1e6}]
    for step in getattr(transform, "transforms", [transform]):
        start = time.perf_counter()
        current = [step(item) for item in current]
        results.append({"step": type(step).__name__,
                        "us_per_sample": (time.perf_counter() - start) / n * 1e6})
    return results


def prewarm_page_cache(dataset: EuroSATDiskDataset, num_threads: int = 8) -> dict:
    """Baca sekali semua file milik ``dataset`` supaya masuk **page cache** OS.

    Mengapa ini penting untuk keadilan eksperimen: pada pengukuran awal terlihat
    bahwa membaca file JPEG kecil yang belum pernah disentuh bisa memakan
    ~10 ms per file (seek disk + pemindaian antivirus), sedangkan file yang sudah
    ada di page cache hanya ~0,1 ms. Kalau page cache tidak disiapkan lebih dulu,
    konfigurasi yang dijalankan PERTAMA akan menanggung seluruh biaya I/O dingin
    dan terlihat lambat bukan karena metodenya, melainkan karena urutannya.

    Jadi seluruh benchmark utama dijalankan pada kondisi cache HANGAT, dan efek
    storage dingin diukur terpisah oleh :func:`measure_storage_latency`.
    """
    count = len(dataset)
    start = time.perf_counter()
    total_bytes = 0

    def read(position: int) -> int:
        with open(dataset.path_of(position), "rb") as handle:
            return len(handle.read())

    if num_threads and num_threads > 1:
        with ThreadPoolExecutor(max_workers=int(num_threads)) as pool:
            for size in pool.map(read, range(count)):
                total_bytes += size
    else:
        for position in range(count):
            total_bytes += read(position)
    elapsed = time.perf_counter() - start
    return {"n_files": count, "elapsed_sec": elapsed,
            "total_mb": total_bytes / BYTES_PER_MB,
            "us_per_file": elapsed / max(count, 1) * 1e6,
            "num_threads": int(num_threads)}


def measure_storage_latency(cold_dataset: EuroSATDiskDataset,
                            num_files: int = 300) -> dict:
    """Bandingkan latensi baca file **dingin** vs **hangat** (page cache).

    ``cold_dataset`` harus menunjuk file yang BELUM pernah dibuka pada sesi ini
    (di runner dipakai file dari split validation yang tidak dipakai benchmark).
    Pass pertama mengukur kondisi dingin, pass kedua atas file yang sama
    mengukur kondisi hangat.

    Angka ini menjawab pertanyaan "apa bottleneck utama: CPU, RAM, storage, atau
    GPU?" secara kuantitatif.
    """
    n = min(int(num_files), len(cold_dataset))

    def read_all() -> tuple[float, int]:
        start = time.perf_counter()
        total = 0
        for position in range(n):
            with open(cold_dataset.path_of(position), "rb") as handle:
                total += len(handle.read())
        return time.perf_counter() - start, total

    cold_sec, total_bytes = read_all()
    warm_sec, _ = read_all()
    return {"n_files": n,
            "cold_sec": cold_sec, "warm_sec": warm_sec,
            "cold_us_per_file": cold_sec / max(n, 1) * 1e6,
            "warm_us_per_file": warm_sec / max(n, 1) * 1e6,
            "cold_mb_per_sec": (total_bytes / BYTES_PER_MB) / max(cold_sec, 1e-9),
            "warm_mb_per_sec": (total_bytes / BYTES_PER_MB) / max(warm_sec, 1e-9),
            "speedup_warm_vs_cold": cold_sec / max(warm_sec, 1e-9)}


def python_cpu_task(n_iterations: int) -> int:
    """Loop CPU-bound Python MURNI. Memegang GIL selama seluruh komputasi.

    Dipakai sebagai kontrol: kalau thread tidak memberi speedup di sini,
    penyebabnya GIL, bukan hal lain.
    """
    total = 0
    for i in range(n_iterations):
        total += (i * i) % 7
    return total


def hash_cpu_task(n_rounds: int, chunk_mb: int = 4) -> str:
    """SHA-256 atas buffer besar. ``hashlib`` MELEPAS GIL untuk input besar.

    Kontrol pembanding: beban CPU yang sama beratnya, tetapi karena GIL dilepas,
    thread seharusnya memberi speedup mendekati linier.
    """
    buffer = bytes(chunk_mb * BYTES_PER_MB)
    digest = hashlib.sha256()
    for _ in range(n_rounds):
        digest.update(buffer)
    return digest.hexdigest()


_DECODE_PAYLOAD: list[bytes] = []


def prepare_decode_payload(dataset: EuroSATDiskDataset, num_images: int = 64) -> int:
    """Muat beberapa berkas JPEG mentah ke variabel modul untuk :func:`jpeg_decode_task`.

    Berjalan di setiap proses/thread yang akan memakai task tersebut. Karena
    berupa variabel modul, worker ``spawn`` bisa menyiapkannya sendiri lewat
    ``initializer``.
    """
    global _DECODE_PAYLOAD
    payload = []
    for index in range(min(int(num_images), len(dataset))):
        with open(dataset.path_of(index), "rb") as handle:
            payload.append(handle.read())
    _DECODE_PAYLOAD = payload
    return len(_DECODE_PAYLOAD)


def jpeg_decode_task(n_rounds: int) -> int:
    """Decode ulang JPEG yang sudah ada di memori. Pillow MELEPAS GIL saat decode.

    Ini task yang paling mirip dengan pekerjaan nyata pipeline EuroSAT, sehingga
    hasilnya langsung menjelaskan mengapa multithreading di proyek ini bisa
    (atau tidak bisa) membantu.
    """
    if not _DECODE_PAYLOAD:
        raise RuntimeError("prepare_decode_payload() belum dipanggil di proses/thread ini")
    pixels = 0
    for round_index in range(int(n_rounds)):
        raw = _DECODE_PAYLOAD[round_index % len(_DECODE_PAYLOAD)]
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.load()
        pixels += image.size[0] * image.size[1]
    return pixels


_PIPELINE_DATASET: Optional[Dataset] = None


def prepare_pipeline_dataset(root: str, relative_paths: Sequence[str], labels: Sequence[int],
                             workload: str) -> int:
    """Siapkan dataset modul-level untuk :func:`pipeline_sample_task`.

    Dipanggil sebagai ``initializer`` pool, jadi setiap worker (thread maupun
    proses) memiliki objek dataset yang siap dipakai.
    """
    global _PIPELINE_DATASET
    _PIPELINE_DATASET = EuroSATDiskDataset(root, relative_paths, labels,
                                           build_transform(workload))
    return len(_PIPELINE_DATASET)


def pipeline_sample_task(n_samples: int) -> int:
    """Jalankan pekerjaan pipeline NYATA: baca berkas + decode JPEG + augmentasi.

    Ini task micro-benchmark yang paling representatif, karena isinya persis
    ``dataset[i]`` yang dikerjakan loader. Perbandingan thread vs proses pada task
    ini yang paling layak dipakai untuk menjelaskan hasil Eksperimen A dan B;
    task "decode saja" bisa menyesatkan karena pada gambar kecil 64x64 porsi
    bytecode Python (yang memegang GIL) relatif besar.
    """
    dataset = _PIPELINE_DATASET
    if dataset is None:
        raise RuntimeError("prepare_pipeline_dataset() belum dipanggil di proses/thread ini")
    total = 0
    count = len(dataset)
    for index in range(int(n_samples)):
        tensor, _ = dataset[index % count]
        total += int(tensor.shape[-1])
    return total


def _sleep_task(seconds: float) -> int:
    """Task pemanasan untuk memaksa process pool menghidupkan semua worker."""
    time.sleep(seconds)
    return os.getpid()


def time_task_pool(mode: str, task: Callable, task_args: Sequence[Any], workers: int,
                   mp_context: Optional[str] = None,
                   initializer: Optional[Callable] = None,
                   initargs: tuple = ()) -> dict:
    """Jalankan ``task`` atas ``task_args`` secara sequential / thread / proses.

    Untuk pool, biaya start-up (pembuatan thread/proses, dan untuk proses juga
    import ulang modul) diukur TERPISAH dari waktu task, supaya perbandingan
    task-nya bersih.
    """
    if mode == "sequential":
        start = time.perf_counter()
        for argument in task_args:
            task(argument)
        return {"mode": mode, "workers": 0, "startup_sec": 0.0,
                "task_sec": time.perf_counter() - start}
    if mode == "threads":
        executor_cls = ThreadPoolExecutor
        kwargs: dict = {}
        if initializer is not None:
            kwargs["initializer"] = initializer
            kwargs["initargs"] = initargs
    elif mode == "processes":
        executor_cls = ProcessPoolExecutor
        kwargs = {}
        if initializer is not None:
            kwargs["initializer"] = initializer
            kwargs["initargs"] = initargs
        if mp_context:
            kwargs["mp_context"] = multiprocessing.get_context(mp_context)
    else:
        raise ValueError("mode harus 'sequential', 'threads', atau 'processes'")
    warmup_sleep_sec = 0.2
    start = time.perf_counter()
    with executor_cls(max_workers=workers, **kwargs) as executor:
        list(executor.map(_sleep_task, [warmup_sleep_sec] * workers))  # hidupkan semua worker
        startup_sec = max(time.perf_counter() - start - warmup_sleep_sec, 0.0)
        task_start = time.perf_counter()
        list(executor.map(task, task_args))
        task_sec = time.perf_counter() - task_start
    return {"mode": mode, "workers": int(workers), "startup_sec": startup_sec,
            "task_sec": task_sec}


# ============================================================================
# 12. Informasi sistem (spesifikasi perangkat yang wajib dilaporkan)
# ============================================================================

def cpu_model_name() -> str:
    """Nama model CPU yang enak dibaca (registry di Windows, fallback platform)."""
    if sys.platform == "win32":
        try:
            import winreg
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        except Exception:
            pass
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "tidak diketahui"


def collect_system_info(gpu_query: Optional[GPUQuery] = None) -> dict:
    """Kumpulkan spesifikasi perangkat + versi library untuk laporan.

    Field-nya sengaja mengikuti daftar "Hal yang Wajib Dicantumkan" pada soal
    tugas, sehingga bisa langsung disalin ke laporan dan slide.
    """
    virtual_memory = psutil.virtual_memory()
    gpu_name = None
    if gpu_query is not None and gpu_query.available:
        gpu_name = gpu_query.name()
    if gpu_name is None and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
    if gpu_name is None:
        probe = GPUQuery()
        gpu_name = probe.name()
        probe.close()

    total_vram_mb = NAN
    if torch.cuda.is_available():
        try:
            total_vram_mb = torch.cuda.get_device_properties(0).total_memory / BYTES_PER_MB
        except Exception:
            pass

    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "os_machine": platform.machine(),
        "cpu_model": cpu_model_name(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(virtual_memory.total / BYTES_PER_GB, 2),
        "ram_available_gb_at_start": round(virtual_memory.available / BYTES_PER_GB, 2),
        "gpu_name": gpu_name or "tidak terdeteksi",
        "gpu_total_vram_mb": (round(total_vram_mb, 1) if not math.isnan(total_vram_mb) else None),
        "gpu_monitor_backend": gpu_query.backend if gpu_query is not None else "none",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_gil_enabled": bool(getattr(sys, "_is_gil_enabled", lambda: True)()),
        "framework": f"PyTorch {torch.__version__}",
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_version": (torch.backends.cudnn.version() if torch.backends.cudnn.is_available()
                          else None),
        "torch_default_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "multiprocessing_start_method": effective_start_method(),
        "numpy_version": np.__version__,
        "pillow_version": getattr(__import__("PIL"), "__version__", "tidak diketahui"),
        "psutil_version": psutil.__version__,
        "hostname": platform.node(),
    }
    return info


def format_system_info_block(info: dict, dataset_info: Optional[dict] = None) -> str:
    """Format blok spesifikasi sesuai format yang diminta soal tugas."""
    dataset_info = dataset_info or {}
    lines = [
        f"CPU                        : {info['cpu_model']}",
        f"Jumlah CPU Core / Thread   : {info['cpu_cores_physical']} core fisik / "
        f"{info['cpu_cores_logical']} thread logis",
        f"RAM                        : {info['ram_total_gb']} GiB",
        f"GPU                        : {info['gpu_name']}"
        + (f" ({info['gpu_total_vram_mb']:.0f} MiB VRAM)" if info.get("gpu_total_vram_mb") else ""),
        f"Operating System           : {info['os']}",
        f"Python Version             : {info['python_version']} ({info['python_implementation']}, "
        f"GIL {'aktif' if info['python_gil_enabled'] else 'nonaktif'})",
        f"Deep Learning Framework    : {info['framework']}"
        + (f", CUDA build {info['torch_cuda_build']}" if info.get("torch_cuda_build")
           else " (build CPU-only)"),
        f"Dataset Size               : {dataset_info.get('dataset_size', '-')}",
        f"Batch Size                 : {dataset_info.get('batch_size', '-')}",
        f"Number of Epochs           : {dataset_info.get('epochs', '-')}",
    ]
    return "\n".join(lines)


# ============================================================================
# 13. Klasifikasi error (pesan bantuan, bukan proses yang mati tanpa penjelasan)
# ============================================================================

def classify_exception(exc: BaseException) -> tuple[str, str]:
    """Petakan exception ke ``(kategori, saran)``; saran ditulis untuk pembaca."""
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    cuda_oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if (cuda_oom_type is not None and isinstance(exc, cuda_oom_type)) or re.search(
            r"cuda out of memory|cuda error: out of memory|cublas_status_alloc_failed", lowered):
        return "cuda_oom", ("VRAM GPU habis. Kecilkan BATCH_SIZE atau MODEL_WIDTH. "
                            "Cache CUDA sudah dikosongkan dengan torch.cuda.empty_cache().")
    if re.search(r"winerror 1455|os error 1455|error code: <1455>|paging file", lowered):
        return "windows_paging_file", (
            "Windows kehabisan paging file/commit memory saat membuat banyak proses worker "
            "(setiap worker memuat PyTorch). Kurangi jumlah proses, tutup aplikasi lain, "
            "atau perbesar paging file Windows.")
    if isinstance(exc, MemoryError) or "not enough memory" in lowered or "defaultcpuallocator" in lowered:
        return "host_oom", "RAM tidak cukup. Kurangi jumlah worker/thread, BATCH_SIZE, atau jumlah sampel."
    multiprocessing_markers = ("can't get attribute", "can't pickle", "cannot pickle", "pickl",
                               "dataloader worker", "brokenpipe", "broken pipe", "eoferror",
                               "exited unexpectedly", "terminated abruptly", "process pool",
                               "spawn", "timed out")
    is_missing_helper = isinstance(exc, ImportError) and getattr(exc, "name", None) == "os_parallel_utils"
    if isinstance(exc, BrokenProcessPool) or is_missing_helper or any(m in lowered for m in multiprocessing_markers):
        return "multiprocessing", (
            "Worker multiprocessing gagal. Langkah perbaikan: (1) pastikan skrip dijalankan "
            "lewat blok if __name__ == '__main__' (wajib di Windows), (2) jalankan semua sel "
            "setup notebook dari atas atau Restart Kernel lalu Run All, (3) pastikan Dataset, "
            "transform, dan fungsi worker berasal dari os_parallel_utils.py (bukan dari sel "
            "notebook), (4) kurangi jumlah worker. Kalau worker mati tanpa pesan jelas, "
            "kemungkinan RAM/paging file Windows habis (WinError 1455).")
    if isinstance(exc, FileNotFoundError):
        return "dataset", ("File dataset tidak ditemukan. Periksa DATASET_ROOT dan pastikan folder "
                           "dataset/EuroSAT berisi subfolder kelas, label_map.json, train.csv, "
                           "validation.csv, dan test.csv.")
    return "other", ("Error tak terduga; lihat pesan di atas. Konfigurasi ini ditandai gagal dan "
                     "eksperimen dilanjutkan.")


def format_exception_hint(exc: BaseException) -> str:
    """Satu blok teks berisi kategori error dan sarannya."""
    category, hint = classify_exception(exc)
    return f"[{category}] {type(exc).__name__}: {exc}\n  -> {hint}"
