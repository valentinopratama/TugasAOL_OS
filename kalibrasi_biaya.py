"""Sizing script: ukur biaya nyata pipeline dan compute agar preset realistis."""
import time
import torch
import os_parallel_utils as U

torch.set_num_threads(1)

idx = U.load_eurosat_index("dataset/EuroSAT", "train")
sub = U.stratified_subset_indices(idx.labels, 3000, 42)
ds_raw = U.EuroSATDiskDataset.from_index(idx, sub, None)

# prewarm page cache
t0 = time.perf_counter()
for i in range(len(ds_raw)):
    with open(ds_raw.path_of(i), "rb") as h:
        h.read()
cold = time.perf_counter() - t0
t0 = time.perf_counter()
for i in range(len(ds_raw)):
    with open(ds_raw.path_of(i), "rb") as h:
        h.read()
warm = time.perf_counter() - t0
print(f"read {len(ds_raw)} files: cold {cold:.2f}s ({cold/len(ds_raw)*1e6:.0f} us/file)  "
      f"warm {warm:.2f}s ({warm/len(ds_raw)*1e6:.0f} us/file)")

for profile in ("LIGHT", "HEAVY"):
    d = ds_raw.with_transform(U.build_transform(profile))
    us = U.measure_sample_cost(d, 400, 60)
    print(f"{profile:6s} {us:8.1f} us/sample -> per 1000 sampel {us/1000:.2f} s")
    print("   rincian tahap (warm):")
    for r in U.profile_transform_steps(ds_raw, U.build_transform(profile), 300):
        print(f"     {r['step']:32s} {r['us_per_sample']:9.1f} us")

# biaya compute training murni (CPU), tanpa data loading
device = U.resolve_device()
print("device:", device, "| torch threads default:", torch.get_num_threads())
for threads in (1, 7, 14):
    torch.set_num_threads(threads)
    model = U.SmallCNN(10, 32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()
    x = torch.randn(128, 3, 64, 64, device=device)
    y = torch.randint(0, 10, (128,), device=device)
    for _ in range(3):
        opt.zero_grad(set_to_none=True); crit(model(x), y).backward(); opt.step()
    t0 = time.perf_counter()
    steps = 15
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); crit(model(x), y).backward(); opt.step()
    dt = (time.perf_counter() - t0) / steps
    print(f"  intraop={threads:2d}: {dt*1000:7.1f} ms/batch128 -> {dt/128*1e6:6.1f} us/sample "
          f"-> 3000 sampel {dt/128*3000:.2f} s")
