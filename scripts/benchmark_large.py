"""Büyük dosya (GB ölçeği) bellek ve hız kıyaslaması.

Amaç: uygulamanın bellek tüketiminin DOSYA BOYUTUNDAN BAĞIMSIZ olduğunu
göstermek. Ölçülen büyüklükler:

  VmRSS         : işletim sisteminin gördüğü toplam yerleşik bellek. Bellek
                  eşlemeli (memmap) dosya sayfaları da buna dahildir; ancak
                  bu sayfalar temizdir ve baskı altında anında geri alınır.
  Private_Dirty : sürecin GERÇEKTEN sahip olduğu, geri alınamayan bellek.
                  Asıl kritik ölçüt budur; blok sayısıyla artmamalıdır.

Kullanım:
    python scripts/benchmark_large.py --size-gb 2 --blocks 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vibrodiag.config import AppConfig
from vibrodiag.io.lod import EnvelopeProvider, ensure_lod
from vibrodiag.io.sources import open_source
from vibrodiag.io.tacho import RpmProfile
from vibrodiag.pipeline import DiagnosticPipeline
from vibrodiag.simulate import FaultSpec, SimulationSpec, simulate_to_file
from vibrodiag.summary import BlockSummaryStore


def _mem_mb() -> tuple[float, float]:
    """(VmRSS, Private_Dirty) MB cinsinden."""
    rss = priv = 0.0
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                if line.startswith("Private_Dirty:"):
                    priv = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, priv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-gb", type=float, default=2.0)
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", action="store_true", help="üretilen dosyayı silme")
    args = ap.parse_args()

    cfg = AppConfig()
    fs = cfg.acquisition.sample_rate
    n_ch = len(cfg.acquisition.channels)
    duration = args.size_gb * 1e9 / (fs * n_ch * 4)
    out = Path(args.out or os.environ.get("VIBRODIAG_BENCH_DIR", "/tmp")) / "bench.f32"

    print(f"Hedef boyut : {args.size_gb:.1f} GB  ({duration / 60:.1f} dakika kayıt)")
    base_rss, base_priv = _mem_mb()
    print(f"Başlangıç   : RSS {base_rss:.0f} MB | Private_Dirty {base_priv:.0f} MB")

    t0 = time.perf_counter()
    spec = SimulationSpec(
        duration=duration, rpm_start=1150.0, rpm_end=1350.0, rpm_ripple=15.0,
        faults=[FaultSpec("local_crack", "Z2", 1.4, ramp=True, ramp_start=0.5)],
        chunk_seconds=4.0, seed=11,
    )
    simulate_to_file(out, spec, cfg.gearbox, cfg.acquisition)
    gen_s = time.perf_counter() - t0
    size_gb = out.stat().st_size / 1e9
    rss, priv = _mem_mb()
    print(f"Üretim      : {gen_s:.1f} s -> {size_gb:.2f} GB "
          f"(RSS {rss:.0f} MB | Private_Dirty {priv:.0f} MB)")

    # --- açma: memmap olduğu için anlık olmalı ---
    t0 = time.perf_counter()
    source = open_source(out)
    open_ms = (time.perf_counter() - t0) * 1000
    tacho = np.linspace(0, duration, int(duration * 20) + 1)
    profile = RpmProfile(tacho, 1150 + (1350 - 1150) * tacho / duration
                         + 15 * np.sin(2 * np.pi * 0.5 * tacho))
    print(f"Açma        : {open_ms:.1f} ms  "
          f"({source.n_samples:,} örnek/kanal, {source.duration / 60:.1f} dk)")

    # --- zaman ekseni piramidi: gezinti grafiğinin veri kaynağı ---
    t0 = time.perf_counter()
    lod = ensure_lod(source, Path(out).parent)
    lod_s = time.perf_counter() - t0
    r, p = _mem_mb()
    if lod is not None:
        lod_gb = lod.path.stat().st_size / 1e9
        print(f"LOD üretimi : {lod_s:.1f} s -> {lod_gb:.3f} GB "
              f"(ham verinin %{100 * lod_gb / size_gb:.1f}'i), "
              f"{len(lod.levels)} katman "
              f"(RSS {r:.0f} MB | Private_Dirty {p:.0f} MB)")
    else:
        print("LOD üretimi : yapılamadı (ham okumaya düşülecek)")

    # --- tüm kaydın zaman alanı görünümü (navigator'ın yaptığı iş) ---
    prov = EnvelopeProvider(source, lod)
    t0 = time.perf_counter()
    tx, lo, hi = prov.read(0.0, source.duration, 0, max_points=2000)
    view_ms = (time.perf_counter() - t0) * 1000
    r, p = _mem_mb()
    print(f"Tüm kayıt   : {view_ms:.1f} ms -> {tx.size} nokta "
          f"[{lo.min():.2f}, {hi.max():.2f}] g "
          f"(RSS {r:.0f} MB | Private_Dirty {p:.0f} MB)")

    # yakınlaştırma: ortadan 1 saniyelik pencere
    mid = source.duration / 2
    t0 = time.perf_counter()
    tx, _, _ = prov.read(mid - 0.5, mid + 0.5, 0, max_points=2000)
    zoom_ms = (time.perf_counter() - t0) * 1000
    print(f"1 s pencere : {zoom_ms:.1f} ms -> {tx.size} nokta")

    pipe = DiagnosticPipeline(source, profile, cfg)
    store = BlockSummaryStore()
    print(f"Blok planı  : {pipe.n_blocks:,} blok "
          f"(her biri {cfg.analysis.revs_per_block} krank turu)")

    # --- dosyanın tamamına yayılmış bloklar ---
    n = min(args.blocks, pipe.n_blocks)
    indices = np.linspace(0, pipe.n_blocks - 1, n).astype(int)
    peak_rss = peak_priv = 0.0
    t0 = time.perf_counter()
    for i, idx in enumerate(indices):
        res = pipe.analyze(int(idx))
        store.append(res)                 # arayüzün tuttuğu TEK birikim
        if (i + 1) % 16 == 0:             # arayüzdeki periyodik sayfa bırakma
            source.release_pages()
        r, p = _mem_mb()
        peak_rss, peak_priv = max(peak_rss, r), max(peak_priv, p)
        if i % max(1, n // 8) == 0 or i == n - 1:
            print(f"  blok {idx:>7,}/{pipe.n_blocks:,}  t={res.block.t0:8.1f}s  "
                  f"{res.mean_rpm:6.0f} d/dk  {res.report.severity_label:<7s} "
                  f"skor={res.report.health_score:5.1f}  "
                  f"RSS {r:6.0f} MB | Priv {p:6.0f} MB")
    total = time.perf_counter() - t0

    print("-" * 78)
    print(f"Analiz      : {n} blok / {total:.1f} s  ->  {total / n * 1000:.0f} ms/blok, "
          f"{n / total:.1f} blok/s")
    print(f"Veri hızı   : {n * res.block.duration / total:.1f}x gerçek zaman")
    print(f"Zirve       : RSS {peak_rss:.0f} MB | Private_Dirty {peak_priv:.0f} MB")
    full_mb = store.bytes_per_block * pipe.n_blocks / 1e6
    print(f"Özet deposu : blok başına {store.bytes_per_block} B -> "
          f"tüm kayıt için {full_mb:.1f} MB ({pipe.n_blocks:,} blok)")
    print(f"Artış       : Private_Dirty +{peak_priv - base_priv:.0f} MB "
          f"({size_gb:.1f} GB dosya için)")
    print(f"Oran        : işlenen veri / kullanılan özel bellek = "
          f"{size_gb * 1000 / max(peak_priv - base_priv, 1e-9):.0f}x")

    if lod is not None:
        lod_file = lod.path
        lod.close()
    else:
        lod_file = None
    source.close()
    if not args.keep:
        out.unlink(missing_ok=True)
        out.with_suffix(out.suffix + ".meta.json").unlink(missing_ok=True)
        if lod_file is not None:
            lod_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
