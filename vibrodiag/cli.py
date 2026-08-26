"""Komut satırı arayüzü.

Kullanım:
    python -m vibrodiag.cli simulate  --out data/sim.f32 --fault local_crack:Z1:1.5
    python -m vibrodiag.cli analyze   --data data/sim.f32 --rpm data/rpm.csv --csv out.csv
    python -m vibrodiag.cli gui       [--data ... --rpm ...]
    python -m vibrodiag.cli info
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional, Sequence


from .config import AppConfig
from .io.ingest import ensure_binary
from .io.sources import open_source
from .io.tacho import constant_rpm_profile, load_rpm_csv
from .kinematics import compute_state
from .pipeline import DiagnosticPipeline


# --------------------------------------------------------------------------
def _parse_fault(text: str):
    from .simulate import FaultSpec
    parts = text.split(":")
    kind = parts[0]
    target = parts[1] if len(parts) > 1 else "Z1"
    sev = float(parts[2]) if len(parts) > 2 else 1.0
    ramp = len(parts) > 3 and parts[3].lower() in ("ramp", "1", "true")
    return FaultSpec(kind=kind, target=target, severity=sev, ramp=ramp)


def cmd_simulate(args: argparse.Namespace) -> int:
    from .simulate import SimulationSpec, simulate_to_file
    cfg = AppConfig()
    spec = SimulationSpec(
        duration=args.duration,
        rpm_start=args.rpm,
        rpm_end=args.rpm_end,
        rpm_ripple=args.rpm_ripple,
        noise=args.noise,
        seed=args.seed,
        faults=[_parse_fault(f) for f in (args.fault or [])],
    )
    out = Path(args.out)
    src, profile = simulate_to_file(out, spec, cfg.gearbox, cfg.acquisition)
    rpm_path = out.with_suffix(".rpm.csv")
    with open(rpm_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "rpm"])
        for t, r in zip(profile.time, profile.rpm):
            w.writerow([f"{t:.6f}", f"{r:.3f}"])
    size_mb = out.stat().st_size / 1e6
    print(f"Veri     : {out}  ({src.n_samples} örnek, {size_mb:.1f} MB, "
          f"{src.duration:.1f} s, {len(src.channel_names)} kanal)")
    print(f"Devir    : {rpm_path}")
    print(f"Hatalar  : {[f'{f.kind}@{f.target}' for f in spec.faults] or 'yok (sağlıklı)'}")
    return 0


def _open_inputs(args: argparse.Namespace, cfg: AppConfig):
    data_path = Path(args.data)
    if data_path.suffix.lower() in (".csv", ".txt", ".tsv"):
        usecols = ([int(c) for c in args.usecols.split(",")]
                   if getattr(args, "usecols", None) else None)
        source = ensure_binary(
            data_path, cfg.cache_dir, cfg.acquisition.sample_rate,
            channel_names=cfg.acquisition.channels,
            usecols=usecols,
            progress=lambda p, m: print(f"\r  {m}: %{p * 100:.0f}", end="", flush=True),
        )
        print()
    else:
        source = open_source(data_path, cfg.acquisition.sample_rate,
                             cfg.acquisition.channels)
    if args.rpm:
        profile = load_rpm_csv(args.rpm)
    elif args.constant_rpm:
        profile = constant_rpm_profile(args.constant_rpm, source.duration)
    else:
        raise SystemExit("--rpm <csv> veya --constant-rpm <deger> verilmeli")
    return source, profile


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = AppConfig()
    if args.config:
        cfg = AppConfig.load(args.config)
    if args.revs_per_block:
        from dataclasses import replace
        cfg.analysis = replace(cfg.analysis, revs_per_block=args.revs_per_block)
    source, profile = _open_inputs(args, cfg)
    pipe = DiagnosticPipeline(source, profile, cfg, max_blocks=args.max_blocks,
                              t_start=args.t_start or 0.0, t_end=args.t_end)

    span = ""
    if args.t_start or args.t_end is not None:
        span = (f"  [aralık {args.t_start or 0.0:.2f} - "
                f"{args.t_end if args.t_end is not None else source.duration:.2f} s]")
    print(f"Kaynak   : {args.data}")
    print(f"Süre     : {source.duration:.1f} s @ {source.sample_rate:.0f} Hz "
          f"({source.n_samples:,} örnek/kanal){span}")
    print(f"Devir    : {profile.mean_rpm:.0f} d/dk ortalama "
          f"({profile.rpm.min():.0f} - {profile.rpm.max():.0f})")
    print(f"Blok     : {pipe.n_blocks} adet x {cfg.analysis.revs_per_block} tur, "
          f"birincil kanal = {pipe.primary_channel}")
    print("-" * 70)
    for line in compute_state(cfg.gearbox, profile.mean_rpm).summary_lines():
        print(line)
    print("-" * 70)

    rows: List[dict] = []
    last = None
    for res in pipe.iter_results():
        rows.append(res.indicator_row())
        last = res
        if args.verbose:
            print(f"blok {res.index:3d}  {res.block.t0:7.2f}s  "
                  f"{res.mean_rpm:6.0f} d/dk  "
                  f"{res.report.severity_label:<7s} "
                  f"skor={res.report.health_score:5.1f}  ({res.elapsed_ms:.0f} ms)")
    if last is None:
        print("Analiz edilecek blok bulunamadı (kayıt çok kısa veya devir çok düşük).")
        return 1

    print("\n" + "=" * 70)
    print("SON BLOK TEŞHİS RAPORU")
    print("=" * 70)
    print(last.report.as_text())
    print("\nSağlık indeksleri (son blok):")
    hdr = f"  {'Dişli':<28s} {'FM0':>7s} {'FM4':>7s} {'M6A':>9s} {'NA4*':>8s} {'SLF':>7s} {'RMS':>8s}"
    print(hdr)
    for key, ci in last.indicators.items():
        print(f"  {ci.gear_name + f' (Z={ci.teeth})':<28s} {ci.fm0:7.2f} {ci.fm4:7.2f} "
              f"{ci.m6a:9.1f} {ci.na4_star:8.2f} {ci.slf:7.3f} {ci.rms:8.4f}")

    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nTrend CSV yazıldı: {args.csv} ({len(rows)} blok x {len(keys)} kolon)")
    return 0


def cmd_lod(args: argparse.Namespace) -> int:
    """Ham veri için zaman ekseni piramidini (.tlod) üretir/doğrular."""
    from .io.lod import ensure_lod
    from .io.sources import open_source

    cfg = AppConfig()
    source = open_source(args.data, cfg.acquisition.sample_rate,
                         cfg.acquisition.channels)
    pyramid = ensure_lod(source, cfg.cache_dir,
                         progress=lambda f, m: print(f"  %{f * 100:5.1f}  {m}", end="\r"))
    print()
    if pyramid is None:
        print("Piramit üretilemedi (yazılabilir dizin yok); ham okuma kullanılacak.")
        source.close()
        return 1
    raw = source.n_samples * source.n_channels * 4
    size = pyramid.path.stat().st_size
    print(f"Piramit  : {pyramid.path}")
    print(f"Boyut    : {size / 1e6:.1f} MB  (ham verinin %{100 * size / raw:.2f}'i)")
    print(f"Katmanlar: {len(pyramid.levels)}")
    for i, lv in enumerate(pyramid.levels):
        print(f"  {i}: kova başına {lv.factor:>9,} örnek  ->  {lv.n_buckets:>10,} kova")
    pyramid.close()
    source.close()
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    try:
        from .ui.main_window import run_app
    except ImportError as exc:
        print(f"GUI başlatılamadı: {exc}\n"
              f"PySide6 ve pyqtgraph kurulu olmalı:  pip install PySide6 pyqtgraph")
        return 2
    return run_app(data=args.data, rpm=args.rpm, constant_rpm=args.constant_rpm,
                   debug=getattr(args, "debug", False))


def cmd_info(args: argparse.Namespace) -> int:
    cfg = AppConfig()
    gb = cfg.gearbox
    print(f"Dişli kutusu : {gb.name}")
    print(f"Diş sayıları : Z1={gb.z1_teeth}  Z2={gb.z2_teeth}  "
          f"Z2B={gb.stage2_pinion_teeth}  Z3={gb.z3_teeth}")
    print(f"Ara dişli (idler) düzeni: {'EVET' if gb.is_idler else 'HAYIR'}")
    print(f"Örnekleme    : {cfg.acquisition.sample_rate:.0f} Hz, "
          f"kanallar {cfg.acquisition.channels}")
    print("-" * 70)
    for line in compute_state(gb, args.rpm).summary_lines():
        print(line)
    if gb.gmf_degenerate:
        print("\nUYARI: GMF1 ve GMF2 çakışıyor (ara dişli düzeni). Kademe ayrımı "
              "TSA ve yan bant aralığı ile yapılır.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vibrodiag",
        description="Dişli kutusu titreşim analizi ve kural tabanlı arıza teşhisi",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="Sentetik test verisi üret")
    s.add_argument("--out", default="data/sim.f32")
    s.add_argument("--duration", type=float, default=30.0)
    s.add_argument("--rpm", type=float, default=1200.0)
    s.add_argument("--rpm-end", type=float, default=None)
    s.add_argument("--rpm-ripple", type=float, default=0.0)
    s.add_argument("--noise", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fault", action="append",
                   help="tur:hedef:siddet[:ramp] (orn: local_crack:Z1:1.5)")
    s.set_defaults(func=cmd_simulate)

    a = sub.add_parser("analyze", help="Kaydı analiz et ve rapor üret")
    a.add_argument("--data", required=True)
    a.add_argument("--rpm", help="devir CSV dosyası (time,rpm)")
    a.add_argument("--constant-rpm", type=float, default=None)
    a.add_argument("--config", default=None)
    a.add_argument("--csv", default=None, help="blok bazlı indeks trendini yaz")
    a.add_argument("--usecols", default=None,
                   help="CSV kolon indeksleri (örn. 1,2,3). Verilmezse zaman/sıra "
                        "kolonu otomatik atlanır.")
    a.add_argument("--max-blocks", type=int, default=None)
    a.add_argument("--t-start", type=float, default=None,
                   help="analiz aralığının başlangıcı [s] (arayüzdeki taralı bölge)")
    a.add_argument("--t-end", type=float, default=None,
                   help="analiz aralığının sonu [s]")
    a.add_argument("--revs-per-block", type=int, default=None)
    a.add_argument("-v", "--verbose", action="store_true")
    a.set_defaults(func=cmd_analyze)

    g = sub.add_parser("gui", help="Grafik arayüzü başlat")
    g.add_argument("--data", default=None)
    g.add_argument("--rpm", default=None)
    g.add_argument("--constant-rpm", type=float, default=None)
    g.add_argument("--debug", action="store_true",
                   help="ayrıntılı kayıt tut")
    g.set_defaults(func=cmd_gui)

    L = sub.add_parser("lod", help="Zaman ekseni piramidini (.tlod) üret/incele")
    L.add_argument("--data", required=True)
    L.set_defaults(func=cmd_lod)

    i = sub.add_parser("info", help="Kinematik frekansları göster")
    i.add_argument("--rpm", type=float, default=1200.0)
    i.set_defaults(func=cmd_info)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
