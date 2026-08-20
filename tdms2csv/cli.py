"""TDMS -> CSV komut satırı arayüzü (bağımsız araç).

Örnekler
--------
    # Dosyanın içinde ne var? (veri okunmaz, anlıktır)
    python tdms2csv.py --cli kayit.tdms --list

    # Tüm grupları CSV'ye çevir (her grup ayrı dosya)
    python tdms2csv.py --cli kayit.tdms -o cikti/

    # Tek grup, tek dosya
    python tdms2csv.py --cli kayit.tdms --group "Titresim" -o olcum.csv

    # Türkçe Excel uyumlu (noktalı virgül + virgüllü ondalık)
    python tdms2csv.py --cli kayit.tdms -o cikti/ --excel-tr

    # Hızlı önizleme: her 100. örnek
    python tdms2csv.py --cli kayit.tdms -o onizleme/ --decimate 100

    # Toplu: klasördeki tüm TDMS dosyaları
    python tdms2csv.py --cli olcumler/*.tdms -o cikti/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from .core import (
    ConversionOptions,
    TdmsImportError,
    convert_file,
    safe_inspect,
)

__all__ = ["main", "build_parser"]


def _progress(fraction: float, message: str) -> None:
    if message.startswith("UYARI"):
        print(f"\r{' ' * 96}\r{message}")
        return
    bar_len = 24
    filled = int(bar_len * min(max(fraction, 0.0), 1.0))
    bar = "#" * filled + "-" * (bar_len - filled)
    line = f"\r[{bar}] %{fraction * 100:5.1f}  {message[:60]:<60s}"
    print(line, end="\n" if "yazıldı" in message else "", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tdms2csv",
        description="TDMS (NI / DEWESoft) dosyalarını CSV'ye çevirir",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("src", nargs="+", help="kaynak .tdms dosyaları")
    p.add_argument("-o", "--out", default=None,
                   help="çıktı dosyası (.csv) veya dizini; "
                        "verilmezse kaynak dosyanın yanına yazılır")
    p.add_argument("--list", action="store_true",
                   help="içeriği göster ve çık (dönüşüm yapmaz)")
    p.add_argument("--group", action="append", default=None,
                   help="yalnızca bu grup (birden çok kez verilebilir)")
    p.add_argument("--channels", nargs="+", default=None,
                   help="yalnızca bu kanallar (ad veya 'Grup/Kanal')")
    p.add_argument("--no-time", action="store_true", help="zaman sütunu ekleme")
    p.add_argument("--delimiter", default=",", help="sütun ayırıcısı (varsayılan ,)")
    p.add_argument("--decimal", default=".", choices=[".", ","],
                   help="ondalık ayırıcı (varsayılan .)")
    p.add_argument("--excel-tr", action="store_true",
                   help="Türkçe Excel uyumu: ayırıcı ';' ve ondalık ','")
    p.add_argument("--float-format", default="%.6g",
                   help="sayı biçimi (varsayılan %%.6g)")
    p.add_argument("--decimate", type=int, default=1,
                   help="her N'inci örneği yaz (önizleme için)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="en fazla bu kadar satır yaz")
    p.add_argument("--chunk", type=int, default=1 << 18,
                   help="akış parça boyutu (örnek); belleği bu belirler")
    p.add_argument("-q", "--quiet", action="store_true", help="ilerlemeyi gösterme")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    sources: List[Path] = []
    for pattern in args.src:
        path = Path(pattern)
        if path.is_dir():
            sources.extend(sorted(path.glob("*.tdms")))
        elif any(ch in pattern for ch in "*?["):
            sources.extend(sorted(Path().glob(pattern)))
        else:
            sources.append(path)
    missing = [p for p in sources if not p.exists()]
    if missing:
        print(f"HATA: bulunamadı: {', '.join(str(m) for m in missing)}",
              file=sys.stderr)
        return 2
    if not sources:
        print("HATA: kaynak dosya bulunamadı", file=sys.stderr)
        return 2

    try:
        infos = [safe_inspect(p) for p in sources]
    except TdmsImportError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 3

    if args.list:
        for info in infos:
            print(info.describe())
            print()
        return 0

    delimiter = ";" if args.excel_tr else args.delimiter
    decimal = "," if args.excel_tr else args.decimal
    try:
        options = ConversionOptions(
            include_time=not args.no_time,
            delimiter=delimiter,
            decimal=decimal,
            float_format=args.float_format,
            decimate=args.decimate,
            max_rows=args.max_rows,
            chunk=args.chunk,
        )
        options.validate()
    except ValueError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2

    progress = None if args.quiet else _progress
    started = time.perf_counter()
    written = []
    failed = 0

    for info in infos:
        if not info.ok:
            print(f"ATLANDI {info.path.name}: {info.error}", file=sys.stderr)
            failed += 1
            continue
        out = Path(args.out) if args.out else info.path.parent
        if len(sources) > 1 and out.suffix.lower() == ".csv":
            print("HATA: birden çok kaynak için -o bir DİZİN olmalı", file=sys.stderr)
            return 2
        if not args.quiet:
            print(f"\n{info.path.name}  ({len(info.groups)} grup, "
                  f"{len(info.channels)} kanal)")
        try:
            results = convert_file(info.path, out, options,
                                   groups=args.group, channels=args.channels,
                                   progress=progress)
            written.extend(results)
        except ValueError as exc:
            print(f"\nATLANDI {info.path.name}: {exc}", file=sys.stderr)
            failed += 1
        except Exception as exc:                      # noqa: BLE001
            print(f"\nHATA {info.path.name}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            failed += 1

    elapsed = time.perf_counter() - started
    total_mb = sum(r.bytes_written for r in written) / 1e6
    total_rows = sum(r.rows for r in written)
    print(f"\nTamamlandı: {len(written)} dosya, {total_rows:,} satır, "
          f"{total_mb:.1f} MB, {elapsed:.1f} s")
    for r in written:
        print(f"  {r.target}")
    if failed:
        print(f"{failed} dosya atlandı/başarısız.", file=sys.stderr)
    return 1 if failed and not written else 0


if __name__ == "__main__":                            # pragma: no cover
    sys.exit(main())
