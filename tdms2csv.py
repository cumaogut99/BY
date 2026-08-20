#!/usr/bin/env python3
"""TDMS → CSV Dönüştürücü (bağımsız araç).

    python tdms2csv.py                       # grafik arayüz
    python tdms2csv.py --cli kayit.tdms -o cikti/    # komut satırı
    python tdms2csv.py --cli kayit.tdms --list       # içeriği göster

Gereksinimler: numpy, nptdms  (arayüz için ayrıca PySide6)
    pip install numpy nptdms PySide6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--cli":
        from tdms2csv.cli import main as cli_main
        return cli_main(argv[1:])
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        from tdms2csv.gui import run
    except ImportError as exc:
        print(f"Grafik arayüz başlatılamadı: {exc}\n"
              f"Kurulum:  pip install PySide6 nptdms numpy\n"
              f"Komut satırı için:  python tdms2csv.py --cli --help")
        return 2
    return run()


if __name__ == "__main__":
    sys.exit(main())
