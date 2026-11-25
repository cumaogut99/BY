#!/usr/bin/env python3
"""VibroDiag grafik arayüzünü başlatır.

    python run.py                                  # boş arayüz
    python run.py --data kayit.f32 --rpm devir.csv # dosyalarla açılır
    python run.py --data kayit.f32 --constant-rpm 1200
    python run.py --ref referans.json              # belirli bir referansla
"""

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="VibroDiag - Dişli kutusu titreşim teşhisi")
    ap.add_argument("--data", default=None, help="ivmeölçer verisi (.f32/.bin/.npy/.csv)")
    ap.add_argument("--rpm", default=None, help="devir CSV dosyası (time,rpm)")
    ap.add_argument("--constant-rpm", type=float, default=None, help="sabit devir [d/dk]")
    ap.add_argument("--ref", default=None,
                    help="referans dosyası (varsayılan ~/.vibrodiag/referans.json)")
    ap.add_argument("--debug", action="store_true",
                    help="ayrıntılı kayıt tut (sorun bildirirken bu kaydı paylaşın)")
    args = ap.parse_args()

    try:
        from vibrodiag.ui.main_window import run_app
    except ImportError as exc:
        print(f"GUI başlatılamadı: {exc}")
        print("Kurulum:  pip install -r requirements.txt")
        return 2
    return run_app(data=args.data, rpm=args.rpm, constant_rpm=args.constant_rpm,
                   debug=args.debug, reference=args.ref)


if __name__ == "__main__":
    sys.exit(main())
