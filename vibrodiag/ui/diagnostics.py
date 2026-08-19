"""Çökme/hata izleme altyapısı.

Grafik arayüzler sessizce ölebilir: PySide6, C++ tarafından çağrılan Python
kodunda yakalanmayan bir istisna olursa süreci sonlandırır; yerel (native)
Windows diyaloglarına yüklenen üçüncü taraf shell uzantıları (DLP, antivirüs,
bulut senkronizasyonu) ise doğrudan erişim ihlali üretebilir. Her iki durumda
konsolda iz kalmaz ve pencere kapanıp gider.

Bu modül üç ağı birden kurar:
  1. Dosyaya log  - tüm uygulama olayları zaman damgalı kaydedilir.
  2. faulthandler - süreç seviyesindeki çökmelerde (erişim ihlali) Python
                    çağrı yığını log dosyasına yazılır.
  3. Qt + Python istisna kancaları - yakalanmayan istisnalar ve Qt uyarıları
                    (örn. "QBackingStore::endPaint() called with active
                    painter") log dosyasına düşer.

Böylece kullanıcı çökme sonrası tek bir dosyayı paylaşarak nedeni bildirebilir.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import platform
import sys
import threading
import traceback
from pathlib import Path
from typing import Optional, TextIO

__all__ = ["log_file_path", "install", "log", "installed_log_path"]

_LOG_NAME = "vibrodiag.log"
_installed_path: Optional[Path] = None
_fault_stream: Optional[TextIO] = None

log = logging.getLogger("vibrodiag")


def log_file_path() -> Path:
    """Log dosyasının yolu (platforma uygun kullanıcı dizininde)."""
    env = os.environ.get("VIBRODIAG_LOG_DIR")
    if env:
        base = Path(env)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vibrodiag"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME",
                                   Path.home() / ".local" / "state")) / "vibrodiag"
    return base / _LOG_NAME


def installed_log_path() -> Optional[Path]:
    return _installed_path


def install(debug: bool = False, log_path: Optional[Path] = None) -> Path:
    """Log dosyasını, çökme yakalayıcıyı ve istisna kancalarını kurar."""
    global _installed_path, _fault_stream

    path = Path(log_path) if log_path else log_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"
    )
    root = logging.getLogger()
    root.setLevel(level)
    # aynı süreçte iki kez kurulursa eski işleyicileri tekrarlamayalım
    for h in list(root.handlers):
        if getattr(h, "_vibrodiag", False):
            root.removeHandler(h)

    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(level)
    fh._vibrodiag = True                    # type: ignore[attr-defined]
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
    sh.setLevel(logging.WARNING if not debug else logging.DEBUG)
    sh._vibrodiag = True                    # type: ignore[attr-defined]
    root.addHandler(sh)

    # --- süreç seviyesi çökmeler (erişim ihlali, segfault) ---
    try:
        _fault_stream = open(path, "a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_fault_stream, all_threads=True)
    except OSError:                          # pragma: no cover
        faulthandler.enable(all_threads=True)

    # --- yakalanmayan Python istisnaları ---
    def _excepthook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.critical("Yakalanmayan istisna:\n%s",
                     "".join(traceback.format_exception(exc_type, exc, tb)))

    sys.excepthook = _excepthook

    def _thread_hook(args) -> None:          # pragma: no cover - iş parçacığı
        log.critical("İş parçacığında yakalanmayan istisna (%s):\n%s",
                     args.thread.name if args.thread else "?",
                     "".join(traceback.format_exception(
                         args.exc_type, args.exc_value, args.exc_traceback)))

    threading.excepthook = _thread_hook

    _install_qt_handler()

    log.info("=" * 70)
    log.info("VibroDiag başlatıldı | Python %s | %s %s",
             platform.python_version(), platform.system(), platform.release())
    log.info("Log dosyası: %s", path)
    try:
        import numpy
        import scipy
        log.info("numpy %s | scipy %s", numpy.__version__, scipy.__version__)
    except ImportError:                      # pragma: no cover
        pass
    try:
        import PySide6
        import pyqtgraph
        log.info("PySide6 %s | pyqtgraph %s", PySide6.__version__, pyqtgraph.__version__)
    except ImportError:                      # pragma: no cover
        pass

    _installed_path = path
    return path


def _install_qt_handler() -> None:
    """Qt'nin kendi uyarı/hata mesajlarını log dosyasına yönlendirir."""
    try:
        from PySide6 import QtCore
    except ImportError:                      # pragma: no cover - GUI yok
        return

    qt_log = logging.getLogger("vibrodiag.qt")
    levels = {
        QtCore.QtMsgType.QtDebugMsg: logging.DEBUG,
        QtCore.QtMsgType.QtInfoMsg: logging.INFO,
        QtCore.QtMsgType.QtWarningMsg: logging.WARNING,
        QtCore.QtMsgType.QtCriticalMsg: logging.ERROR,
        QtCore.QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def handler(msg_type, context, message) -> None:
        level = levels.get(msg_type, logging.INFO)
        where = ""
        if getattr(context, "file", None):
            where = f" ({context.file}:{context.line})"
        qt_log.log(level, "%s%s", message, where)
        if level >= logging.ERROR:
            # ölümcül Qt hatalarında yığını da bırak
            qt_log.log(level, "Çağrı yığını:\n%s", "".join(traceback.format_stack()))

    QtCore.qInstallMessageHandler(handler)
