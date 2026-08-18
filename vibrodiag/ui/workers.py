"""Arka plan iş parçacıkları (UI asla bloklanmaz).

Büyük dosyalarda hem yükleme (CSV -> memmap dönüşümü) hem de analiz uzun
sürebilir. Her ikisi de QThread içinde çalışır; UI yalnızca sinyal alır.
Sonuç nesneleri zaten seyreltilmiş dizilerden oluştuğu için iş parçacıkları
arasında büyük veri kopyalanmaz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PySide6 import QtCore

from ..config import AppConfig
from ..io.ingest import ensure_binary
from ..io.sources import open_source
from ..pipeline import DiagnosticPipeline

__all__ = ["LoaderWorker", "AnalysisWorker"]


class LoaderWorker(QtCore.QObject):
    """Veri dosyasını açar; gerekiyorsa metin -> memmap dönüşümü yapar."""

    progress = QtCore.Signal(float, str)
    loaded = QtCore.Signal(object)          # SignalSource
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, path: str, config: AppConfig,
                 usecols: Optional[Sequence[int]] = None,
                 sample_rate: Optional[float] = None):
        super().__init__()
        self.path = Path(path)
        self.config = config
        self.usecols = usecols
        self.sample_rate = sample_rate

    @QtCore.Slot()
    def run(self) -> None:
        try:
            acq = self.config.acquisition
            fs = self.sample_rate or acq.sample_rate
            if self.path.suffix.lower() in (".csv", ".txt", ".tsv"):
                src = ensure_binary(
                    self.path, self.config.cache_dir, fs,
                    channel_names=acq.channels,
                    usecols=self.usecols,
                    progress=lambda p, m: self.progress.emit(p, m),
                )
            else:
                self.progress.emit(0.5, "Bellek eşlemesi açılıyor")
                src = open_source(self.path, fs, acq.channels)
            self.progress.emit(1.0, "Hazır")
            self.loaded.emit(src)
        except Exception as exc:                      # noqa: BLE001 - UI'ya iletilir
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()


class AnalysisWorker(QtCore.QObject):
    """Blokları sırayla analiz eder ve her sonucu UI'ya gönderir."""

    result = QtCore.Signal(object)          # BlockResult
    progress = QtCore.Signal(int, int)      # (tamamlanan, toplam)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, pipeline: DiagnosticPipeline, start_index: int = 0,
                 max_blocks: Optional[int] = None):
        super().__init__()
        self.pipeline = pipeline
        self.start_index = int(start_index)
        self.max_blocks = max_blocks
        self._stop = False

    @QtCore.Slot()
    def stop(self) -> None:
        self._stop = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            total = self.pipeline.n_blocks
            end = total if self.max_blocks is None else min(
                total, self.start_index + self.max_blocks)
            for i in range(self.start_index, end):
                if self._stop:
                    break
                res = self.pipeline.analyze(i)
                self.result.emit(res)
                self.progress.emit(i + 1 - self.start_index, end - self.start_index)
        except Exception as exc:                      # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()
