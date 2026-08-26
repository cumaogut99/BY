"""Arka plan iş parçacıkları (UI asla bloklanmaz).

Büyük dosyalarda hem yükleme (CSV -> memmap dönüşümü + zaman ekseni piramidi)
hem de analiz uzun sürebilir. Her ikisi de QThread içinde çalışır; UI yalnızca
sinyal alır. Sonuç nesneleri zaten seyreltilmiş dizilerden oluştuğu için iş
parçacıkları arasında büyük veri kopyalanmaz.

Ekranda gösterilen blok, imleç nereye konursa oradaki bloktur ve GEREKTİĞİNDE
yeniden hesaplanır (bkz. `PreviewWorker`). Tarama sürerken imleç isteği aynı
iş parçacığında sıraya alınır (`AnalysisWorker.request_preview`); böylece tek
bir `DiagnosticPipeline` iki iş parçacığından aynı anda kullanılmaz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PySide6 import QtCore

from ..config import AppConfig
from ..io.ingest import ensure_binary
from ..io.lod import ensure_lod
from ..io.sources import open_source
from ..pipeline import DiagnosticPipeline

__all__ = ["LoaderWorker", "AnalysisWorker", "PreviewWorker"]


class LoaderWorker(QtCore.QObject):
    """Veri dosyasını açar; metin -> memmap dönüşümü ve LOD piramidini üretir."""

    progress = QtCore.Signal(float, str)
    lod_ready = QtCore.Signal(object)       # LodPyramid | None  (loaded'dan ÖNCE)
    loaded = QtCore.Signal(object)          # SignalSource
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, path: str, config: AppConfig,
                 usecols: Optional[Sequence[int]] = None,
                 sample_rate: Optional[float] = None,
                 build_lod: bool = True):
        super().__init__()
        self.path = Path(path)
        self.config = config
        self.usecols = usecols
        self.sample_rate = sample_rate
        self.build_lod = bool(build_lod)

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
                    progress=lambda p, m: self.progress.emit(0.6 * p, m),
                )
            else:
                self.progress.emit(0.05, "Bellek eşlemesi açılıyor")
                src = open_source(self.path, fs, acq.channels)

            # Zaman ekseni piramidi: ham veri ilk kez yüklendiğinde bir kez
            # kurulur, sonraki açılışlarda önbellekten gelir. Üretilemezse
            # (salt-okunur dizin vb.) gezinti grafiği ham veriden okur.
            lod = None
            if self.build_lod:
                lod = ensure_lod(
                    src, self.config.cache_dir,
                    progress=lambda p, m: self.progress.emit(0.6 + 0.4 * p, m),
                )
            self.lod_ready.emit(lod)
            self.progress.emit(1.0, "Hazır")
            self.loaded.emit(src)
        except Exception as exc:                      # noqa: BLE001 - UI'ya iletilir
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()


class AnalysisWorker(QtCore.QObject):
    """Seçili aralıktaki blokları sırayla analiz eder.

    Tarama sürerken kullanıcı imleci başka bir bloğa taşırsa istek
    `request_preview()` ile buraya bırakılır; blok sınırında karşılanır ve
    `preview` sinyaliyle döner. İstek AYNI iş parçacığında işlendiği için
    hat (pipeline) hiçbir zaman iki yerden birden kullanılmaz.
    """

    result = QtCore.Signal(object)          # BlockResult (sıralı tarama)
    preview = QtCore.Signal(object)         # BlockResult (imleç isteği)
    progress = QtCore.Signal(int, int)      # (tamamlanan, toplam)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    # Tarama ilerledikçe memmap'in dokunulan sayfaları birikir. Bu kadar
    # blokta bir eşleme yenilenir; ölçülen bellek blok sayısından bağımsız
    # kalır (bkz. SignalSource.release_pages).
    RELEASE_EVERY = 128

    def __init__(self, pipeline: DiagnosticPipeline, start_index: int = 0,
                 max_blocks: Optional[int] = None):
        super().__init__()
        self.pipeline = pipeline
        self.start_index = int(start_index)
        self.max_blocks = max_blocks
        self._stop = False
        self._mutex = QtCore.QMutex()
        self._preview_index: Optional[int] = None

    @QtCore.Slot()
    def stop(self) -> None:
        self._stop = True

    def request_preview(self, index: int) -> None:
        """UI iş parçacığından çağrılır; yalnızca EN SON istek saklanır."""
        self._mutex.lock()
        try:
            self._preview_index = int(index)
        finally:
            self._mutex.unlock()

    def _take_preview(self) -> Optional[int]:
        self._mutex.lock()
        try:
            index, self._preview_index = self._preview_index, None
        finally:
            self._mutex.unlock()
        return index

    def _serve_preview(self) -> None:
        index = self._take_preview()
        if index is None:
            return
        if 0 <= index < self.pipeline.n_blocks:
            # update_state=False: tarama durumları (trend, NA4* temel çizgisi)
            # bozulmaz - önizleme geçici kopyalar üzerinde çalışır.
            self.preview.emit(self.pipeline.analyze(index, update_state=False))

    @QtCore.Slot()
    def run(self) -> None:
        try:
            total = self.pipeline.n_blocks
            end = total if self.max_blocks is None else min(
                total, self.start_index + self.max_blocks)
            done = 0
            for i in range(self.start_index, end):
                if self._stop:
                    break
                res = self.pipeline.analyze(i)
                self.result.emit(res)
                self.progress.emit(i + 1 - self.start_index, end - self.start_index)
                self._serve_preview()
                done += 1
                if self.RELEASE_EVERY and done % self.RELEASE_EVERY == 0:
                    self.pipeline.source.release_pages()
            self._serve_preview()
        except Exception as exc:                      # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()


class PreviewWorker(QtCore.QObject):
    """Tek bir bloğu (imlecin bulunduğu bloğu) hesaplar.

    Tarama çalışmıyorken kullanılır. Hat durumları GEÇİCİ kopyalar üzerinde
    işletilir; tamamlanmış bir taramanın trend/temel çizgileri bozulmaz.
    """

    result = QtCore.Signal(object)          # BlockResult
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, pipeline: DiagnosticPipeline, index: int):
        super().__init__()
        self.pipeline = pipeline
        self.index = int(index)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            if 0 <= self.index < self.pipeline.n_blocks:
                self.result.emit(self.pipeline.analyze(self.index, update_state=False))
        except Exception as exc:                      # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()
