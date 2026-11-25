"""Arka plan işçisi: bir kaydı açar, devir profilini kurar ve tümünü analiz eder.

Hem test kaydı hem de referans kaydı aynı işçiyle analiz edilir. UI yalnızca
sinyal alır; hiçbir zaman bloklanmaz. Sonuç nesneleri zaten seyreltilmiş
dizilerden oluştuğu için iş parçacıkları arasında büyük veri kopyalanmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from PySide6 import QtCore

from ..config import AppConfig
from ..io.ingest import ensure_binary
from ..io.sources import open_source
from ..io.tacho import constant_rpm_profile, load_rpm_csv
from ..reference import RecordingAnalysis, analyze_recording

__all__ = ["RecordingRequest", "RecordingOutcome", "RecordingWorker"]


@dataclass
class RecordingRequest:
    """Kullanıcının kayıt diyaloğunda seçtikleri."""

    data_path: str
    rpm_path: Optional[str] = None
    constant_rpm: Optional[float] = None
    name: str = ""
    channel: Optional[str] = None             # None -> otomatik
    usecols: Optional[Sequence[int]] = None   # CSV kolon eşlemesi
    sample_rate: Optional[float] = None

    @property
    def display_name(self) -> str:
        return self.name or Path(self.data_path).stem

    @property
    def rpm_text(self) -> str:
        if self.rpm_path:
            return Path(self.rpm_path).name
        if self.constant_rpm:
            return f"sabit {self.constant_rpm:.0f} d/dk"
        return "—"


@dataclass
class RecordingOutcome:
    request: RecordingRequest
    analysis: RecordingAnalysis
    source: object = None                     # keep_source=True ise açık kaynak
    profile: object = None
    duration: float = 0.0
    sample_rate: float = 0.0
    extra: dict = field(default_factory=dict)


class RecordingWorker(QtCore.QObject):
    """Kaydı yükler ve analiz eder."""

    status = QtCore.Signal(str)
    progress = QtCore.Signal(int, int)        # (tamamlanan blok, toplam)
    result = QtCore.Signal(object)            # BlockResult (emit_blocks=True ise)
    done = QtCore.Signal(object)              # RecordingOutcome
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, request: RecordingRequest, config: AppConfig,
                 emit_blocks: bool = False, keep_source: bool = False):
        super().__init__()
        self.request = request
        self.config = config
        self.emit_blocks = emit_blocks
        self.keep_source = keep_source
        self._stop = False

    @QtCore.Slot()
    def stop(self) -> None:
        self._stop = True

    def _stopped(self) -> bool:
        return self._stop

    def _load(self):
        req, cfg = self.request, self.config
        acq = cfg.acquisition
        fs = req.sample_rate or acq.sample_rate
        path = Path(req.data_path)
        if path.suffix.lower() in (".csv", ".txt", ".tsv"):
            source = ensure_binary(
                path, cfg.cache_dir, fs, channel_names=acq.channels,
                usecols=req.usecols,
                progress=lambda p, m: self.status.emit(f"{m} (%{p * 100:.0f})"),
            )
        else:
            self.status.emit("Kayıt açılıyor")
            source = open_source(path, fs, acq.channels)
        if req.rpm_path:
            profile = load_rpm_csv(req.rpm_path)
        elif req.constant_rpm:
            profile = constant_rpm_profile(req.constant_rpm, source.duration)
        else:
            raise ValueError("Devir bilgisi yok: devir dosyası veya sabit devir seçin.")
        return source, profile

    @QtCore.Slot()
    def run(self) -> None:
        source = None
        try:
            source, profile = self._load()
            self.status.emit(f"Analiz ediliyor: {self.request.display_name}")
            analysis = analyze_recording(
                source, profile, self.config,
                name=self.request.display_name,
                channel=self.request.channel,
                on_result=self.result.emit if self.emit_blocks else None,
                on_progress=self.progress.emit,
                should_stop=self._stopped,
            )
            outcome = RecordingOutcome(
                request=self.request, analysis=analysis,
                source=source if self.keep_source else None, profile=profile,
                duration=float(source.duration), sample_rate=float(source.sample_rate),
            )
            if not self.keep_source:
                source.close()
            source = None                             # sahipliği devredildi / kapatıldı
            self.done.emit(outcome)
        except Exception as exc:                      # noqa: BLE001 - UI'ya iletilir
            if source is not None:
                try:
                    source.close()
                except Exception:                     # noqa: BLE001
                    pass
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished.emit()
