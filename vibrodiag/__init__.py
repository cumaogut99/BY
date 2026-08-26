"""VibroDiag - Dişli kutusu titreşim analizi ve kural tabanlı arıza teşhisi.

Makine öğrenmesi kullanılmaz. Tüm teşhisler:
  * kinematik hesaplamalar (diş sayıları, şaft oranları),
  * sinyal işleme (order tracking, TSA, kurtogram, Hilbert zarfı),
  * açıkça yazılmış eşik/kombinasyon kuralları
üzerinden deterministik olarak üretilir.

Hızlı başlangıç:

    from vibrodiag import AppConfig, DiagnosticPipeline
    from vibrodiag.io.sources import open_source
    from vibrodiag.io.tacho import load_rpm_csv

    source  = open_source("kayit.f32")            # bellek eşlemeli, anında açılır
    profile = load_rpm_csv("devir.csv")
    pipe    = DiagnosticPipeline(source, profile, AppConfig(),
                                 t_start=10.0, t_end=25.0)   # yalnızca bu dilim

    for result in pipe.iter_results():            # blok blok akış
        print(result.report.as_text())

Tüm kaydın zaman alanını çizmek için `.tlod` piramidi kullanılır; ham veri
RAM'e alınmaz:

    from vibrodiag.io.lod import EnvelopeProvider, ensure_lod

    view = EnvelopeProvider(source, ensure_lod(source))
    t, ymin, ymax = view.read(0.0, source.duration, "X", max_points=2000)
"""

from .config import (
    AcquisitionConfig,
    AnalysisConfig,
    AppConfig,
    GearboxConfig,
)
from .diagnosis.rules import DiagnosticReport, Finding, RuleEngine
from .diagnosis.thresholds import Severity, Thresholds
from .kinematics import KinematicState, compute_state
from .pipeline import BlockResult, DiagnosticPipeline
from .summary import BlockSummaryStore

__version__ = "1.0.0"

__all__ = [
    "AcquisitionConfig",
    "AnalysisConfig",
    "AppConfig",
    "GearboxConfig",
    "BlockResult",
    "BlockSummaryStore",
    "DiagnosticPipeline",
    "DiagnosticReport",
    "Finding",
    "RuleEngine",
    "Severity",
    "Thresholds",
    "KinematicState",
    "compute_state",
    "__version__",
]
