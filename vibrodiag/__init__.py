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
    pipe    = DiagnosticPipeline(source, profile, AppConfig())

    for result in pipe.iter_results():            # blok blok akış
        print(result.report.as_text())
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

__version__ = "1.0.0"

__all__ = [
    "AcquisitionConfig",
    "AnalysisConfig",
    "AppConfig",
    "GearboxConfig",
    "BlockResult",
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
