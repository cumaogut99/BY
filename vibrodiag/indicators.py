"""Sağlık İndeksleri (Condition Indicators - CIs).

Tümü kapalı formda, deterministik istatistiklerdir. Hiçbir öğrenme yoktur.

Genel:      RMS, Peak, Peak-to-Peak, Crest Factor, Kurtosis, Skewness
Dişli özel: FM0, FM4, M6A, M8A, NA4*, SLF, ER (Energy Ratio), Sideband Index

Kaynak tanımlar (Zakrajsek et al., NASA TM; Decker & Lewicki):
  FM0 = PP(TSA) / Σ A(n·GMF)
  FM4 = kurtosis(difference)                            [sağlıklıda ~3]
  M6A = N² Σ d⁶ / (Σ d²)³                               [sağlıklıda ~15]
  M8A = N³ Σ d⁸ / (Σ d²)⁴                               [sağlıklıda ~105]
  NA4 = (1/N Σ r⁴) / (ortalama varyans)²
  NA4*= NA4'ün paydası sağlıklı çalışmada dondurulmuş hali (trend takibi)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Deque, Dict, List, Optional

import numpy as np

from .dsp.decomposition import GearSignals

__all__ = [
    "BasicStats",
    "GearIndicators",
    "basic_stats",
    "gear_indicators",
    "Na4StarTracker",
    "TrendTracker",
    "Trend",
    "speed_bin_index",
    "speed_bin_label",
]


# --------------------------------------------------------------------------
# Hız kovaları (operating point binning)
# --------------------------------------------------------------------------


def speed_bin_index(rpm: float, width_pct: float = 10.0) -> int:
    """Devri oransal genişlikte bir kovaya eşler.

    NEDEN GEREKLİ: Titreşim indekslerinin çoğu çalışma noktasına (devir/yük)
    bağlıdır. Devir yükseldikçe analiz bandı genişler, artık sinyalin varyansı
    doğal olarak büyür. Tek bir temel çizgi kullanılırsa, bir devir TARAMASI
    (run-up / coast-down) hasar gibi görünür - NA4* paydası "hasar var"
    sanılarak dondurulur ve indeks patlar.

    Çözüm: her hız kovası KENDİ temel çizgisini tutar; karşılaştırma daima
    aynı çalışma noktasındaki geçmiş bloklarla yapılır. Endüstriyel durum
    izleme sistemlerinin standart yaklaşımıdır.

    Kovalar oransaldır (varsayılan %10): 600-660, 660-726, ... Böylece düşük
    ve yüksek devirde çözünürlük dengeli olur.
    """
    if rpm <= 0:
        return -(1 << 30)
    ratio = 1.0 + max(width_pct, 1.0) / 100.0
    return int(np.floor(np.log(rpm / 60.0) / np.log(ratio)))


def speed_bin_label(index: int, width_pct: float = 10.0) -> str:
    """Kovanın devir aralığını okunur biçimde döndürür."""
    ratio = 1.0 + max(width_pct, 1.0) / 100.0
    lo = 60.0 * ratio ** index
    return f"{lo:.0f}-{lo * ratio:.0f} d/dk"


# --------------------------------------------------------------------------
# Genel istatistikler
# --------------------------------------------------------------------------


@dataclass
class BasicStats:
    rms: float = 0.0
    peak: float = 0.0
    peak_to_peak: float = 0.0
    crest_factor: float = 0.0
    kurtosis: float = 0.0
    skewness: float = 0.0
    mean: float = 0.0
    std: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def basic_stats(x: np.ndarray) -> BasicStats:
    """Zaman veya açı tanım bölgesindeki genel istatistikler (tek geçiş)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return BasicStats()
    mean = float(x.mean())
    d = x - mean
    m2 = float(np.mean(d * d))
    std = float(np.sqrt(m2))
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    p2p = float(x.max() - x.min())
    crest = peak / rms if rms > 0 else 0.0
    if m2 > 0:
        m3 = float(np.mean(d ** 3))
        m4 = float(np.mean(d ** 4))
        skew = m3 / m2 ** 1.5
        kurt = m4 / m2 ** 2
    else:
        skew, kurt = 0.0, 0.0
    return BasicStats(
        rms=rms, peak=peak, peak_to_peak=p2p, crest_factor=crest,
        kurtosis=kurt, skewness=skew, mean=mean, std=std,
    )


# --------------------------------------------------------------------------
# Dişli indeksleri
# --------------------------------------------------------------------------


@dataclass
class GearIndicators:
    """Bir dişliye ait tüm sağlık indeksleri."""

    gear_key: str = ""
    gear_name: str = ""
    shaft_key: str = ""
    teeth: int = 0
    channel: str = ""

    # genel
    rms: float = 0.0
    peak: float = 0.0
    crest_factor: float = 0.0
    kurtosis: float = 0.0

    # dişli özel
    fm0: float = 0.0
    fm4: float = 0.0
    m6a: float = 0.0
    m8a: float = 0.0
    na4: float = 0.0
    na4_star: float = 0.0
    slf: float = 0.0            # yan bant enerjisi / GMF enerjisi
    sideband_index: float = 0.0  # 1. mertebe yan bantların ortalama genliği
    energy_ratio: float = 0.0    # std(difference)/std(regular)
    gmf_amplitude: float = 0.0
    gmf_amplitudes: List[float] = field(default_factory=list)
    shaft_1x: float = 0.0
    shaft_2x: float = 0.0
    shaft_3x: float = 0.0
    tsa_rms: float = 0.0
    tsa_p2p: float = 0.0
    sync_ratio: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def scalar_items(self) -> Dict[str, float]:
        d = self.to_dict()
        return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}


def _fm0(gs: GearSignals) -> float:
    mesh = gs.mesh_amplitudes()
    denom = float(np.sum(mesh))
    pp = float(gs.tsa.max() - gs.tsa.min())
    if denom <= 1e-15:
        return 0.0
    return pp / denom


def _fm4(diff: np.ndarray) -> float:
    d = diff - diff.mean()
    m2 = float(np.mean(d * d))
    if m2 <= 1e-30:
        return 0.0
    return float(np.mean(d ** 4) / m2 ** 2)


def _m6a(diff: np.ndarray) -> float:
    d = diff - diff.mean()
    n = d.size
    s2 = float(np.sum(d ** 2))
    if s2 <= 1e-30:
        return 0.0
    return float(n ** 2 * np.sum(d ** 6) / s2 ** 3)


def _m8a(diff: np.ndarray) -> float:
    d = diff - diff.mean()
    n = d.size
    s2 = float(np.sum(d ** 2))
    if s2 <= 1e-30:
        return 0.0
    return float(n ** 3 * np.sum(d ** 8) / s2 ** 4)


def _slf(gs: GearSignals) -> float:
    """Sideband Level Factor: yan bant genlik toplamı / GMF genlik toplamı."""
    mesh = gs.mesh_amplitudes()
    denom = float(np.sum(mesh))
    total_sb = 0.0
    for h in range(1, gs.mesh_harmonics + 1):
        total_sb += float(np.sum(gs.sideband_amplitudes(h)))
    if denom <= 1e-15:
        return 0.0
    return total_sb / denom


class Na4StarTracker:
    """NA4* takipçisi: payda varyansı yalnızca 'sağlıklı' rejimde güncellenir.

    Standart NA4'te payda, o ana kadarki blokların ortalama residual
    varyansıdır; hasar ilerledikçe payda da büyür ve indeks doygunlaşır.
    NA4* bu paydayı hasar belirtisi görülünce dondurur, böylece indeks
    hasar büyüdükçe artmaya devam eder.
    """

    def __init__(self, freeze_factor: float = 1.5, min_samples: int = 3):
        self.freeze_factor = float(freeze_factor)
        self.min_samples = int(min_samples)
        self._var_sum = 0.0
        self._count = 0
        self._frozen_var: Optional[float] = None

    @property
    def baseline_variance(self) -> float:
        if self._frozen_var is not None:
            return self._frozen_var
        return self._var_sum / self._count if self._count else 0.0

    @property
    def frozen(self) -> bool:
        return self._frozen_var is not None

    def update(self, residual: np.ndarray) -> tuple[float, float]:
        """Residual sinyali ekler; (NA4, NA4*) döndürür."""
        r = np.asarray(residual, dtype=np.float64)
        r = r - r.mean()
        var = float(np.mean(r * r))
        m4 = float(np.mean(r ** 4))

        running = self._var_sum / self._count if self._count else var
        # hasar belirtisi: varyans temel çizginin belirgin üstünde -> paydayı dondur
        if (self._frozen_var is None and self._count >= self.min_samples
                and running > 0 and var > self.freeze_factor * running):
            self._frozen_var = running
        base = self._frozen_var if self._frozen_var is not None else running

        # NA4 paydası her blokta güncellenmeye devam eder (doygunlaşır),
        # NA4* paydası ise dondurulmuş temel çizgide kalır (trend takibi).
        self._var_sum += var
        self._count += 1
        na4_denom = self._var_sum / self._count

        na4 = m4 / (na4_denom ** 2) if na4_denom > 1e-30 else 0.0
        na4_star = m4 / (base ** 2) if base > 1e-30 else 0.0
        return float(na4), float(na4_star)

    def reset(self) -> None:
        self._var_sum = 0.0
        self._count = 0
        self._frozen_var = None


def gear_indicators(
    gs: GearSignals,
    *,
    gear_key: str = "",
    gear_name: str = "",
    shaft_key: str = "",
    channel: str = "",
    sync_ratio: float = 0.0,
    na4_tracker: Optional[Na4StarTracker] = None,
) -> GearIndicators:
    """Ayrıştırılmış sinyal setinden tüm dişli indekslerini hesaplar."""
    stats = basic_stats(gs.tsa)
    mesh_amps = gs.mesh_amplitudes()
    sb1 = gs.sideband_amplitudes(1)

    if na4_tracker is not None:
        na4, na4s = na4_tracker.update(gs.residual)
    else:
        r = gs.residual - gs.residual.mean()
        var = float(np.mean(r * r))
        na4 = float(np.mean(r ** 4) / var ** 2) if var > 1e-30 else 0.0
        na4s = na4

    reg_std = float(np.std(gs.regular))
    diff_std = float(np.std(gs.difference))

    return GearIndicators(
        gear_key=gear_key,
        gear_name=gear_name,
        shaft_key=shaft_key,
        teeth=gs.teeth,
        channel=channel,
        rms=stats.rms,
        peak=stats.peak,
        crest_factor=stats.crest_factor,
        kurtosis=stats.kurtosis,
        fm0=_fm0(gs),
        fm4=_fm4(gs.difference),
        m6a=_m6a(gs.difference),
        m8a=_m8a(gs.difference),
        na4=na4,
        na4_star=na4s,
        slf=_slf(gs),
        sideband_index=float(np.mean(sb1)) if sb1.size else 0.0,
        energy_ratio=(diff_std / reg_std) if reg_std > 1e-15 else 0.0,
        gmf_amplitude=float(mesh_amps[0]) if mesh_amps.size else 0.0,
        gmf_amplitudes=[float(v) for v in mesh_amps],
        shaft_1x=gs.amplitude_at_order(1),
        shaft_2x=gs.amplitude_at_order(2),
        shaft_3x=gs.amplitude_at_order(3),
        tsa_rms=stats.rms,
        tsa_p2p=stats.peak_to_peak,
        sync_ratio=float(sync_ratio),
    )


# --------------------------------------------------------------------------
# Trend takibi (zamanla yükselme kurallarını beslemek için)
# --------------------------------------------------------------------------


@dataclass
class Trend:
    """Bir indeksin son N blok üzerindeki eğilimi."""

    key: str = ""
    n: int = 0
    baseline: float = 0.0        # ilk bloklardan referans
    current: float = 0.0
    slope: float = 0.0           # blok başına değişim
    pct_change: float = 0.0      # temel çizgiye göre % değişim
    rising: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class TrendTracker:
    """Kayan pencerede indeks trendlerini tutar (bellek: pencere kadar)."""

    def __init__(self, window: int = 64, baseline_blocks: int = 8, rise_pct: float = 25.0):
        self.window = int(window)
        self.baseline_blocks = int(baseline_blocks)
        self.rise_pct = float(rise_pct)
        self._hist: Dict[str, Deque[float]] = {}
        self._baseline: Dict[str, List[float]] = {}

    def update(self, key: str, value: float) -> Trend:
        h = self._hist.setdefault(key, deque(maxlen=self.window))
        h.append(float(value))
        b = self._baseline.setdefault(key, [])
        if len(b) < self.baseline_blocks:
            b.append(float(value))
        base = float(np.median(b)) if b else float(value)
        arr = np.fromiter(h, dtype=np.float64)
        slope = 0.0
        if arr.size >= 3:
            t = np.arange(arr.size, dtype=np.float64)
            t -= t.mean()
            denom = float(t @ t)
            if denom > 0:
                slope = float((t @ (arr - arr.mean())) / denom)
        pct = ((arr[-1] - base) / abs(base) * 100.0) if abs(base) > 1e-12 else 0.0
        return Trend(
            key=key,
            n=arr.size,
            baseline=base,
            current=float(arr[-1]),
            slope=slope,
            pct_change=pct,
            rising=(pct > self.rise_pct and slope > 0),
        )

    def history(self, key: str) -> np.ndarray:
        h = self._hist.get(key)
        return np.fromiter(h, dtype=np.float64) if h else np.zeros(0)

    def reset(self) -> None:
        self._hist.clear()
        self._baseline.clear()
