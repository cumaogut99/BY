"""TSA sinyalinin ayrıştırılması (Regular / Difference / Residual).

Tanımlar (şartnameye göre):
  * Regular  : f_rot harmonikleri + GMF harmonikleri.
  * Difference: TSA - Regular  (yani şaft ve kavrama harmonikleri çıkarılmış).
  * Residual : Difference - GMF çevresindeki f_rot aralıklı yan bantlar.

Literatürdeki (Zakrajsek/Decker) adlandırmada bu iki sinyalin isimleri yer
değiştirir: oradaki "residual" burada "difference"a, oradaki "difference"
burada "residual"a karşılık gelir. İndeks formülleri korunmuştur:
FM4/M6A/M8A "difference", NA4* "residual" üzerinden hesaplanır.

Kritik nokta: TSA tam bir şaft turunu kapsadığı için rFFT binleri tam olarak
şaft order'larına denk gelir. Kavrama frekansı, o şaft üzerindeki dişlinin
diş sayısı (Z) kadar bin'e düşer -> maskeleme tamdır, sızıntı yoktur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

__all__ = ["GearSignals", "decompose_tsa", "band_amplitude", "harmonic_amplitudes"]


@dataclass
class GearSignals:
    """Bir dişli için ayrıştırılmış sinyal seti (hepsi tek tur uzunluğunda)."""

    tsa: np.ndarray
    regular: np.ndarray
    difference: np.ndarray
    residual: np.ndarray
    spectrum: np.ndarray            # TSA genlik spektrumu (tek yönlü, birim genlik)
    orders: np.ndarray              # şaft order ekseni (0,1,2,...)
    teeth: int
    samples_per_rev: int
    mesh_harmonics: int
    sideband_count: int

    @property
    def mesh_bins(self) -> np.ndarray:
        return np.arange(1, self.mesh_harmonics + 1) * self.teeth

    def amplitude_at_order(self, order: float) -> float:
        """Verilen şaft order'ındaki genlik (en yakın bin)."""
        idx = int(round(order))
        if 0 <= idx < self.spectrum.size:
            return float(self.spectrum[idx])
        return 0.0

    def mesh_amplitudes(self) -> np.ndarray:
        bins = self.mesh_bins
        bins = bins[bins < self.spectrum.size]
        return self.spectrum[bins] if bins.size else np.zeros(0)

    def sideband_amplitudes(self, harmonic: int = 1) -> np.ndarray:
        """h. kavrama harmoniği çevresindeki ± yan bant genlikleri."""
        center = harmonic * self.teeth
        k = np.arange(1, self.sideband_count + 1)
        idx = np.concatenate((center - k, center + k))
        idx = idx[(idx > 0) & (idx < self.spectrum.size)]
        return self.spectrum[idx] if idx.size else np.zeros(0)


def _amplitude_spectrum(x: np.ndarray) -> np.ndarray:
    """Tek yönlü genlik spektrumu (senkron sinyal -> pencere gerekmez)."""
    n = x.size
    sp = np.fft.rfft(x)
    amp = np.abs(sp) * (2.0 / n)
    amp[0] *= 0.5
    if n % 2 == 0:
        amp[-1] *= 0.5
    return amp


def decompose_tsa(
    tsa: np.ndarray,
    teeth: int,
    mesh_harmonics: int = 3,
    shaft_harmonics: int = 6,
    sideband_count: int = 3,
) -> GearSignals:
    """TSA sinyalini regular/difference/residual bileşenlerine ayırır."""
    x = np.asarray(tsa, dtype=np.float64)
    n = x.size
    spec = np.fft.rfft(x)
    n_bins = spec.size

    def _mask_from(bins: Iterable[int]) -> np.ndarray:
        m = np.zeros(n_bins, dtype=bool)
        for b in bins:
            if 0 < b < n_bins:
                m[b] = True
        return m

    shaft_bins = [h for h in range(1, shaft_harmonics + 1)]
    mesh_bins: List[int] = []
    for h in range(1, mesh_harmonics + 1):
        mesh_bins.append(h * teeth)
    regular_mask = _mask_from(shaft_bins + mesh_bins)

    sideband_bins: List[int] = []
    for h in range(1, mesh_harmonics + 1):
        c = h * teeth
        for k in range(1, sideband_count + 1):
            sideband_bins.extend((c - k, c + k))
    sideband_mask = _mask_from(sideband_bins)

    reg_spec = np.where(regular_mask, spec, 0.0)
    regular = np.fft.irfft(reg_spec, n=n)

    diff_spec = np.where(regular_mask, 0.0, spec)
    difference = np.fft.irfft(diff_spec, n=n)

    res_spec = np.where(regular_mask | sideband_mask, 0.0, spec)
    residual = np.fft.irfft(res_spec, n=n)

    amp = np.abs(spec) * (2.0 / n)
    amp[0] *= 0.5
    if n % 2 == 0:
        amp[-1] *= 0.5

    return GearSignals(
        tsa=x,
        regular=regular,
        difference=difference,
        residual=residual,
        spectrum=amp,
        orders=np.arange(n_bins, dtype=np.float64),
        teeth=int(teeth),
        samples_per_rev=int(n),
        mesh_harmonics=int(mesh_harmonics),
        sideband_count=int(sideband_count),
    )


def harmonic_amplitudes(spectrum: np.ndarray, base_bin: int, count: int) -> np.ndarray:
    """base_bin'in harmoniklerindeki genlikler."""
    bins = np.arange(1, count + 1) * int(base_bin)
    bins = bins[bins < spectrum.size]
    return spectrum[bins] if bins.size else np.zeros(0)


def band_amplitude(spectrum: np.ndarray, center_bin: int, half_width: int = 0) -> float:
    """Bir bin (veya dar bant) çevresindeki tepe genlik."""
    lo = max(0, center_bin - half_width)
    hi = min(spectrum.size, center_bin + half_width + 1)
    if hi <= lo:
        return 0.0
    return float(spectrum[lo:hi].max())
