"""Zarf (Envelope) analizi - Hilbert dönüşümü ile demodülasyon.

Kurtogram'ın seçtiği bant üzerinden:
  1. Bant geçiren filtre + Hilbert dönüşümü tek FFT çiftinde yapılır
     (analitik sinyal doğrudan tek yanlı spektrumdan üretilir).
  2. |analitik sinyal| = zarf.
  3. Zarfın spektrumu -> hasar tekrarlama frekansları (f_rot, yan bantlar).

Değişken devirde zarf spektrumunun ORDER ekseninde olması gerekir; bunun
için zarf sinyali krank açısına göre yeniden örneklenir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.fft import next_fast_len, rfft

__all__ = ["EnvelopeResult", "analytic_band_signal", "envelope_spectrum", "envelope_signal"]


@dataclass
class EnvelopeResult:
    """Zarf spektrumu sonucu."""

    freqs: np.ndarray             # Hz veya order (domain alanına göre)
    amplitude: np.ndarray         # tek yanlı genlik spektrumu
    envelope: np.ndarray          # zarf sinyali (DC çıkarılmış)
    band: Tuple[float, float]     # kullanılan bant (Hz)
    domain: str = "hz"            # "hz" | "order"
    fs: float = 0.0

    def peak_at(self, x0: float, tol: float) -> Tuple[float, float]:
        """x0 +/- tol penceresindeki en yüksek tepe (konum, genlik)."""
        m = np.abs(self.freqs - x0) <= tol
        if not np.any(m):
            return x0, 0.0
        idx = np.flatnonzero(m)
        j = idx[int(np.argmax(self.amplitude[idx]))]
        return float(self.freqs[j]), float(self.amplitude[j])


def analytic_band_signal(
    x: np.ndarray, fs: float, band: Tuple[float, float]
) -> np.ndarray:
    """Bant geçiren + Hilbert -> analitik sinyal (tek FFT çifti).

    Frekans tanım bölgesinde bant dışı binler sıfırlanır ve pozitif frekanslar
    2 ile çarpılır; bu, ideal bant geçiren filtre + Hilbert dönüşümüne eşdeğerdir
    ve ayrı filtre tasarımı gerektirmez (faz bozulması yok).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    nfft = next_fast_len(n)
    X = rfft(x, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    Xb = np.zeros_like(X)
    Xb[mask] = X[mask] * 2.0
    if mask[0]:
        Xb[0] = X[0]
    # analitik sinyal: ters kompleks FFT (tek yanlı spektrumdan)
    full = np.zeros(nfft, dtype=complex)
    full[: Xb.size] = Xb
    z = np.fft.ifft(full)[:n]
    return z


def envelope_signal(
    x: np.ndarray, fs: float, band: Tuple[float, float], remove_dc: bool = True
) -> np.ndarray:
    """Bant sınırlı zarf sinyali |analitik|."""
    env = np.abs(analytic_band_signal(x, fs, band))
    if remove_dc:
        env -= env.mean()
    return env


def envelope_spectrum(
    x: np.ndarray,
    fs: float,
    band: Tuple[float, float],
    max_freq: Optional[float] = None,
    window: bool = True,
) -> EnvelopeResult:
    """Zarf spektrumu (Hz ekseninde)."""
    env = envelope_signal(x, fs, band)
    n = env.size
    w = np.hanning(n) if window else np.ones(n)
    cg = w.mean()
    sp = np.abs(rfft(env * w)) * (2.0 / (n * max(cg, 1e-12)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if max_freq is not None:
        keep = freqs <= max_freq
        freqs, sp = freqs[keep], sp[keep]
    return EnvelopeResult(
        freqs=freqs, amplitude=sp, envelope=env, band=band, domain="hz", fs=fs
    )


def envelope_order_spectrum(
    env_angle: np.ndarray,
    samples_per_rev: int,
    band: Tuple[float, float],
    max_order: Optional[float] = None,
    window: bool = True,
) -> EnvelopeResult:
    """Açısal olarak yeniden örneklenmiş zarftan ORDER spektrumu."""
    e = np.asarray(env_angle, dtype=np.float64)
    e = e - e.mean()
    n = e.size
    w = np.hanning(n) if window else np.ones(n)
    cg = w.mean()
    sp = np.abs(rfft(e * w)) * (2.0 / (n * max(cg, 1e-12)))
    orders = np.fft.rfftfreq(n, d=1.0 / samples_per_rev)
    if max_order is not None:
        keep = orders <= max_order
        orders, sp = orders[keep], sp[keep]
    return EnvelopeResult(
        freqs=orders, amplitude=sp, envelope=e, band=band, domain="order",
        fs=float(samples_per_rev),
    )
