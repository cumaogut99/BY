"""Filtre yardımcıları (sayısal olarak kararlı SOS tabanlı)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import signal

__all__ = [
    "butter_lowpass_sos",
    "butter_bandpass_sos",
    "apply_sos",
    "safe_filtfilt",
    "detrend_inplace",
    "fir_bandpass_taps",
]


def butter_lowpass_sos(cutoff_hz: float, fs: float, order: int = 8) -> Optional[np.ndarray]:
    """Alçak geçiren SOS; kesim Nyquist'e çok yakınsa None (filtre gereksiz)."""
    nyq = 0.5 * fs
    wn = cutoff_hz / nyq
    if wn >= 0.99 or wn <= 0:
        return None
    return signal.butter(order, wn, btype="lowpass", output="sos")


def butter_bandpass_sos(
    low_hz: float, high_hz: float, fs: float, order: int = 6
) -> np.ndarray:
    """Bant geçiren SOS. Bant sınırları güvenli aralığa kırpılır."""
    nyq = 0.5 * fs
    low = max(low_hz, 1e-6 * nyq) / nyq
    high = min(high_hz, 0.999 * nyq) / nyq
    if high <= low:
        high = min(low * 1.05 + 1e-4, 0.999)
    if low <= 1e-6:
        return signal.butter(order, high, btype="lowpass", output="sos")
    if high >= 0.999:
        return signal.butter(order, low, btype="highpass", output="sos")
    return signal.butter(order, [low, high], btype="bandpass", output="sos")


def apply_sos(sos: Optional[np.ndarray], x: np.ndarray, zero_phase: bool = True) -> np.ndarray:
    """SOS uygula (sıfır faz için filtfilt); kısa sinyallerde otomatik düşer."""
    if sos is None:
        return x
    n_edge = 3 * (sos.shape[0] * 2)
    if zero_phase and x.size > 3 * n_edge:
        return signal.sosfiltfilt(sos, x)
    return signal.sosfilt(sos, x)


def safe_filtfilt(sos: Optional[np.ndarray], x: np.ndarray) -> np.ndarray:
    return apply_sos(sos, x, zero_phase=True)


def detrend_inplace(x: np.ndarray, kind: str = "mean") -> np.ndarray:
    """DC/lineer trend giderme - yerinde, ek tahsis yok."""
    if kind == "mean":
        x -= x.mean()
        return x
    if kind == "linear":
        n = x.size
        t = np.arange(n, dtype=x.dtype)
        t -= t.mean()
        denom = float(t @ t)
        if denom > 0:
            x -= x.mean() + (float(t @ x) / denom) * t
        else:
            x -= x.mean()
        return x
    return x


def fir_bandpass_taps(
    low_hz: float, high_hz: float, fs: float, numtaps: int = 257
) -> np.ndarray:
    """Lineer fazlı FIR bant geçiren katsayıları (kurtogram bant filtresi)."""
    nyq = 0.5 * fs
    low = max(low_hz, 1e-3) / nyq
    high = min(high_hz, 0.999 * nyq) / nyq
    if numtaps % 2 == 0:
        numtaps += 1
    if low <= 1e-3:
        return signal.firwin(numtaps, high, window="hann")
    if high >= 0.999:
        return signal.firwin(numtaps, low, window="hann", pass_zero=False)
    return signal.firwin(numtaps, [low, high], window="hann", pass_zero=False)
