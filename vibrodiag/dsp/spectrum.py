"""Spektrum ve çizim (plot) veri hazırlama yardımcıları.

Büyük veriyi UI'ya taşımamak için min/max seyreltme (decimation) kullanılır:
ekranda gösterilecek nokta sayısı sabittir, ancak tepe değerler (transient
darbeler) korunur - klasik "her N'inci örneği al" yöntemi darbeleri kaybeder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .order_tracking import ResampledBlock

__all__ = ["OrderSpectrum", "order_spectrum", "minmax_decimate", "decimate_xy"]


@dataclass
class OrderSpectrum:
    """Order tanım bölgesinde genlik spektrumu."""

    orders: np.ndarray            # krank order ekseni
    amplitude: np.ndarray
    resolution: float             # order/bin
    max_order: float
    mean_rpm: float
    channel: str = ""
    power_correction: float = 1.0   # pencere ENBW düzeltmesi (güç toplamı için)

    def amplitude_at(self, order: float, tol: float = 0.0) -> float:
        """Verilen order civarındaki tepe genlik (tol yarı pencere)."""
        if self.orders.size == 0:
            return 0.0
        if tol <= 0:
            tol = 1.5 * self.resolution
        m = np.abs(self.orders - order) <= tol
        if not np.any(m):
            return 0.0
        return float(self.amplitude[m].max())

    def band_rms(self, lo: float, hi: float) -> float:
        m = (self.orders >= lo) & (self.orders <= hi)
        if not np.any(m):
            return 0.0
        pc = max(self.power_correction, 1e-12)
        return float(np.sqrt(np.sum(self.amplitude[m] ** 2) / (2.0 * pc)))

    @property
    def total_rms(self) -> float:
        """Parseval ile toplam RMS (DC hariç)."""
        if self.amplitude.size < 2:
            return 0.0
        pc = max(self.power_correction, 1e-12)
        return float(np.sqrt(np.sum(self.amplitude[1:] ** 2) / (2.0 * pc)))


def order_spectrum(
    block: ResampledBlock,
    max_order: Optional[float] = None,
    window: bool = True,
    channel: str = "",
) -> OrderSpectrum:
    """Açısal yeniden örneklenmiş bloktan order spektrumu üretir.

    Blok tam sayıda tur içerdiği için order ekseni, krank devrinin katları
    cinsindendir ve devir değişse bile bileşenler sabit konumda kalır.
    """
    x = block.signal
    n = x.size
    if n < 8:
        return OrderSpectrum(np.zeros(0), np.zeros(0), 0.0, 0.0, block.mean_rpm, channel)
    w = np.hanning(n) if window else np.ones(n)
    cg = w.mean()
    # ENBW düzeltmesi: genlik-doğru spektrumdan güç toplarken sızıntıyı telafi eder
    pcorr = float(np.mean(w ** 2) / max(cg ** 2, 1e-24))
    sp = np.abs(np.fft.rfft(x * w)) * (2.0 / (n * max(cg, 1e-12)))
    # şaft order -> krank order dönüşümü (ratio ile ölçekleme)
    shaft_orders = np.fft.rfftfreq(n, d=1.0 / block.samples_per_rev)
    crank_orders = shaft_orders * block.shaft_ratio
    if max_order is not None:
        keep = crank_orders <= max_order
        crank_orders, sp = crank_orders[keep], sp[keep]
    res = float(block.shaft_ratio / block.n_revs) if block.n_revs else 0.0
    return OrderSpectrum(
        orders=crank_orders,
        amplitude=sp,
        resolution=res,
        max_order=float(crank_orders[-1]) if crank_orders.size else 0.0,
        mean_rpm=block.mean_rpm,
        channel=channel or block.channel,
        power_correction=pcorr,
    )


def minmax_decimate(y: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """(indeks, değer) çifti olarak min/max seyreltme.

    Her kovada min ve max saklanır -> transient tepe değerler kaybolmaz.
    Dönüş uzunluğu ~max_points.
    """
    y = np.asarray(y)
    n = y.size
    if n <= max_points or max_points < 4:
        return np.arange(n), y
    buckets = max(2, max_points // 2)
    per = int(np.ceil(n / buckets))
    usable = (n // per) * per
    head = y[:usable].reshape(-1, per)
    idx_base = np.arange(head.shape[0]) * per
    imin = head.argmin(axis=1)
    imax = head.argmax(axis=1)
    lo_first = imin < imax
    i1 = np.where(lo_first, imin, imax) + idx_base
    i2 = np.where(lo_first, imax, imin) + idx_base
    idx = np.empty(i1.size * 2, dtype=np.int64)
    idx[0::2] = i1
    idx[1::2] = i2
    if usable < n:
        tail = np.arange(usable, n)
        j = tail[[int(np.argmin(y[usable:])), int(np.argmax(y[usable:]))]]
        idx = np.concatenate((idx, np.sort(j)))
    return idx, y[idx]


def decimate_xy(
    x: np.ndarray, y: np.ndarray, max_points: int
) -> Tuple[np.ndarray, np.ndarray]:
    """x-y çiftini min/max yöntemiyle seyreltir."""
    idx, yv = minmax_decimate(y, max_points)
    return np.asarray(x)[idx], yv
