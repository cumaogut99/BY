"""Devir (RPM) profili ve açısal konum entegrasyonu.

Devir verisi ivmeölçere göre çok düşük örnekleme hızındadır (motor devir
sensörü / piston hareketi). Order tracking için gereken şey krank milinin
kümülatif açısal konumudur:

    theta(t) = integral_0^t  rpm(tau)/60  d(tau)      [tur cinsinden]

Bu integral küçük tacho dizisi üzerinde bir kez trapez ile alınır, ardından
PCHIP (monoton koruyan) enterpolasyon ile herhangi bir zamana taşınır.
Böylece 10 kHz'lik dev dizide hiçbir zaman N boyutlu bir açı dizisi
oluşturmak gerekmez -> bellek O(tacho örnek sayısı).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

__all__ = ["RpmProfile", "constant_rpm_profile", "load_rpm_csv", "rpm_from_tacho_pulses"]


@dataclass
class RpmProfile:
    """Zamana bağlı krank devri ve kümülatif açı (tur) modeli."""

    time: np.ndarray          # (M,) saniye, monoton artan
    rpm: np.ndarray           # (M,) devir/dakika

    def __post_init__(self) -> None:
        t = np.asarray(self.time, dtype=np.float64).ravel()
        r = np.asarray(self.rpm, dtype=np.float64).ravel()
        if t.size != r.size:
            raise ValueError("time ve rpm uzunlukları eşit olmalı")
        if t.size < 2:
            raise ValueError("En az 2 devir örneği gerekli")
        order = np.argsort(t, kind="stable")
        t, r = t[order], r[order]
        keep = np.concatenate(([True], np.diff(t) > 0))
        self.time, self.rpm = t[keep], r[keep]
        if np.any(self.rpm < 0):
            raise ValueError("Negatif devir desteklenmiyor")
        # kümülatif tur sayısı (trapez integrali)
        f = self.rpm / 60.0                      # tur/saniye
        dt = np.diff(self.time)
        inc = 0.5 * (f[:-1] + f[1:]) * dt
        self._revs = np.concatenate(([0.0], np.cumsum(inc)))
        # theta(t): monoton koruyan enterpolasyon
        self._theta = PchipInterpolator(self.time, self._revs, extrapolate=True)
        self._rpm_interp = PchipInterpolator(self.time, self.rpm, extrapolate=True)

    # --- temel özellikler ---------------------------------------------------
    @property
    def t_start(self) -> float:
        return float(self.time[0])

    @property
    def t_end(self) -> float:
        return float(self.time[-1])

    @property
    def total_revs(self) -> float:
        return float(self._revs[-1])

    @property
    def mean_rpm(self) -> float:
        return float(np.mean(self.rpm))

    # --- sorgular -----------------------------------------------------------
    def rpm_at(self, t: np.ndarray | float) -> np.ndarray:
        """Verilen zamanlardaki devir (d/dk)."""
        return np.clip(self._rpm_interp(np.asarray(t, dtype=np.float64)), 0.0, None)

    def revs_at(self, t: np.ndarray | float) -> np.ndarray:
        """Verilen zamanlardaki kümülatif krank turu (theta)."""
        return np.asarray(self._theta(np.asarray(t, dtype=np.float64)), dtype=np.float64)

    def time_at_revs(self, revs: np.ndarray, t_lo: float, t_hi: float,
                     grid: int = 4096) -> np.ndarray:
        """theta -> t ters dönüşümü (verilen zaman penceresi içinde).

        Pencere içinde ince bir zaman ızgarasında theta hesaplanır ve
        `np.interp` ile ters çevrilir. Bellek O(grid).
        """
        tg = np.linspace(t_lo, t_hi, int(grid))
        th = self.revs_at(tg)
        # monotonluğu garanti et (sabit devir platolarında düz kısımlar olabilir)
        th = np.maximum.accumulate(th)
        return np.interp(np.asarray(revs, dtype=np.float64), th, tg)

    def mean_rpm_between(self, t0: float, t1: float) -> float:
        """[t0, t1] aralığındaki ortalama devir (açı farkından, gürültüsüz)."""
        if t1 <= t0:
            return float(self.rpm_at(t0))
        dtheta = float(self.revs_at(t1) - self.revs_at(t0))
        return dtheta / (t1 - t0) * 60.0

    def rpm_range_between(self, t0: float, t1: float, n: int = 32) -> Tuple[float, float]:
        tg = np.linspace(t0, t1, n)
        r = self.rpm_at(tg)
        return float(np.min(r)), float(np.max(r))

    def is_steady(self, t0: float, t1: float, tol: float = 0.05) -> bool:
        """Blok içinde devir kararlı mı? (±%tol)"""
        lo, hi = self.rpm_range_between(t0, t1)
        mean = 0.5 * (lo + hi)
        return mean > 0 and (hi - lo) / mean <= tol

    def clip_to(self, t0: float, t1: float) -> "RpmProfile":
        m = (self.time >= t0) & (self.time <= t1)
        if m.sum() < 2:
            tg = np.linspace(t0, t1, 8)
            return RpmProfile(tg, self.rpm_at(tg))
        return RpmProfile(self.time[m], self.rpm[m])

    def decimated(self, max_points: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
        """UI çizimi için seyreltilmiş (zaman, rpm)."""
        n = self.time.size
        if n <= max_points:
            return self.time, self.rpm
        step = int(np.ceil(n / max_points))
        return self.time[::step], self.rpm[::step]


def constant_rpm_profile(rpm: float, duration: float, t0: float = 0.0) -> RpmProfile:
    """Sabit devir profili (test/simülasyon)."""
    return RpmProfile(np.array([t0, t0 + duration]), np.array([rpm, rpm]))


def load_rpm_csv(
    path: Path | str,
    time_col: int = 0,
    rpm_col: int = 1,
    skip_header: Optional[int] = None,
    delimiter: Optional[str] = None,
) -> RpmProfile:
    """Devir CSV dosyasını okur (küçük dosya, tamamı belleğe alınır)."""
    path = Path(path)
    rows = []
    import re as _re
    split = _re.compile(r"[,;\t ]+")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            toks = [t for t in split.split(line.strip()) if t]
            if not toks:
                continue
            try:
                rows.append((float(toks[time_col]), float(toks[rpm_col])))
            except (ValueError, IndexError):
                continue  # başlık / bozuk satır
    if len(rows) < 2:
        raise ValueError(f"{path}: geçerli devir satırı bulunamadı")
    arr = np.asarray(rows, dtype=np.float64)
    return RpmProfile(arr[:, 0], arr[:, 1])


def rpm_from_tacho_pulses(pulse_times: np.ndarray, pulses_per_rev: int = 1) -> RpmProfile:
    """Tacho darbe zamanlarından devir profili türetir."""
    t = np.asarray(pulse_times, dtype=np.float64).ravel()
    if t.size < 3:
        raise ValueError("En az 3 darbe gerekli")
    dt = np.diff(t)
    rpm = 60.0 / (dt * pulses_per_rev)
    tc = 0.5 * (t[:-1] + t[1:])
    return RpmProfile(tc, rpm)
