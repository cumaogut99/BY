"""Açısal yeniden örnekleme (Order Tracking / Angular Resampling).

Değişken devirde alınan sabit zaman aralıklı (10 kHz) ivme verisi, krank
açısına göre EŞİT AÇISAL aralıklı sinyale dönüştürülür. Böylece devir
değişse bile dişli kavrama bileşenleri spektrumda sabit "order" konumunda
kalır ve TSA anlamlı olur.

Bellek stratejisi:
  * İşlem tamamen blok yereldir; hiçbir aşamada tüm kayıt boyutunda dizi
    oluşturulmaz.
  * Ham veri memmap'ten yalnızca bloğun kapsadığı aralık kadar okunur.
  * theta(t) ters dönüşümü sabit boyutlu (birkaç bin nokta) ızgarada yapılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import make_interp_spline

from ..io.sources import SignalSource
from ..io.tacho import RpmProfile
from .filters import apply_sos, butter_lowpass_sos, detrend_inplace

__all__ = ["Block", "ResampledBlock", "plan_blocks", "AngularResampler"]


@dataclass(frozen=True)
class Block:
    """Analiz bloğunun zaman/açı sınırları."""

    index: int
    t0: float
    t1: float
    theta0: float          # blok başındaki kümülatif krank turu
    n_revs: float          # blok içindeki krank turu sayısı
    mean_rpm: float
    steady: bool

    @property
    def duration(self) -> float:
        return self.t1 - self.t0


@dataclass
class ResampledBlock:
    """Açısal olarak yeniden örneklenmiş blok sinyali (tek şaft, tek kanal)."""

    signal: np.ndarray          # (n_revs * samples_per_rev,) float64
    samples_per_rev: int
    n_revs: int                 # ilgili ŞAFT turu sayısı
    shaft_key: str
    shaft_ratio: float          # f_rot_shaft / f_rot_crank
    mean_rpm: float             # krank devri (d/dk)
    t0: float
    t1: float
    channel: str

    @property
    def angle(self) -> np.ndarray:
        """Şaft turu cinsinden açı ekseni."""
        return np.arange(self.signal.size, dtype=np.float64) / self.samples_per_rev

    @property
    def shaft_rpm(self) -> float:
        return self.mean_rpm * self.shaft_ratio

    def revolutions(self) -> np.ndarray:
        """(n_revs, samples_per_rev) şeklinde tur matrisi (kopyasız görünüm)."""
        return self.signal.reshape(self.n_revs, self.samples_per_rev)


def plan_blocks(
    profile: RpmProfile,
    duration: float,
    revs_per_block: int,
    overlap: float = 0.0,
    min_rpm: float = 20.0,
    t_start: float = 0.0,
    max_blocks: Optional[int] = None,
    t_end: Optional[float] = None,
) -> List[Block]:
    """Kaydı krank turu cinsinden bloklara böler (tembel plan, veri okunmaz).

    `t_start`/`t_end` ile kaydın yalnızca bir DİLİMİ planlanabilir; kullanıcı
    gezinti grafiğinde bir aralık seçtiğinde blok listesi buna göre kurulur.
    """
    limit = min(duration, profile.t_end)
    t_end = limit if t_end is None else min(float(t_end), limit)
    t_start = max(0.0, float(t_start))
    if t_end <= t_start:
        return []
    theta_start = float(profile.revs_at(t_start))
    theta_end = float(profile.revs_at(t_end))
    total_revs = theta_end - theta_start
    step_revs = revs_per_block * (1.0 - float(overlap))
    if step_revs <= 0 or total_revs < revs_per_block:
        return []
    n_blocks = int(np.floor((total_revs - revs_per_block) / step_revs)) + 1
    if max_blocks is not None:
        n_blocks = min(n_blocks, int(max_blocks))

    # theta -> t ters dönüşümü tek seferde (blok sayısı kadar nokta)
    theta_edges = theta_start + np.arange(n_blocks + 1) * step_revs
    theta_needed = np.concatenate((theta_edges[:n_blocks],
                                   theta_edges[:n_blocks] + revs_per_block))
    # Ters enterpolasyon ızgarası: blok başına ~32 nokta. Hata O(h²) olduğu
    # için bu, saatler süren kayıtlarda bile blok sınırını örnek altı
    # hassasiyette tutar (ölçüm: 10.848 blokta < 0.1 örnek).
    grid = int(min(max(4096, n_blocks * 32), 1 << 22))
    times = profile.time_at_revs(theta_needed, t_start, t_end, grid=grid)
    t0s, t1s = times[:n_blocks], times[n_blocks:]

    blocks: List[Block] = []
    for i in range(n_blocks):
        t0, t1 = float(t0s[i]), float(t1s[i])
        if t1 <= t0 or t1 > t_end + 1e-9:
            continue
        mean_rpm = revs_per_block / (t1 - t0) * 60.0
        if mean_rpm < min_rpm:
            continue
        blocks.append(
            Block(
                index=len(blocks),
                t0=t0,
                t1=t1,
                theta0=float(theta_edges[i]),
                n_revs=float(revs_per_block),
                mean_rpm=mean_rpm,
                steady=profile.is_steady(t0, t1),
            )
        )
    return blocks


class AngularResampler:
    """Blok bazlı açısal yeniden örnekleyici.

    Tek bir örnek, kayıt boyunca yeniden kullanılır; iç tamponlar blok
    boyutuna göre bir kez ayrılır ve tekrar tahsis edilmez.
    """

    def __init__(
        self,
        source: SignalSource,
        profile: RpmProfile,
        samples_per_rev: int = 512,
        kind: str = "cubic",
        antialias: bool = True,
        detrend: bool = True,
        inverse_grid: int = 8192,
    ):
        self.source = source
        self.profile = profile
        self.samples_per_rev = int(samples_per_rev)
        self.kind = kind
        self.antialias = bool(antialias)
        self.detrend = bool(detrend)
        self.inverse_grid = int(inverse_grid)
        self._buf: Optional[np.ndarray] = None      # ham okuma tamponu
        self._work: Optional[np.ndarray] = None     # float64 çalışma tamponu
        self._tbuf: Optional[np.ndarray] = None     # zaman bloğu tamponu (ayrı)
        self._twork: Optional[np.ndarray] = None

    # --- iç tamponlar -------------------------------------------------------
    def _get_buffers(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._buf is None or self._buf.size < n:
            self._buf = np.empty(n, dtype=np.float32)
            self._work = np.empty(n, dtype=np.float64)
        return self._buf, self._work  # type: ignore[return-value]

    def _get_time_buffers(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        # Zaman bloğu tamponu açısal tampondan ayrıdır: çağıran her iki
        # sonucu aynı anda elinde tutabilsin diye (üzerine yazılmaz).
        if self._tbuf is None or self._tbuf.size < n:
            self._tbuf = np.empty(n, dtype=np.float32)
            self._twork = np.empty(n, dtype=np.float64)
        return self._tbuf, self._twork  # type: ignore[return-value]

    # --- ana işlev ----------------------------------------------------------
    def resample(
        self,
        block: Block,
        channel: int | str,
        shaft_key: str = "S1",
        shaft_ratio: float = 1.0,
        samples_per_rev: Optional[int] = None,
    ) -> Optional[ResampledBlock]:
        """Bloğu, verilen şaftın açısına göre eşit açısal aralıklı hale getirir."""
        spr = int(samples_per_rev or self.samples_per_rev)
        fs = self.source.sample_rate

        # blok içindeki tam şaft turu sayısı
        n_shaft_revs = int(np.floor(block.n_revs * shaft_ratio))
        if n_shaft_revs < 1:
            return None

        # --- ham veri penceresi (kenar etkileri için pay bırakılır) ---------
        pad = 32
        i0 = max(0, int(np.floor(block.t0 * fs)) - pad)
        i1 = min(self.source.n_samples, int(np.ceil(block.t1 * fs)) + pad + 1)
        n_raw = i1 - i0
        if n_raw < 16:
            return None
        buf, work = self._get_buffers(n_raw)
        raw = self.source.read_channel(i0, n_raw, channel, out=buf)
        x = work[:n_raw]
        np.copyto(x, raw)                      # float32 -> float64 (yerinde)

        if self.detrend:
            detrend_inplace(x, "linear")

        # --- açısal aliasing'i önleyen alçak geçiren ------------------------
        f_rot_shaft_max = (
            max(self.profile.rpm_range_between(block.t0, block.t1)) / 60.0 * shaft_ratio
        )
        if self.antialias and f_rot_shaft_max > 0:
            cutoff = 0.45 * spr * f_rot_shaft_max
            sos = butter_lowpass_sos(cutoff, fs, order=8)
            if sos is not None:
                x = apply_sos(sos, x)

        # --- eşit açısal ızgara --------------------------------------------
        # şaft açısı phi = (theta - theta0) * ratio  [şaft turu]
        n_out = n_shaft_revs * spr
        phi = np.arange(n_out, dtype=np.float64) / spr
        theta_g = block.theta0 + phi / shaft_ratio

        grid = int(min(max(self.inverse_grid, spr * 4), max(n_raw, 64)))
        # Arama penceresi bilinçli olarak biraz geniş tutulur: blok sınırı
        # planlama aşamasında örnek altı hatayla kestirildiği için, tam sınırda
        # np.interp'in uç değere kırpması engellenir.
        margin = 0.01 * (block.t1 - block.t0)
        t_g = self.profile.time_at_revs(
            theta_g, block.t0 - margin, block.t1 + margin, grid=grid
        )

        # --- zaman -> örnek indeksi (blok yerel) ----------------------------
        pos = t_g * fs - i0
        np.clip(pos, 0.0, n_raw - 1.0, out=pos)

        if self.kind == "cubic" and n_raw >= 8:
            t_idx = np.arange(n_raw, dtype=np.float64)
            spline = make_interp_spline(t_idx, x, k=3)
            y = spline(pos)
        else:
            y = np.interp(pos, np.arange(n_raw, dtype=np.float64), x)

        return ResampledBlock(
            signal=np.ascontiguousarray(y, dtype=np.float64),
            samples_per_rev=spr,
            n_revs=n_shaft_revs,
            shaft_key=shaft_key,
            shaft_ratio=float(shaft_ratio),
            mean_rpm=float(block.mean_rpm),
            t0=block.t0,
            t1=block.t1,
            channel=str(channel),
        )

    def read_time_block(
        self, block: Block, channel: int | str, detrend: bool = True
    ) -> Tuple[np.ndarray, float]:
        """Ham zaman sinyali bloğunu döndürür (kurtogram/zarf için)."""
        fs = self.source.sample_rate
        i0 = max(0, int(np.floor(block.t0 * fs)))
        i1 = min(self.source.n_samples, int(np.ceil(block.t1 * fs)))
        n = i1 - i0
        if n < 16:
            return np.empty(0, dtype=np.float64), fs
        buf, work = self._get_time_buffers(n)
        raw = self.source.read_channel(i0, n, channel, out=buf)
        x = work[:n]
        np.copyto(x, raw)
        if detrend:
            detrend_inplace(x, "linear")
        return x, fs


def resample_array_to_angle(
    x: np.ndarray,
    t_start: float,
    fs: float,
    profile: RpmProfile,
    theta0: float,
    n_revs_crank: float,
    shaft_ratio: float = 1.0,
    samples_per_rev: int = 512,
    kind: str = "linear",
) -> Optional[np.ndarray]:
    """Bellekteki bir zaman dizisini (örn. zarf sinyali) açısal ızgaraya taşır.

    Zarf sinyali yavaş değiştiği için varsayılan lineer enterpolasyon yeterlidir.
    Bellek: çıktı uzunluğu kadar (blok yerel).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 8:
        return None
    n_shaft_revs = int(np.floor(n_revs_crank * shaft_ratio))
    if n_shaft_revs < 1:
        return None
    n_out = n_shaft_revs * int(samples_per_rev)
    phi = np.arange(n_out, dtype=np.float64) / samples_per_rev
    theta_g = theta0 + phi / shaft_ratio
    t_end = t_start + (n - 1) / fs
    margin = 0.01 * (t_end - t_start)
    t_g = profile.time_at_revs(
        theta_g, t_start - margin, t_end + margin, grid=min(max(4096, n_out), n)
    )
    pos = t_g * fs - t_start * fs
    np.clip(pos, 0.0, n - 1.0, out=pos)
    idx = np.arange(n, dtype=np.float64)
    if kind == "cubic" and n >= 8:
        return make_interp_spline(idx, x, k=3)(pos)
    return np.interp(pos, idx, x)
