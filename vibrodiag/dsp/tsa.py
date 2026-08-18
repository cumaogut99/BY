"""Time Synchronous Averaging (TSA) - Zaman/Açı Senkron Ortalama.

Açısal olarak yeniden örneklenmiş sinyal, ilgili şaftın tam turlarına
bölünüp ortalanır. Bu işlem:
  * şaftla senkron olmayan bileşenleri (diğer şaftlar, rulman, gürültü) bastırır,
  * o şaft üzerindeki dişliye ait imzayı yalıtır  -> HANGİ DİŞLİ sorusunun
    cevabı büyük ölçüde buradan gelir.

Bellek: O(samples_per_rev). Tur matrisi girdinin kopyasız görünümüdür.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .order_tracking import ResampledBlock

__all__ = ["TsaResult", "compute_tsa", "TsaAccumulator"]


@dataclass
class TsaResult:
    """Tek şaft için TSA sonucu."""

    tsa: np.ndarray               # (samples_per_rev,) ortalama tur
    samples_per_rev: int
    n_revs: int
    shaft_key: str
    shaft_ratio: float
    mean_rpm: float               # krank devri
    channel: str
    rev_variance: float = 0.0     # turlar arası ortalama varyans (NA4* için)
    residual_std: float = 0.0     # tur-içi ortalamadan sapmaların std'si
    sync_ratio: float = 0.0       # senkron enerji / toplam enerji (0..1)

    @property
    def angle(self) -> np.ndarray:
        return np.arange(self.samples_per_rev, dtype=np.float64) / self.samples_per_rev

    @property
    def shaft_rpm(self) -> float:
        return self.mean_rpm * self.shaft_ratio


def compute_tsa(block: ResampledBlock, window_revs: Optional[int] = None) -> TsaResult:
    """Yeniden örneklenmiş bloktan TSA hesaplar."""
    revs = block.revolutions()                     # (n_revs, spr) görünüm
    if window_revs is not None and 0 < window_revs < revs.shape[0]:
        revs = revs[:window_revs]
    n_revs = int(revs.shape[0])
    tsa = revs.mean(axis=0)

    # turlar arası değişkenlik: senkron olmayan enerjinin ölçüsü
    diff_energy = float(np.mean((revs - tsa) ** 2))
    total_energy = float(np.mean(revs ** 2))
    sync_energy = float(np.mean(tsa ** 2))
    sync_ratio = sync_energy / total_energy if total_energy > 0 else 0.0

    return TsaResult(
        tsa=np.ascontiguousarray(tsa),
        samples_per_rev=int(block.samples_per_rev),
        n_revs=n_revs,
        shaft_key=block.shaft_key,
        shaft_ratio=block.shaft_ratio,
        mean_rpm=block.mean_rpm,
        channel=block.channel,
        rev_variance=diff_energy,
        residual_std=float(np.sqrt(diff_energy)),
        sync_ratio=float(np.clip(sync_ratio, 0.0, 1.0)),
    )


class TsaAccumulator:
    """Bloklar arası artımlı (streaming) TSA birikimi.

    Uzun kayıtlarda gürültü bastırmayı artırmak için birden çok bloğun
    turları tek bir ortalamada toplanabilir. Bellek O(samples_per_rev),
    blok sayısından bağımsız.
    """

    def __init__(self, samples_per_rev: int):
        self.samples_per_rev = int(samples_per_rev)
        self._sum = np.zeros(self.samples_per_rev, dtype=np.float64)
        self._sq_sum = np.zeros(self.samples_per_rev, dtype=np.float64)
        self.count = 0

    def add_block(self, block: ResampledBlock) -> None:
        if block.samples_per_rev != self.samples_per_rev:
            raise ValueError("samples_per_rev uyumsuz")
        revs = block.revolutions()
        self._sum += revs.sum(axis=0)
        self._sq_sum += (revs ** 2).sum(axis=0)
        self.count += int(revs.shape[0])

    def add_revolutions(self, revs: np.ndarray) -> None:
        if revs.ndim != 2 or revs.shape[1] != self.samples_per_rev:
            raise ValueError("(n_revs, samples_per_rev) bekleniyor")
        self._sum += revs.sum(axis=0)
        self._sq_sum += (revs ** 2).sum(axis=0)
        self.count += int(revs.shape[0])

    @property
    def mean(self) -> np.ndarray:
        if self.count == 0:
            return self._sum
        return self._sum / self.count

    @property
    def variance(self) -> np.ndarray:
        if self.count < 2:
            return np.zeros_like(self._sum)
        m = self.mean
        return np.maximum(self._sq_sum / self.count - m ** 2, 0.0)

    def reset(self) -> None:
        self._sum[:] = 0.0
        self._sq_sum[:] = 0.0
        self.count = 0

    def to_result(
        self, shaft_key: str, shaft_ratio: float, mean_rpm: float, channel: str
    ) -> TsaResult:
        var = float(np.mean(self.variance))
        tsa = self.mean
        sync = float(np.mean(tsa ** 2))
        total = sync + var
        return TsaResult(
            tsa=np.ascontiguousarray(tsa),
            samples_per_rev=self.samples_per_rev,
            n_revs=self.count,
            shaft_key=shaft_key,
            shaft_ratio=shaft_ratio,
            mean_rpm=mean_rpm,
            channel=channel,
            rev_variance=var,
            residual_std=float(np.sqrt(var)),
            sync_ratio=float(sync / total) if total > 0 else 0.0,
        )
