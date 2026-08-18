"""Bilinen kinematik order'larda en küçük kareler (LS) harmonik kestirimi.

Neden gerekli?
  Order spektrumunda bir bileşenin genliğini "en yakın bin"den okumak iki
  hataya açıktır:
    1. Şaft order'ları birbirine yakındır (1.000 / 0.935 / 0.592). Blok
       çözünürlüğü 1/32 order iken, güçlü bir 1x bileşenin pencere sızıntısı
       komşu şaftın order'ında sahte genlik üretir -> YANLIŞ balanssızlık teşhisi.
    2. Tam sayı olmayan order'lar bin merkezine düşmez; genlik sistematik
       olarak eksik okunur (scalloping loss).

  Çözüm: order'lar kinematikten TAM olarak bilindiği için, tüm bileşenler
  ORTAK bir en küçük kareler probleminde birlikte uydurulur. Bu, bileşenler
  arası çakışmayı (non-orthogonality) doğrudan hesaba katar ve sızıntıdan
  bağımsız genlik verir.

Aynı makine, TSA sinyalinden DİĞER şaftlara ait artıkları temizlemek için de
kullanılır (bunlar tam sayı olmayan order'lardadır ve bin maskesiyle
temizlenemez; temizlenmezse difference sinyalinde sahte darbe üretirler).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["HarmonicFit", "fit_orders", "remove_orders", "design_matrix"]


@dataclass
class HarmonicFit:
    """Uydurma sonucu."""

    orders: np.ndarray            # istenen order'lar
    amplitude: np.ndarray         # tepe genlik (sıfırdan tepeye)
    phase: np.ndarray             # radyan
    residual_rms: float           # uydurulamayan kısmın RMS'i
    model_rms: float

    def amplitude_of(self, order: float, tol: float = 1e-9) -> float:
        idx = np.flatnonzero(np.abs(self.orders - order) <= tol)
        return float(self.amplitude[idx[0]]) if idx.size else 0.0

    def as_dict(self) -> Dict[float, float]:
        return {float(o): float(a) for o, a in zip(self.orders, self.amplitude)}


def design_matrix(n: int, orders: Sequence[float], samples_per_rev: int) -> np.ndarray:
    """(n, 2K) tasarım matrisi: her order için [cos, sin]."""
    rev = np.arange(n, dtype=np.float64) / float(samples_per_rev)
    o = np.asarray(orders, dtype=np.float64).reshape(1, -1)
    ang = 2.0 * np.pi * rev.reshape(-1, 1) * o
    A = np.empty((n, 2 * o.size), dtype=np.float64)
    A[:, 0::2] = np.cos(ang)
    A[:, 1::2] = np.sin(ang)
    return A


def fit_orders(
    x: np.ndarray,
    orders: Sequence[float],
    samples_per_rev: int,
    include_dc: bool = True,
    rcond: Optional[float] = None,
) -> HarmonicFit:
    """Verilen order'larda genlik/fazı ortak en küçük karelerle kestirir."""
    x = np.asarray(x, dtype=np.float64)
    o = np.asarray(list(orders), dtype=np.float64)
    n = x.size
    if n < 8 or o.size == 0:
        return HarmonicFit(o, np.zeros(o.size), np.zeros(o.size),
                           float(np.std(x)) if n else 0.0, 0.0)
    A = design_matrix(n, o, samples_per_rev)
    if include_dc:
        A = np.hstack((A, np.ones((n, 1))))
    coef, *_ = np.linalg.lstsq(A, x, rcond=rcond)
    c = coef[0:2 * o.size:2]
    s = coef[1:2 * o.size:2]
    amp = np.hypot(c, s)
    phase = np.arctan2(-s, c)
    model = A @ coef
    return HarmonicFit(
        orders=o,
        amplitude=amp,
        phase=phase,
        residual_rms=float(np.sqrt(np.mean((x - model) ** 2))),
        model_rms=float(np.sqrt(np.mean(model ** 2))),
    )


def remove_orders(
    x: np.ndarray,
    orders: Sequence[float],
    samples_per_rev: int,
    include_dc: bool = False,
    protect_orders: Sequence[float] = (),
) -> np.ndarray:
    """Verilen order'lardaki bileşenleri sinyalden çıkarır (LS ile).

    `protect_orders` verilirse bu bileşenler de uydurmaya DAHİL EDİLİR ama
    çıkarılmaz. Sonlu pencerede iki order tam dik olmadığı için, korunacak
    bileşenler modele alınmazsa çıkarılan bileşen onların bir kısmını da
    soğurur (çapraz konuşma). Birlikte uydurmak bu yanlılığı ortadan kaldırır.
    """
    x = np.asarray(x, dtype=np.float64)
    o = np.asarray(list(orders), dtype=np.float64)
    if x.size < 8 or o.size == 0:
        return x.copy()
    prot = np.asarray([p for p in protect_orders
                       if not np.any(np.isclose(p, o))], dtype=np.float64)
    all_orders = np.concatenate((o, prot)) if prot.size else o
    A = design_matrix(x.size, all_orders, samples_per_rev)
    if include_dc:
        A = np.hstack((A, np.ones((x.size, 1))))
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    n_remove = 2 * o.size
    return x - A[:, :n_remove] @ coef[:n_remove]


def interfering_orders(
    shaft_ratios: Dict[str, float],
    target_shaft: str,
    harmonics: int = 3,
    integer_tol: float = 0.03,
) -> Tuple[float, ...]:
    """Hedef şaftın TSA çerçevesinde DİĞER şaftların order'ları.

    Tam sayıya çok yakın olanlar zaten bin maskesiyle temizlendiği için
    listeden çıkarılır (aksi halde LS matrisi tekilleşir).
    """
    r_t = shaft_ratios[target_shaft]
    out = []
    for key, r in shaft_ratios.items():
        if key == target_shaft or r_t <= 0:
            continue
        for h in range(1, harmonics + 1):
            o = h * r / r_t
            if abs(o - round(o)) < integer_tol:
                continue
            out.append(float(o))
    return tuple(sorted(set(out)))
