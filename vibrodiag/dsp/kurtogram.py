"""Fast Kurtogram - Spectral Kurtosis tabanlı optimum bant seçimi.

Amaç: Darbeli (impulsive) hasar bileşenlerinin en net göründüğü frekans
bandını (merkez frekans f_c ve bant genişliği BW) OTOMATİK bulmak.
Bulunan bant, zarf (envelope) analizinde bant geçiren filtre olarak kullanılır.

Yöntem (Antoni'nin STFT tabanlı hızlı kurtogramı):
  * Farklı pencere uzunlukları (Nw) -> farklı bant genişlikleri (BW = fs/Nw).
  * Her Nw için STFT alınır ve her frekans bininde spectral kurtosis:
        SK(f) = E{|X(f)|⁴} / E{|X(f)|²}² − 2
    hesaplanır (kompleks Gauss gürültü için SK = 0).
  * (seviye, frekans) düzleminde SK haritası = KURTOGRAM.
  * Haritanın maksimumu -> (f_c, BW).

Karmaşıklık O(N log N) mertebesindedir ve bellek blok boyutuyla sınırlıdır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal as sps

__all__ = ["KurtogramResult", "fast_kurtogram", "spectral_kurtosis"]


@dataclass
class KurtogramResult:
    """Kurtogram haritası ve seçilen optimum bant."""

    kurtosis_map: np.ndarray      # (n_level, n_freq) ortak ızgaraya taşınmış SK
    freqs: np.ndarray             # (n_freq,) Hz - harita ortak frekans ekseni
    bandwidths: np.ndarray        # (n_level,) Hz
    window_lengths: np.ndarray    # (n_level,) örnek
    level_labels: List[str]
    best_kurtosis: float
    best_center: float            # f_c (Hz)
    best_bandwidth: float         # BW (Hz)
    best_level: int
    band: Tuple[float, float]     # (f_low, f_high) Hz
    fs: float

    def as_table(self) -> List[str]:
        return [
            f"Optimum bant : {self.band[0]:.1f} - {self.band[1]:.1f} Hz",
            f"Merkez (f_c) : {self.best_center:.1f} Hz",
            f"Bant (BW)    : {self.best_bandwidth:.1f} Hz",
            f"Maks. SK     : {self.best_kurtosis:.2f}",
        ]


def spectral_kurtosis(
    x: np.ndarray, fs: float, nperseg: int, noverlap: Optional[int] = None,
    min_segments: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Verilen pencere uzunluğu için (frekans, SK) hesaplar.

    SK kestiriminin varyansı segment sayısıyla (K) ters orantılıdır
    (~4/K). Az segmentle hesaplanan SK, sağlıklı sinyalde bile yüksek
    çıkabilir; bu yüzden K < min_segments olan pencere uzunlukları elenir.
    """
    if noverlap is None:
        noverlap = int(nperseg * 0.75)
    hop = max(1, nperseg - noverlap)
    n_segments = 1 + (x.size - nperseg) // hop if x.size >= nperseg else 0
    if x.size < nperseg * 2 or n_segments < min_segments:
        return np.zeros(0), np.zeros(0)
    f, _, Z = sps.stft(
        x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
        detrend=False, return_onesided=True, boundary=None, padded=False,
    )
    if Z.shape[1] < min_segments:
        return f, np.zeros_like(f)
    p2 = np.mean(np.abs(Z) ** 2, axis=1)
    p4 = np.mean(np.abs(Z) ** 4, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sk = np.where(p2 > 1e-30, p4 / np.maximum(p2 ** 2, 1e-300) - 2.0, 0.0)
    # DC ve Nyquist binleri gerçek değerlidir -> SK ofseti farklıdır, bastır
    sk[0] = 0.0
    if sk.size:
        sk[-1] = 0.0
    return f, np.nan_to_num(sk, nan=0.0, posinf=0.0, neginf=0.0)


def fast_kurtogram(
    x: np.ndarray,
    fs: float,
    max_level: int = 7,
    min_window: int = 8,
    n_grid: int = 512,
    third_octave: bool = True,
    min_bandwidth: float = 0.0,
    min_segments: int = 16,
) -> KurtogramResult:
    """1/3-binary ağaç benzeri pencere seti üzerinde kurtogram hesaplar."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if x.size < 64:
        raise ValueError("Kurtogram için en az 64 örnek gerekli")

    # pencere uzunlukları: 2^k ve (isteğe bağlı) 3·2^(k-1) -> 1/3 ikili ağaç
    windows: List[int] = []
    # K >= min_segments koşulu: %75 örtüşmede hop = nw/4
    max_window = max(min_window, int(x.size / (1.0 + (min_segments - 1) / 4.0)))
    for level in range(max_level + 1):
        nw = min_window * (2 ** level)
        if nw > max_window:
            break
        windows.append(nw)
        if third_octave:
            nw3 = int(round(nw * 1.5))
            if nw3 <= max_window:
                windows.append(nw3)
    windows = sorted(set(windows))
    if not windows:
        windows = [min(64, x.size // 4)]

    fgrid = np.linspace(0.0, fs / 2.0, int(n_grid))
    rows: List[np.ndarray] = []
    bws: List[float] = []
    used: List[int] = []
    labels: List[str] = []
    best = (-np.inf, 0.0, 0.0, 0)     # (sk, fc, bw, level)

    for nw in windows:
        bw = fs / nw
        # zarf analizinin yan bantları taşıyabilmesi için asgari bant genişliği
        if min_bandwidth and bw < min_bandwidth:
            continue
        f, sk = spectral_kurtosis(x, fs, nw, min_segments=min_segments)
        if sk.size == 0:
            continue
        # ortak ızgaraya taşı (görselleştirme için, en yakın komşu)
        idx = np.clip(np.searchsorted(f, fgrid), 0, f.size - 1)
        rows.append(sk[idx])
        bws.append(bw)
        used.append(nw)
        labels.append(f"Nw={nw}  BW={bw:.0f} Hz")
        k = int(np.argmax(sk))
        if sk[k] > best[0]:
            best = (float(sk[k]), float(f[k]), float(bw), len(rows) - 1)

    if not rows:
        # asgari bant genişliği tüm pencereleri elediyse en kısa pencereye düş
        f, sk = spectral_kurtosis(x, fs, windows[0], min_segments=4)
        if sk.size == 0:
            raise ValueError("Kurtogram hesaplanamadı (sinyal çok kısa)")
        idx = np.clip(np.searchsorted(f, fgrid), 0, f.size - 1)
        rows = [sk[idx]]
        bws = [fs / windows[0]]
        used = [windows[0]]
        labels = [f"Nw={windows[0]}  BW={fs / windows[0]:.0f} Hz"]
        k = int(np.argmax(sk))
        best = (float(sk[k]), float(f[k]), fs / windows[0], 0)

    kmap = np.vstack(rows)
    best_sk, fc, bw, level = best
    half = 0.5 * bw
    lo = max(0.0, fc - half)
    hi = min(fs / 2.0, fc + half)
    if hi <= lo:
        lo, hi = 0.0, min(fs / 2.0, max(bw, 1.0))

    return KurtogramResult(
        kurtosis_map=kmap,
        freqs=fgrid,
        bandwidths=np.asarray(bws),
        window_lengths=np.asarray(used),
        level_labels=labels,
        best_kurtosis=best_sk,
        best_center=fc,
        best_bandwidth=bw,
        best_level=level,
        band=(lo, hi),
        fs=float(fs),
    )
