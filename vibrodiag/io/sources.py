"""Bellek-eşlemli (memory-mapped) sinyal kaynakları.

5-10 GB'lık kayıtların RAM'e sığmayacağı varsayımıyla tasarlanmıştır:
  * Veri diskte kalır, `np.memmap` ile sayfalanır.
  * `read()` yalnızca istenen bloğu kopyalar; istenirse önceden ayrılmış
    bir tampona (`out=`) yazar -> blok döngüsünde sıfır ek tahsis.
  * Kanal seçimi okuma anında yapılır, tüm kanallar asla gereksiz kopyalanmaz.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SignalSource",
    "InMemorySource",
    "RawBinarySource",
    "NpySource",
    "open_source",
    "SourceMeta",
]


@dataclass(frozen=True)
class SourceMeta:
    """Yan dosya (sidecar) meta verisi."""

    sample_rate: float
    channels: Tuple[str, ...]
    dtype: str
    n_samples: int
    layout: str = "interleaved"      # (N, C) satır-öncelikli
    source_file: str = ""
    units: str = "g"

    def to_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "channels": list(self.channels),
            "dtype": self.dtype,
            "n_samples": self.n_samples,
            "layout": self.layout,
            "source_file": self.source_file,
            "units": self.units,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SourceMeta":
        return cls(
            sample_rate=float(d["sample_rate"]),
            channels=tuple(d["channels"]),
            dtype=str(d["dtype"]),
            n_samples=int(d["n_samples"]),
            layout=str(d.get("layout", "interleaved")),
            source_file=str(d.get("source_file", "")),
            units=str(d.get("units", "g")),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "SourceMeta":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class SignalSource(ABC):
    """Çok kanallı, rastgele erişimli sinyal kaynağı arayüzü."""

    sample_rate: float
    channel_names: Tuple[str, ...]

    @property
    def _rlock(self) -> threading.RLock:
        """Okuma ile sayfa bırakmayı ayıran kilit.

        `release_pages()` eşlemeyi kapatıp yeniden kurar; o sırada bir okuma
        sürüyorsa serbest bırakılmış belleğe erişilir. Okumalar kısa olduğu
        için kilit maliyeti ölçülemez düzeydedir.
        """
        lock = self.__dict__.get("_read_lock")
        if lock is None:
            lock = threading.RLock()
            self.__dict__["_read_lock"] = lock
        return lock

    def release_pages(self) -> None:
        """Eşlenmiş dosya sayfalarını bırakır (varsayılan: gerekmez).

        Uzun bir tarama boyunca memmap'in dokunulan her sayfası sürecin adres
        alanında kalır; sayfalar temiz olduğu için işletim sistemi baskı
        altında geri alır, ama görev yöneticisinde dosya boyutuna yaklaşan bir
        "kullanım" görünür. Eşlemeyi periyodik olarak yenilemek bu birikimi
        sıfırlar ve ölçülen bellek blok sayısından bağımsız kalır.
        """

    # --- temel özellikler ---------------------------------------------------
    @property
    @abstractmethod
    def n_samples(self) -> int:
        ...

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sample_rate

    def channel_index(self, name_or_index: int | str) -> int:
        if isinstance(name_or_index, (int, np.integer)):
            return int(name_or_index)
        return self.channel_names.index(name_or_index)

    # --- veri erişimi -------------------------------------------------------
    @abstractmethod
    def _read_raw(self, start: int, count: int) -> np.ndarray:
        """(count, n_channels) şeklinde ham dilim (mümkünse görünüm)."""

    def read(
        self,
        start: int,
        count: int,
        channels: Optional[Sequence[int | str]] = None,
        out: Optional[np.ndarray] = None,
        dtype: np.dtype | type = np.float32,
    ) -> np.ndarray:
        """[start, start+count) aralığını okur.

        Sınırların dışına taşan istekler kırpılır. `out` verilirse
        (count, n_sel) şeklinde olmalı ve veriye yerinde yazılır.
        """
        n = self.n_samples
        start = int(max(0, min(start, n)))
        count = int(max(0, min(count, n - start)))
        idx = [self.channel_index(c) for c in (channels if channels is not None
                                               else range(self.n_channels))]
        if out is None:
            out = np.empty((count, len(idx)), dtype=dtype)
        elif out.shape[0] < count or out.shape[1] != len(idx):
            raise ValueError(f"out tamponu uyumsuz: {out.shape} beklenen ({count}, {len(idx)})")
        view = out[:count]
        with self._rlock:
            raw = self._read_raw(start, count)
            for j, ci in enumerate(idx):
                # tek adımda dönüşüm + kopya; ara dizi oluşturulmaz
                np.copyto(view[:, j], raw[:, ci], casting="unsafe")
        return view

    def read_channel(
        self,
        start: int,
        count: int,
        channel: int | str,
        out: Optional[np.ndarray] = None,
        dtype: np.dtype | type = np.float32,
    ) -> np.ndarray:
        """Tek kanallı 1B okuma (bellek dostu ana yol)."""
        n = self.n_samples
        start = int(max(0, min(start, n)))
        count = int(max(0, min(count, n - start)))
        ci = self.channel_index(channel)
        if out is None:
            out = np.empty(count, dtype=dtype)
        view = out[:count]
        with self._rlock:
            raw = self._read_raw(start, count)
            np.copyto(view, raw[:, ci], casting="unsafe")
        return view

    def time_to_index(self, t: float) -> int:
        return int(round(t * self.sample_rate))

    def index_to_time(self, i: int) -> float:
        return i / self.sample_rate

    def iter_blocks(
        self, block_size: int, hop: Optional[int] = None, channel: int | str = 0
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """Sabit tamponla akış: her adımda aynı bellek yeniden kullanılır."""
        hop = hop or block_size
        buf = np.empty(block_size, dtype=np.float32)
        start = 0
        while start + block_size <= self.n_samples:
            yield start, self.read_channel(start, block_size, channel, out=buf)
            start += hop

    def close(self) -> None:  # pragma: no cover - alt sınıflar gerektiğinde ezer
        pass

    def __enter__(self) -> "SignalSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class InMemorySource(SignalSource):
    """Küçük veriler / testler / simülasyon için RAM tabanlı kaynak."""

    def __init__(self, data: np.ndarray, sample_rate: float, channel_names: Sequence[str]):
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] != len(channel_names):
            raise ValueError("kanal sayısı ile isim sayısı uyuşmuyor")
        self._data = arr
        self.sample_rate = float(sample_rate)
        self.channel_names = tuple(channel_names)

    @property
    def n_samples(self) -> int:
        return int(self._data.shape[0])

    def _read_raw(self, start: int, count: int) -> np.ndarray:
        return self._data[start:start + count]


class RawBinarySource(SignalSource):
    """Ham ikili (interleaved) dosya üzerinde memmap kaynağı."""

    def __init__(
        self,
        path: Path | str,
        sample_rate: float,
        channel_names: Sequence[str],
        dtype: np.dtype | str = np.float32,
        offset: int = 0,
    ):
        self.path = Path(path)
        self.sample_rate = float(sample_rate)
        self.channel_names = tuple(channel_names)
        self.dtype = np.dtype(dtype)
        self.offset = int(offset)
        nch = len(self.channel_names)
        item = self.dtype.itemsize
        total = self.path.stat().st_size - offset
        n = total // (item * nch)
        if n <= 0:
            raise ValueError(f"Boş veya bozuk veri dosyası: {self.path}")
        self._shape = (int(n), nch)
        self._mm = self._map()

    def _map(self) -> np.memmap:
        return np.memmap(self.path, dtype=self.dtype, mode="r",
                         offset=self.offset, shape=self._shape)

    @property
    def n_samples(self) -> int:
        return int(self._shape[0])

    def _read_raw(self, start: int, count: int) -> np.ndarray:
        return self._mm[start:start + count]

    def release_pages(self) -> None:
        """Eşlemeyi kapatıp yeniden kurar; dokunulmuş sayfalar bırakılır."""
        with self._rlock:
            if self._mm is None:
                return
            self._unmap()
            self._mm = self._map()

    def _unmap(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            base = getattr(mm, "_mmap", None)
            if base is not None:
                base.close()
            self._mm = None  # type: ignore[assignment]

    def close(self) -> None:
        with self._rlock:
            self._unmap()


class NpySource(SignalSource):
    """`.npy` dosyası üzerinde salt-okunur memmap kaynağı."""

    def __init__(self, path: Path | str, sample_rate: float, channel_names: Sequence[str]):
        self.path = Path(path)
        self.sample_rate = float(sample_rate)
        arr = np.load(self.path, mmap_mode="r")
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] != len(channel_names):
            raise ValueError(
                f"Dosyada {arr.shape[1]} kanal var, {len(channel_names)} isim verildi"
            )
        self._mm = arr
        self._n = int(arr.shape[0])
        self.channel_names = tuple(channel_names)
        self.dtype = arr.dtype

    @property
    def n_samples(self) -> int:
        return self._n

    def _read_raw(self, start: int, count: int) -> np.ndarray:
        return self._mm[start:start + count]

    def release_pages(self) -> None:
        with self._rlock:
            if self._mm is None:
                return
            self._mm = None  # type: ignore[assignment]
            arr = np.load(self.path, mmap_mode="r")
            self._mm = arr.reshape(-1, 1) if arr.ndim == 1 else arr

    def close(self) -> None:
        with self._rlock:
            self._mm = None  # type: ignore[assignment]


def open_source(
    path: Path | str,
    sample_rate: Optional[float] = None,
    channel_names: Optional[Sequence[str]] = None,
    dtype: np.dtype | str = np.float32,
) -> SignalSource:
    """Yol uzantısına ve varsa `.meta.json` yan dosyasına göre kaynak açar."""
    path = Path(path)
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta: Optional[SourceMeta] = None
    if meta_path.exists():
        meta = SourceMeta.load(meta_path)
    if meta is not None:
        sample_rate = sample_rate or meta.sample_rate
        channel_names = channel_names or meta.channels
        dtype = meta.dtype
    if sample_rate is None:
        raise ValueError("sample_rate verilmeli (yan dosya bulunamadı)")
    if channel_names is None:
        raise ValueError("channel_names verilmeli (yan dosya bulunamadı)")

    if path.suffix == ".npy":
        return NpySource(path, sample_rate, channel_names)
    if path.suffix in (".bin", ".raw", ".dat", ".f32"):
        return RawBinarySource(path, sample_rate, channel_names, dtype=dtype)
    raise ValueError(
        f"Desteklenmeyen uzantı: {path.suffix}. CSV için önce vibrodiag.io.ingest kullanın."
    )
