"""Blok özetleri: analiz sonuçlarının bellekte kalan KÜÇÜK parçası.

Neden
-----
Bir `BlockResult` çizime hazır diziler taşır (dalga formu, order spektrumu,
kurtogram, zarf, TSA...). Bunların hepsini blok sayısı kadar biriktirmek uzun
kayıtlarda yüzlerce MB demektir; eski çözüm son N sonucu tutan bir halka
tamponu idi ve kullanıcı geriye gidince "blok artık bellekte değil" durumu
oluşuyordu.

Bu modül tersini yapar: TÜM blokların yalnızca SKALER indeksleri saklanır
(trend eğrisi ve CSV dışa aktarımı için gereken her şey), ağır diziler ise
imleç bir bloğa götürüldüğünde YENİDEN hesaplanır. Böylece hiçbir blok
"bellekte değil" olmaz ve bellek tüketimi blok başına ~birkaç yüz bayta iner.

Depo sütunludur (columnar): her indeks adı için tek bir NumPy dizisi büyür.
Sonradan ortaya çıkan sütunlar NaN ile geriye doldurulur.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

__all__ = ["BlockSummaryStore", "BASE_COLUMNS"]

# Zaman/indis sütunları çift duyarlık ister (uzun kayıtlarda saniye çözünürlüğü);
# indeks sütunları için float32 yeterlidir.
BASE_COLUMNS = ("block", "t0", "t1", "rpm", "health_score", "severity", "steady")
_F64 = frozenset(("block", "t0", "t1"))


class BlockSummaryStore:
    """Blok başına skaler indeksleri sütunlu tutan, büyüyen depo."""

    def __init__(self, capacity: int = 1024):
        self._n = 0
        self._cap = max(16, int(capacity))
        self._cols: Dict[str, np.ndarray] = {}
        for name in BASE_COLUMNS:
            self._cols[name] = self._new_column(name)

    # --- iç yardımcılar ---
    def _new_column(self, name: str) -> np.ndarray:
        dtype = np.float64 if name in _F64 else np.float32
        arr = np.empty(self._cap, dtype=dtype)
        arr[:self._n] = np.nan          # geç gelen sütun geriye NaN ile dolar
        return arr

    def _grow(self) -> None:
        self._cap *= 2
        for name, arr in self._cols.items():
            bigger = np.empty(self._cap, dtype=arr.dtype)
            bigger[:self._n] = arr[:self._n]
            self._cols[name] = bigger

    # --- yazma ---
    def append(self, result) -> None:
        """Bir `BlockResult`'tan yalnızca skalerleri alır (dizileri tutmaz)."""
        row = result.indicator_row()
        row["steady"] = 1.0 if result.block.steady else 0.0
        row["t1"] = float(result.block.t1)
        self.append_row(row)

    def append_row(self, row: Dict[str, float]) -> None:
        if self._n >= self._cap:
            self._grow()
        i = self._n
        for name, value in row.items():
            arr = self._cols.get(name)
            if arr is None:
                arr = self._new_column(name)
                self._cols[name] = arr
            arr[i] = value
        for name, arr in self._cols.items():
            if name not in row:
                arr[i] = np.nan
        self._n = i + 1

    def clear(self) -> None:
        self._n = 0
        self._cols = {name: self._new_column(name) for name in BASE_COLUMNS}

    # --- okuma ---
    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    @property
    def columns(self) -> List[str]:
        return sorted(self._cols)

    def column(self, name: str) -> Optional[np.ndarray]:
        """Dolu kısmın GÖRÜNÜMÜ (kopya değil); sütun yoksa None."""
        arr = self._cols.get(name)
        return None if arr is None else arr[:self._n]

    def has(self, name: str) -> bool:
        return name in self._cols

    def gear_keys(self) -> List[str]:
        """Sütun adlarından türetilen dişli anahtarları (`Z1.fm4` -> `Z1`)."""
        keys = {n.split(".", 1)[0] for n in self._cols if "." in n}
        return sorted(keys)

    def last(self, name: str) -> float:
        arr = self.column(name)
        if arr is None or arr.size == 0:
            return float("nan")
        return float(arr[-1])

    def block_indices(self) -> np.ndarray:
        arr = self.column("block")
        return np.zeros(0, dtype=np.int64) if arr is None else arr.astype(np.int64)

    def rows(self, columns: Optional[Sequence[str]] = None) -> Iterator[Dict[str, float]]:
        """CSV dışa aktarımı için satır satır üretir (tek seferde dizi kopyalanmaz)."""
        names = list(columns) if columns is not None else self.columns
        cols = [(n, self._cols[n]) for n in names if n in self._cols]
        for i in range(self._n):
            yield {n: float(a[i]) for n, a in cols}

    def nbytes(self) -> int:
        """Ayrılmış toplam bayt (kapasite dahil, dolu satır sayısı değil)."""
        return sum(a.nbytes for a in self._cols.values())

    @property
    def bytes_per_block(self) -> int:
        """Bir bloğun depoya maliyeti: sütun başına tek bir sayı."""
        return sum(a.dtype.itemsize for a in self._cols.values())

    @property
    def capacity(self) -> int:
        return self._cap
