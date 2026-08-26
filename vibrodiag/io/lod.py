"""Zaman alanı LOD piramidi (`.tlod`): tüm kaydın sabit bellekle görüntülenmesi.

Sorun
-----
5-10 GB'lık bir kayıtta "kaydın tamamını göster" isteği, ham veriyi RAM'e
almadan karşılanamaz. Ekranda yalnızca birkaç bin piksel sütunu olmasına
rağmen her sütun için milyonlarca örneğin min/max'ı gerekir.

Çözüm
-----
Ham veri İLK YÜKLENDİĞİNDE bir kez taranır ve yanına çok katmanlı bir
min/max piramidi (`<veri>.tlod`) yazılır:

    katman 0 : her 256 örnek -> (min, max)      ~ ham verinin %3'ü
    katman 1 : katman 0'ın her 4 kovası -> (min, max)
    ...
    en üst   : tüm kayıt birkaç bin kovada

Görüntüleme anında istenen zaman aralığı için YETERLİ çözünürlükteki en
kaba katman seçilir ve yalnızca o katmanın ilgili DİLİMİ okunur. Piramit
memmap ile açılır; dolayısıyla RAM tüketimi ekrana çizilen nokta sayısı
kadardır (birkaç on KB), dosya boyutundan bağımsızdır.

Piramit ham veriden türetilebilir bir önbellektir: silinirse yeniden
üretilir, sürüm/kaynak damgası tutmazsa yok sayılır.

Dosya biçimi
------------
    [0:8]    sihirli sayı  b"VDTLOD\\x01\\x00"
    [8:12]   uint32  başlık uzunluğu (little-endian)
    [12:..]  JSON başlık (utf-8)
    [4096:]  katman verileri, arka arkaya:
             her katman float32, şekil (n_kova, n_kanal, 2); [...,0]=min, [...,1]=max
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .sources import SignalSource

__all__ = [
    "LodLevel",
    "LodPyramid",
    "EnvelopeProvider",
    "build_lod",
    "ensure_lod",
    "lod_path_for",
]

ProgressCb = Optional[Callable[[float, str], None]]

MAGIC = b"VDTLOD\x01\x00"
FORMAT_VERSION = 1
HEADER_BLOCK = 4096          # katman verisi bu ofsetten sonra başlar (sayfa dostu)

BASE_FACTOR = 256            # katman 0: kaç ham örnek bir kovaya düşer
LEVEL_RATIO = 4              # her katman bir öncekinin bu katı kadar kabalaşır
MIN_TOP_BUCKETS = 2048       # en üst katman bu kova sayısının altına inmez
MAX_LEVELS = 16

# Piramit üretiminde bir seferde işlenen kova sayısı. Ham okuma bloğu
# BASE_FACTOR * BUILD_BUCKETS örnektir; 3 kanallı float32 veride ~12 MB.
BUILD_BUCKETS = 4096

# Piramit yokken doğrudan ham veriden zarf çıkarırken kullanılan okuma bloğu.
DIRECT_CHUNK = 1 << 20


def _n_buckets(n: int, factor: int) -> int:
    return int((n + factor - 1) // factor) if n > 0 else 0


def plan_levels(n_samples: int, n_channels: int) -> List["LodLevel"]:
    """Katman tablosunu (okuma yapmadan) hesaplar."""
    levels: List[LodLevel] = []
    offset = HEADER_BLOCK
    factor = BASE_FACTOR
    while len(levels) < MAX_LEVELS:
        nb = _n_buckets(n_samples, factor)
        if nb == 0:
            break
        nbytes = nb * n_channels * 2 * 4
        levels.append(LodLevel(factor=factor, n_buckets=nb, offset=offset, nbytes=nbytes))
        if nb <= MIN_TOP_BUCKETS:
            break
        factor *= LEVEL_RATIO
        offset += nbytes
    return levels


@dataclass(frozen=True)
class LodLevel:
    """Tek bir piramit katmanının yerleşimi."""

    factor: int          # kova başına ham örnek
    n_buckets: int
    offset: int          # dosya içindeki bayt ofseti
    nbytes: int

    def to_dict(self) -> dict:
        return {"factor": self.factor, "n_buckets": self.n_buckets,
                "offset": self.offset, "nbytes": self.nbytes}

    @classmethod
    def from_dict(cls, d: dict) -> "LodLevel":
        return cls(factor=int(d["factor"]), n_buckets=int(d["n_buckets"]),
                   offset=int(d["offset"]), nbytes=int(d["nbytes"]))


def _source_stamp(source: SignalSource) -> dict:
    """Piramidin ait olduğu ham veriyi tanımlayan damga."""
    path = getattr(source, "path", None)
    stamp = {
        "n_samples": int(source.n_samples),
        "n_channels": int(source.n_channels),
        "channels": list(source.channel_names),
        "sample_rate": float(source.sample_rate),
        "size": 0,
        "mtime_ns": 0,
    }
    if path is not None:
        try:
            st = Path(path).stat()
            stamp["size"] = int(st.st_size)
            stamp["mtime_ns"] = int(st.st_mtime_ns)
        except OSError:
            pass
    return stamp


def lod_path_for(source: SignalSource, cache_dir: Optional[Path | str] = None) -> Optional[Path]:
    """Kaynağın piramit dosyası için yol.

    Öncelik ham verinin yanıdır (aynı dizinde `<veri>.tlod`); dizin yazılabilir
    değilse önbellek dizinine kaynak yoluna göre türetilmiş bir ad kullanılır.
    """
    path = getattr(source, "path", None)
    if path is None:
        return None
    path = Path(path)
    side = path.with_suffix(path.suffix + ".tlod")
    if side.exists() or os.access(path.parent, os.W_OK):
        return side
    if cache_dir is None:
        return None                      # ne yanına ne önbelleğe yazılabilir
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"{path.stem}-{digest}.tlod"


# --------------------------------------------------------------------- üretim
def build_lod(
    source: SignalSource,
    out_path: Path | str,
    progress: ProgressCb = None,
) -> "LodPyramid":
    """Ham kaynağı bir kez tarayıp min/max piramidini diske yazar.

    Bellek tüketimi sabittir: her adımda yalnızca `BASE_FACTOR * BUILD_BUCKETS`
    örnek okunur ve piramide memmap üzerinden yazılır.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(source.n_samples)
    nch = int(source.n_channels)
    if n <= 0 or nch <= 0:
        raise ValueError("Boş kaynak için piramit üretilemez")

    levels = plan_levels(n, nch)
    if not levels:
        raise ValueError("Piramit katmanı planlanamadı")

    header = {
        "version": FORMAT_VERSION,
        "source": _source_stamp(source),
        "base_factor": BASE_FACTOR,
        "level_ratio": LEVEL_RATIO,
        "levels": [lv.to_dict() for lv in levels],
    }
    blob = json.dumps(header).encode("utf-8")
    if len(blob) + 12 > HEADER_BLOCK:
        raise ValueError("LOD başlığı çok büyük")

    total_bytes = levels[-1].offset + levels[-1].nbytes
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(blob)))
        fh.write(blob)
        fh.write(b"\x00" * (HEADER_BLOCK - 12 - len(blob)))
        fh.truncate(total_bytes)

    try:
        _fill_levels(source, tmp, levels, n, nch, progress)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    out_path.unlink(missing_ok=True)
    tmp.replace(out_path)
    if progress is not None:
        progress(1.0, "Zaman ekseni piramidi hazır")
    return LodPyramid(out_path)


def _iter_raw_chunks(source: SignalSource, n: int, nch: int, step: int):
    """Ham veriyi (start, blok) çiftleri hâlinde verir; tampon yeniden kullanılır.

    Piramit üretimi dosyanın TAMAMINA dokunan tek işlemdir. memmap üzerinden
    okunursa dosyanın her sayfası sürecin adres alanına girer ve görev
    yöneticisinde gigabaytlarca "kullanım" görünür (sayfalar temiz olduğu için
    baskı altında geri alınır, ama kullanıcıyı yanıltır). Bu yüzden ham ikili
    kaynaklarda DÜZ DOSYA OKUMA kullanılır: sayfalar işletim sisteminin ortak
    önbelleğinde kalır, sürecin özel belleği tampon kadardır.
    """
    path = getattr(source, "path", None)
    dtype = getattr(source, "dtype", None)
    offset = getattr(source, "offset", None)
    if path is not None and dtype is not None and offset is not None:
        item = np.dtype(dtype).itemsize
        buf = np.empty((step, nch), dtype=dtype)
        raw = memoryview(buf.reshape(-1)).cast("B")
        with open(path, "rb", buffering=0) as fh:
            fh.seek(int(offset))
            start = 0
            while start < n:
                count = min(step, n - start)
                need = count * nch * item
                got = fh.readinto(raw[:need])
                if not got:
                    break
                count = got // (nch * item)
                if count <= 0:
                    break
                yield start, buf[:count]
                start += count
        return
    # bellek içi / .npy kaynaklar: normal okuma yolu
    buf = np.empty((step, nch), dtype=np.float32)
    start = 0
    while start < n:
        count = min(step, n - start)
        yield start, source.read(start, count, out=buf[:count])
        start += count


def _open_level(path: Path, level: LodLevel, nch: int, mode: str) -> np.memmap:
    return np.memmap(path, dtype=np.float32, mode=mode, offset=level.offset,
                     shape=(level.n_buckets, nch, 2))


def _fill_levels(
    source: SignalSource,
    path: Path,
    levels: Sequence[LodLevel],
    n: int,
    nch: int,
    progress: ProgressCb,
) -> None:
    base = levels[0]
    factor = base.factor
    step = factor * BUILD_BUCKETS
    mm = _open_level(path, base, nch, "r+")
    try:
        for start, chunk in _iter_raw_chunks(source, n, nch, step):
            count = int(chunk.shape[0])
            b0 = start // factor
            full = count // factor
            if full:
                # (kova, factor, kanal) -> kanal başına min/max
                view = chunk[:full * factor].reshape(full, factor, nch)
                mm[b0:b0 + full, :, 0] = view.min(axis=1)
                mm[b0:b0 + full, :, 1] = view.max(axis=1)
            rest = count - full * factor
            if rest and b0 + full < base.n_buckets:
                tail = chunk[full * factor:count]
                mm[b0 + full, :, 0] = tail.min(axis=0)
                mm[b0 + full, :, 1] = tail.max(axis=0)
            if progress is not None:
                done = start + count
                progress(0.85 * done / n, f"Zaman ekseni piramidi: %{100 * done // n}")
        mm.flush()
    finally:
        _close_memmap(mm)

    # Üst katmanlar ham veriye DÖNMEDEN bir alt katmandan indirgenir.
    for i in range(1, len(levels)):
        lower, upper = levels[i - 1], levels[i]
        group = upper.factor // lower.factor
        src = _open_level(path, lower, nch, "r")
        dst = _open_level(path, upper, nch, "r+")
        try:
            done = 0
            while done < upper.n_buckets:
                take = min(BUILD_BUCKETS, upper.n_buckets - done)
                lo = done * group
                hi = min(lo + take * group, lower.n_buckets)
                block = np.asarray(src[lo:hi])
                full = (hi - lo) // group
                if full:
                    v = block[:full * group].reshape(full, group, nch, 2)
                    dst[done:done + full, :, 0] = v[..., 0].min(axis=1)
                    dst[done:done + full, :, 1] = v[..., 1].max(axis=1)
                rest = (hi - lo) - full * group
                if rest:
                    tail = block[full * group:]
                    dst[done + full, :, 0] = tail[..., 0].min(axis=0)
                    dst[done + full, :, 1] = tail[..., 1].max(axis=0)
                done += take
            dst.flush()
        finally:
            _close_memmap(src)
            _close_memmap(dst)
        if progress is not None:
            frac = 0.85 + 0.15 * i / max(1, len(levels) - 1)
            progress(frac, "Zaman ekseni piramidi: üst katmanlar")


def _close_memmap(mm: Optional[np.memmap]) -> None:
    if mm is None:
        return
    base = getattr(mm, "_mmap", None)
    if base is not None:
        base.close()


# ---------------------------------------------------------------------- okuma
class LodPyramid:
    """Yazılmış bir `.tlod` dosyasını salt-okunur açar ve zarf dilimleri verir."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            magic = fh.read(8)
            if magic != MAGIC:
                raise ValueError(f"Geçersiz LOD dosyası: {self.path}")
            (hlen,) = struct.unpack("<I", fh.read(4))
            header = json.loads(fh.read(hlen).decode("utf-8"))
        if int(header.get("version", 0)) != FORMAT_VERSION:
            raise ValueError("LOD sürümü uyumsuz")
        self.header = header
        self.stamp = dict(header["source"])
        self.levels = [LodLevel.from_dict(d) for d in header["levels"]]
        self.n_samples = int(self.stamp["n_samples"])
        self.n_channels = int(self.stamp["n_channels"])
        self.sample_rate = float(self.stamp["sample_rate"])
        self.channel_names: Tuple[str, ...] = tuple(self.stamp["channels"])
        self._maps: dict[int, np.memmap] = {}

    # --- yaşam döngüsü ---
    def close(self) -> None:
        for mm in self._maps.values():
            _close_memmap(mm)
        self._maps.clear()

    def __enter__(self) -> "LodPyramid":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- yardımcılar ---
    def matches(self, source: SignalSource) -> bool:
        """Piramit bu kaynağa mı ait (boyut/zaman damgası dahil)?"""
        want = _source_stamp(source)
        have = self.stamp
        for key in ("n_samples", "n_channels", "size", "mtime_ns"):
            if int(have.get(key, -1)) != int(want[key]):
                return False
        return list(have.get("channels", ())) == list(want["channels"])

    def _level_map(self, index: int) -> np.memmap:
        mm = self._maps.get(index)
        if mm is None:
            lv = self.levels[index]
            mm = np.memmap(self.path, dtype=np.float32, mode="r", offset=lv.offset,
                           shape=(lv.n_buckets, self.n_channels, 2))
            self._maps[index] = mm
        return mm

    def pick_level(self, span_samples: int, max_points: int) -> Optional[int]:
        """İstenen aralık için en KABA yeterli katman; hiçbiri yetmezse None.

        None dönmesi "bu kadar yakınlaşmada piramit çok kaba, ham veriyi oku"
        demektir; bu durumda okunacak ham örnek sayısı zaten küçüktür.
        """
        span = max(1, int(span_samples))
        pts = max(2, int(max_points))
        best: Optional[int] = None
        for i, lv in enumerate(self.levels):
            if span // lv.factor >= pts:
                best = i
            else:
                break
        return best

    def read_envelope(
        self, channel: int, start: int, stop: int, max_points: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """[start, stop) ham örnek aralığının (t, ymin, ymax) zarfı.

        Piramit bu aralık için yeterli çözünürlükte değilse None döner.
        """
        start = int(max(0, min(start, self.n_samples)))
        stop = int(max(start, min(stop, self.n_samples)))
        if stop <= start:
            return None
        li = self.pick_level(stop - start, max_points)
        if li is None:
            return None
        lv = self.levels[li]
        b0 = start // lv.factor
        b1 = min(lv.n_buckets, (stop + lv.factor - 1) // lv.factor)
        if b1 <= b0:
            return None
        block = np.asarray(self._level_map(li)[b0:b1, int(channel), :], dtype=np.float32)
        lo, hi = block[:, 0].copy(), block[:, 1].copy()
        idx = np.arange(b0, b1, dtype=np.float64)
        if lo.size > max_points:
            idx, lo, hi = _reduce_pairs(idx, lo, hi, max_points)
        t = (idx * lv.factor + lv.factor * 0.5) / self.sample_rate
        return t, lo, hi


def _reduce_pairs(
    x: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_points: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min/max çiftlerini RAM içinde daha da seyreltir (tepe kaybı olmadan)."""
    n = lo.size
    group = int(np.ceil(n / max(2, max_points)))
    if group <= 1:
        return x, lo, hi
    full = n // group
    out_x = x[:full * group].reshape(full, group).mean(axis=1)
    out_lo = lo[:full * group].reshape(full, group).min(axis=1)
    out_hi = hi[:full * group].reshape(full, group).max(axis=1)
    if full * group < n:
        out_x = np.append(out_x, x[full * group:].mean())
        out_lo = np.append(out_lo, lo[full * group:].min())
        out_hi = np.append(out_hi, hi[full * group:].max())
    return out_x, out_lo, out_hi


def ensure_lod(
    source: SignalSource,
    cache_dir: Optional[Path | str] = None,
    progress: ProgressCb = None,
    build: bool = True,
) -> Optional[LodPyramid]:
    """Kaynağa ait güncel piramidi açar; yoksa (ve `build`) üretir.

    Diske yazılamayan durumlarda (salt-okunur dizin, bellek içi kaynak) None
    döner - çağıran taraf ham veriden okumaya düşer.
    """
    path = lod_path_for(source, cache_dir)
    if path is None:
        return None
    if path.exists():
        try:
            pyramid = LodPyramid(path)
            if pyramid.matches(source):
                if progress is not None:
                    progress(1.0, "Zaman ekseni piramidi önbellekten")
                return pyramid
            pyramid.close()
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass                                  # bozuk/eski piramit -> yeniden üret
    if not build:
        return None
    try:
        return build_lod(source, path, progress=progress)
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ sağlayıcı
class EnvelopeProvider:
    """Gezinti grafiğinin veri kaynağı: piramit varsa ondan, yoksa ham veriden.

    Her iki yolda da RAM tüketimi ekrana çizilecek nokta sayısı kadardır;
    ham yola düşüldüğünde bile veri parça parça okunup indirgenir.
    """

    def __init__(self, source: SignalSource, lod: Optional[LodPyramid] = None):
        self.source = source
        self.lod = lod

    @property
    def duration(self) -> float:
        return self.source.duration

    def read(
        self, t0: float, t1: float, channel: int | str, max_points: int = 2000
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """[t0, t1] saniye aralığı için (t, ymin, ymax)."""
        fs = self.source.sample_rate
        n = self.source.n_samples
        start = int(max(0, min(n, round(t0 * fs))))
        stop = int(max(start, min(n, round(t1 * fs))))
        if stop <= start:
            empty = np.zeros(0)
            return empty, empty, empty
        ci = self.source.channel_index(channel)
        if self.lod is not None:
            got = self.lod.read_envelope(ci, start, stop, max_points)
            if got is not None:
                return got
        return self._read_direct(start, stop, ci, max_points)

    def _read_direct(
        self, start: int, stop: int, ci: int, max_points: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ham veriden sabit bellekle zarf: parça parça oku, kovaya indirge."""
        span = stop - start
        buckets = max(2, int(max_points))
        per = max(1, int(np.ceil(span / buckets)))
        buckets = int(np.ceil(span / per))
        lo = np.empty(buckets, dtype=np.float32)
        hi = np.empty(buckets, dtype=np.float32)
        step = max(per, (DIRECT_CHUNK // per) * per)
        buf = np.empty(step, dtype=np.float32)
        pos, b = start, 0
        while pos < stop and b < buckets:
            count = min(step, stop - pos)
            x = self.source.read_channel(pos, count, ci, out=buf[:count])
            full = count // per
            if full:
                v = x[:full * per].reshape(full, per)
                lo[b:b + full] = v.min(axis=1)
                hi[b:b + full] = v.max(axis=1)
                b += full
            rest = count - full * per
            if rest and b < buckets:
                lo[b] = x[full * per:count].min()
                hi[b] = x[full * per:count].max()
                b += 1
            pos += count
        lo, hi = lo[:b], hi[:b]
        t = (start + (np.arange(b, dtype=np.float64) + 0.5) * per) / self.source.sample_rate
        return t, lo, hi

    def close(self) -> None:
        if self.lod is not None:
            self.lod.close()
            self.lod = None
