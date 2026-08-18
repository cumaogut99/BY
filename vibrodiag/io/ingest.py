"""Büyük dosyaların akış (streaming) ile bellek-eşlemli formata dönüştürülmesi.

CSV/metin dosyaları rastgele erişime uygun değildir ve 5-10 GB'lık kayıtlarda
tamamen belleğe alınamaz. Bu modül dosyayı parça parça (chunk) okuyup
`float32` ham ikili dosyaya yazar ve yanına `.meta.json` bırakır.
Bellek tüketimi sabittir (chunk boyutu kadar), dosya boyutundan bağımsızdır.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .sources import RawBinarySource, SignalSource, SourceMeta

ProgressCb = Optional[Callable[[float, str], None]]

_NUM_SPLIT = re.compile(r"[,;\t ]+")


def _looks_numeric(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


@dataclass
class TextFormat:
    """Metin dosyasından otomatik tespit edilen yapı."""

    n_cols: int
    delimiter: str
    header: List[str] = field(default_factory=list)
    time_column: Optional[int] = None      # tespit edilen zaman kolonu (varsa)
    index_column: Optional[int] = None     # tespit edilen sıra no kolonu (varsa)
    sample_rate: Optional[float] = None    # zaman kolonundan türetilen Fs [Hz]
    preview: Optional[np.ndarray] = None   # ilk satırlar (kolon eşleme için)

    @property
    def data_columns(self) -> List[int]:
        """Titreşim kanalı olduğu varsayılan kolonlar (zaman/sıra hariç)."""
        skip = {c for c in (self.time_column, self.index_column) if c is not None}
        return [c for c in range(self.n_cols) if c not in skip]

    def column_label(self, index: int) -> str:
        if index < len(self.header):
            return f"{index}: {self.header[index]}"
        return f"{index}: kolon {index}"

    def describe(self) -> str:
        parts = [f"{self.n_cols} kolon", f"ayırıcı '{self.delimiter}'"]
        if self.time_column is not None:
            parts.append(f"zaman kolonu #{self.time_column}")
        if self.index_column is not None:
            parts.append(f"sıra no kolonu #{self.index_column}")
        if self.sample_rate:
            parts.append(f"Fs ≈ {self.sample_rate:.1f} Hz")
        return ", ".join(parts)


def sniff_text_file(path: Path | str, max_lines: int = 50,
                    n_preview: int = 400) -> TextFormat:
    """Kolon sayısı, ayırıcı, başlık ve varsa zaman kolonunu tespit eder.

    Gerçek ölçüm dosyaları çoğunlukla ilk kolonda zaman damgası (veya sıra
    numarası) taşır. Bu kolon otomatik tanınır; böylece 4 kolonlu bir CSV
    3 eksenli veriye sorunsuz eşlenir ve zaman kolonundan gerçek örnekleme
    frekansı doğrulanabilir.
    """
    path = Path(path)
    header: List[str] = []
    header_line = ""
    ncols = 0
    delim = ","
    rows: List[List[float]] = []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            stripped = line.strip()
            if not stripped:
                continue
            tokens = [t for t in _NUM_SPLIT.split(stripped) if t]
            numeric = bool(tokens) and all(_looks_numeric(t) for t in tokens)
            if not numeric:
                if not rows and i <= max_lines:
                    header_line = stripped
                continue
            if ncols == 0:
                ncols = len(tokens)
                for cand in (",", ";", "\t"):
                    if cand in stripped:
                        delim = cand
                        break
                else:
                    delim = " "
            if len(tokens) == ncols:
                rows.append([float(t) for t in tokens])
            if len(rows) >= n_preview:
                break

    if ncols == 0:
        raise ValueError(f"{path}: sayısal veri satırı bulunamadı")

    # başlık, veri satırlarından öğrenilen ayırıcıyla bölünür; böylece
    # "Time [s]" gibi boşluk içeren kolon adları parçalanmaz
    if header_line:
        raw = header_line.split(delim) if delim != " " else header_line.split()
        header = [h.strip().strip('"').strip("'") for h in raw]

    preview = np.asarray(rows, dtype=np.float64) if rows else None
    time_col, index_col, fs = _detect_time_column(preview)
    return TextFormat(
        n_cols=ncols, delimiter=delim, header=header, time_column=time_col,
        index_column=index_col, sample_rate=fs, preview=preview,
    )


def _detect_time_column(
    preview: Optional[np.ndarray],
) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """İlk kolonun zaman damgası mı, sıra numarası mı olduğunu belirler.

    Ölçüt: kesin artan, adımları neredeyse sabit ve titreşim verisi gibi
    sıfır etrafında salınmıyor. Adım tam olarak 1 ve değerler tam sayıysa
    bu bir SIRA NUMARASIDIR (örnekleme frekansı türetilemez).
    """
    if preview is None or preview.shape[0] < 8 or preview.shape[1] < 2:
        return None, None, None
    col = preview[:, 0]
    d = np.diff(col)
    if not np.all(d > 0):
        return None, None, None
    if np.std(d) > 0.05 * abs(np.mean(d)):      # adımlar sabit değil
        return None, None, None
    step = float(np.mean(d))
    is_index = abs(step - round(step)) < 1e-9 and np.allclose(col, np.round(col))
    if is_index:
        return None, 0, None
    fs = 1.0 / step if step > 0 else None
    return 0, None, fs


def text_to_binary(
    src_path: Path | str,
    out_path: Path | str,
    sample_rate: float,
    channel_names: Optional[Sequence[str]] = None,
    usecols: Optional[Sequence[int]] = None,
    skip_header: Optional[int] = None,
    chunk_bytes: int = 32 << 20,
    units: str = "g",
    progress: ProgressCb = None,
) -> RawBinarySource:
    """CSV/TXT -> float32 ham ikili + meta. Sabit bellek kullanır.

    usecols: kullanılacak kolon indeksleri (örn. zaman kolonu atlanacaksa).
    """
    src_path, out_path = Path(src_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = sniff_text_file(src_path)
    header, ncols = fmt.header, fmt.n_cols

    if usecols is not None:
        cols = list(usecols)
    elif channel_names is not None and len(channel_names) == len(fmt.data_columns):
        # zaman / sıra no kolonu otomatik atlanır
        cols = list(fmt.data_columns)
    elif channel_names is not None and len(channel_names) == ncols:
        cols = list(range(ncols))
    else:
        cols = list(fmt.data_columns)

    if channel_names is None:
        if header and len(header) >= max(cols) + 1:
            channel_names = [header[c] for c in cols]
        else:
            channel_names = [f"CH{c}" for c in cols]
    channel_names = tuple(channel_names)
    if len(channel_names) != len(cols):
        raise ValueError(
            f"{src_path.name}: {ncols} kolon bulundu "
            f"(veri kolonları: {fmt.data_columns}), ancak {len(channel_names)} kanal "
            f"adı verildi. usecols ile kolonları açıkça seçin."
        )

    total_bytes = src_path.stat().st_size
    n_written = 0
    read_bytes = 0
    take = np.asarray(cols, dtype=np.intp)

    with open(src_path, "r", encoding="utf-8", errors="replace") as fh, \
            open(out_path, "wb") as out:
        leftover = ""
        first_chunk = True
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            read_bytes += len(chunk)
            chunk = leftover + chunk
            cut = chunk.rfind("\n")
            if cut < 0:
                leftover = chunk
                continue
            body, leftover = chunk[:cut], chunk[cut + 1:]
            n_written += _flush_text_block(
                body, take, ncols, out, drop_header=first_chunk and skip_header != 0
            )
            first_chunk = False
            if progress is not None and total_bytes:
                progress(min(1.0, read_bytes / total_bytes), f"{src_path.name} okunuyor")
        if leftover.strip():
            n_written += _flush_text_block(leftover, take, ncols, out, drop_header=False)

    if fmt.sample_rate and sample_rate > 0:
        drift = abs(fmt.sample_rate - sample_rate) / sample_rate
        if drift > 0.02 and progress is not None:
            progress(1.0, f"UYARI: dosyadaki zaman kolonu Fs ≈ {fmt.sample_rate:.1f} Hz "
                          f"gösteriyor, ayarlanan {sample_rate:.1f} Hz")

    meta = SourceMeta(
        sample_rate=float(sample_rate),
        channels=channel_names,
        dtype="float32",
        n_samples=n_written,
        source_file=str(src_path),
        units=units,
    )
    meta.save(out_path.with_suffix(out_path.suffix + ".meta.json"))
    if progress is not None:
        progress(1.0, f"{n_written} örnek yazıldı")
    return RawBinarySource(out_path, sample_rate, channel_names, dtype=np.float32)


def _flush_text_block(
    text: str, take: np.ndarray, ncols: int, out: io.BufferedWriter, drop_header: bool
) -> int:
    """Metin bloğunu sayısallaştırıp diske yazar; yazılan satır sayısını döndürür."""
    if drop_header:
        first_nl = text.find("\n")
        head = text[:first_nl if first_nl >= 0 else len(text)]
        tokens = [t for t in _NUM_SPLIT.split(head.strip()) if t]
        if tokens and not all(_looks_numeric(t) for t in tokens):
            text = text[first_nl + 1:] if first_nl >= 0 else ""
    if not text.strip():
        return 0
    normalized = text.replace(",", " ").replace(";", " ").replace("\t", " ")
    flat = np.array(normalized.split(), dtype=np.float32)
    nrows = flat.size // ncols
    if nrows == 0:
        return 0
    block = flat[: nrows * ncols].reshape(nrows, ncols)
    block[:, take].astype(np.float32, copy=False).tofile(out)
    return int(nrows)


def array_to_binary(
    data: np.ndarray,
    out_path: Path | str,
    sample_rate: float,
    channel_names: Sequence[str],
    units: str = "g",
    chunk_rows: int = 1 << 20,
) -> RawBinarySource:
    """Bellekteki (veya memmap) diziyi ham ikili + meta olarak diske yazar."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = data if data.ndim == 2 else data[:, None]
    with open(out_path, "wb") as out:
        for start in range(0, arr.shape[0], chunk_rows):
            arr[start:start + chunk_rows].astype(np.float32, copy=False).tofile(out)
    SourceMeta(
        sample_rate=float(sample_rate),
        channels=tuple(channel_names),
        dtype="float32",
        n_samples=int(arr.shape[0]),
        units=units,
    ).save(out_path.with_suffix(out_path.suffix + ".meta.json"))
    return RawBinarySource(out_path, sample_rate, channel_names, dtype=np.float32)


def cached_binary_path(src_path: Path | str, cache_dir: Path | str,
                       usecols: Optional[Sequence[int]] = None) -> Path:
    """Kaynak dosya için önbellek yolu (aynı dosya iki kez dönüştürülmez).

    Kolon seçimi de anahtara girer: farklı kolon eşlemesi farklı önbellek
    dosyası üretir, böylece eski dönüşüm yanlışlıkla yeniden kullanılmaz.
    """
    src_path = Path(src_path)
    cache_dir = Path(cache_dir)
    stat = src_path.stat()
    tag = f"{src_path.stem}_{stat.st_size}_{int(stat.st_mtime)}"
    if usecols is not None:
        tag += "_c" + "-".join(str(c) for c in usecols)
    return cache_dir / f"{tag}.f32"


def ensure_binary(
    src_path: Path | str,
    cache_dir: Path | str,
    sample_rate: float,
    channel_names: Optional[Sequence[str]] = None,
    usecols: Optional[Sequence[int]] = None,
    progress: ProgressCb = None,
) -> SignalSource:
    """Metin dosyasını (gerekirse) önbelleğe dönüştürüp kaynak döndürür."""
    src_path = Path(src_path)
    if src_path.suffix.lower() in (".npy", ".bin", ".raw", ".f32"):
        from .sources import open_source
        return open_source(src_path, sample_rate, channel_names)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cached_binary_path(src_path, cache_dir, usecols)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    if out.exists() and meta_path.exists():
        meta = SourceMeta.load(meta_path)
        if progress is not None:
            progress(1.0, "Önbellekten yüklendi")
        return RawBinarySource(out, meta.sample_rate, meta.channels, dtype=meta.dtype)
    return text_to_binary(
        src_path, out, sample_rate, channel_names, usecols=usecols, progress=progress
    )
