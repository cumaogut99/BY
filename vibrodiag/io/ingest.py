"""Büyük dosyaların akış (streaming) ile bellek-eşlemli formata dönüştürülmesi.

CSV/metin dosyaları rastgele erişime uygun değildir ve 5-10 GB'lık kayıtlarda
tamamen belleğe alınamaz. Bu modül dosyayı parça parça (chunk) okuyup
`float32` ham ikili dosyaya yazar ve yanına `.meta.json` bırakır.
Bellek tüketimi sabittir (chunk boyutu kadar), dosya boyutundan bağımsızdır.
"""

from __future__ import annotations

import io
import re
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


def sniff_text_file(path: Path | str, max_lines: int = 20) -> Tuple[List[str], int, str]:
    """Başlık satırlarını, kolon sayısını ve ayırıcıyı tespit eder."""
    path = Path(path)
    header: List[str] = []
    ncols = 0
    delim = ","
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            tokens = [t for t in _NUM_SPLIT.split(line) if t]
            if tokens and all(_looks_numeric(t) for t in tokens):
                ncols = len(tokens)
                for cand in (",", ";", "\t"):
                    if cand in line:
                        delim = cand
                        break
                else:
                    delim = " "
                break
            header = tokens
            if i > max_lines:
                break
    if ncols == 0:
        raise ValueError(f"{path}: sayısal veri satırı bulunamadı")
    return header, ncols, delim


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

    header, ncols, _delim = sniff_text_file(src_path)
    cols = list(usecols) if usecols is not None else list(range(ncols))
    if channel_names is None:
        if header and len(header) >= max(cols) + 1:
            channel_names = [header[c] for c in cols]
        else:
            channel_names = [f"CH{c}" for c in cols]
    channel_names = tuple(channel_names)
    if len(channel_names) != len(cols):
        raise ValueError("channel_names ile usecols uzunlukları eşleşmiyor")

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


def cached_binary_path(src_path: Path | str, cache_dir: Path | str) -> Path:
    """Kaynak dosya için önbellek yolu (aynı dosya iki kez dönüştürülmez)."""
    src_path = Path(src_path)
    cache_dir = Path(cache_dir)
    stat = src_path.stat()
    tag = f"{src_path.stem}_{stat.st_size}_{int(stat.st_mtime)}"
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
    out = cached_binary_path(src_path, cache_dir)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    if out.exists() and meta_path.exists():
        meta = SourceMeta.load(meta_path)
        if progress is not None:
            progress(1.0, "Önbellekten yüklendi")
        return RawBinarySource(out, meta.sample_rate, meta.channels, dtype=meta.dtype)
    return text_to_binary(
        src_path, out, sample_rate, channel_names, usecols=usecols, progress=progress
    )
