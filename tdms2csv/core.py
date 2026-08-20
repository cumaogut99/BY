"""TDMS -> CSV dönüşüm çekirdeği.

Bu modül BAĞIMSIZDIR: yalnızca `numpy` ve `nptdms` kullanır, başka hiçbir
projeye bağlı değildir. Tek başına kopyalanıp kullanılabilir.

TDMS dosyaları çoğu zaman gigabaytlarcadır; bu yüzden dönüşüm **akış
(streaming)** ile yapılır: dosya `TdmsFile.open()` ile açılır ve her kanaldan
yalnızca birer parça (chunk) okunup diske yazılır. Bellek tüketimi parça
boyutuyla sınırlıdır, dosya boyutundan bağımsızdır.

Yapısal notlar:
  * TDMS hiyerarşisi grup -> kanal şeklindedir. Farklı grupların örnekleme
    hızı ve uzunluğu farklı olabileceği için varsayılan olarak her grup ayrı
    bir CSV'ye yazılır.
  * Zaman sütunu kanal özelliklerinden (`wf_increment`, `wf_start_offset`)
    türetilir.
  * Aynı gruptaki kanallar farklı uzunluktaysa CSV dikdörtgen olmak zorunda
    olduğu için en kısa kanala göre kırpılır ve uyarı verilir.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "TdmsChannelInfo",
    "TdmsInfo",
    "ConversionOptions",
    "inspect_tdms",
    "convert_file",
    "TdmsImportError",
    "nptdms_available",
]

ProgressCb = Optional[Callable[[float, str], None]]

_INSTALL_HINT = (
    "TDMS okumak için 'nptdms' paketi gerekli:\n"
    "    pip install nptdms"
)


class TdmsImportError(ImportError):
    """nptdms kurulu değilken anlaşılır hata."""


def _load_nptdms():
    try:
        from nptdms import TdmsFile
    except ImportError as exc:                       # pragma: no cover - ortama bağlı
        raise TdmsImportError(_INSTALL_HINT) from exc
    return TdmsFile


def nptdms_available() -> bool:
    try:
        _load_nptdms()
        return True
    except TdmsImportError:
        return False


# --------------------------------------------------------------------------
# Dosya içeriğini tanıma
# --------------------------------------------------------------------------


@dataclass
class TdmsChannelInfo:
    """Tek bir TDMS kanalının özeti."""

    group: str
    name: str
    length: int
    dtype: str
    increment: Optional[float] = None      # örnekler arası süre [s]
    start_offset: float = 0.0
    unit: str = ""
    numeric: bool = True

    @property
    def sample_rate(self) -> Optional[float]:
        if self.increment and self.increment > 0:
            return 1.0 / self.increment
        return None

    @property
    def duration(self) -> Optional[float]:
        if self.increment and self.increment > 0:
            return self.length * self.increment
        return None

    @property
    def path(self) -> str:
        return f"{self.group}/{self.name}"

    @property
    def header(self) -> str:
        return f"{self.name} [{self.unit}]" if self.unit else self.name


@dataclass
class TdmsInfo:
    """Dosyanın tamamının özeti (veri okunmadan)."""

    path: Path
    channels: List[TdmsChannelInfo] = field(default_factory=list)
    properties: Dict[str, str] = field(default_factory=dict)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def groups(self) -> List[str]:
        seen: List[str] = []
        for ch in self.channels:
            if ch.group not in seen:
                seen.append(ch.group)
        return seen

    def channels_in(self, group: str) -> List[TdmsChannelInfo]:
        return [c for c in self.channels if c.group == group]

    @property
    def total_samples(self) -> int:
        return sum(c.length for c in self.channels)

    def describe(self) -> str:
        if not self.ok:
            return f"{self.path}: HATA - {self.error}"
        size = self.path.stat().st_size / 1e6 if self.path.exists() else 0.0
        lines = [f"Dosya   : {self.path}",
                 f"Boyut   : {size:.1f} MB",
                 f"Gruplar : {len(self.groups)}, kanal: {len(self.channels)}"]
        if self.properties:
            lines.append("Özellikler:")
            for k, v in list(self.properties.items())[:10]:
                lines.append(f"  {k} = {v}")
        for group in self.groups:
            chans = self.channels_in(group)
            lines.append(f"\n[{group}]  ({len(chans)} kanal)")
            lines.append(f"  {'kanal':<28s} {'örnek':>12s} {'Fs [Hz]':>12s} "
                         f"{'süre [s]':>10s}  {'tip':<10s} birim")
            for c in chans:
                fs = f"{c.sample_rate:.1f}" if c.sample_rate else "-"
                dur = f"{c.duration:.2f}" if c.duration else "-"
                flag = "" if c.numeric else "  (sayısal değil - atlanır)"
                lines.append(f"  {c.name:<28s} {c.length:>12,d} {fs:>12s} "
                             f"{dur:>10s}  {c.dtype:<10s} {c.unit}{flag}")
        return "\n".join(lines)


def inspect_tdms(path: Path | str) -> TdmsInfo:
    """TDMS dosyasının yapısını okur (veri belleğe alınmaz)."""
    TdmsFile = _load_nptdms()
    path = Path(path)
    info = TdmsInfo(path=path)
    with TdmsFile.open(str(path)) as tdms:
        try:
            info.properties = {str(k): str(v) for k, v in dict(tdms.properties).items()}
        except Exception:                            # noqa: BLE001 - özellik okunamayabilir
            info.properties = {}
        for group in tdms.groups():
            for ch in group.channels():
                dtype = np.dtype(ch.dtype) if ch.dtype is not None else np.dtype("O")
                props = dict(ch.properties)
                inc = props.get("wf_increment")
                info.channels.append(TdmsChannelInfo(
                    group=group.name,
                    name=ch.name,
                    length=int(len(ch)),
                    dtype=dtype.name,
                    increment=float(inc) if inc else None,
                    start_offset=float(props.get("wf_start_offset", 0.0) or 0.0),
                    unit=str(props.get("unit_string", "") or ""),
                    numeric=np.issubdtype(dtype, np.number),
                ))
    return info


def safe_inspect(path: Path | str) -> TdmsInfo:
    """Hata fırlatmayan sürüm: sorun varsa `error` alanına yazar.

    nptdms, TDMS olmayan bir dosyayı sessizce "boş" olarak açabildiği için
    kanal bulunamaması da hata sayılır: aksi halde bozuk dosyalar sessizce
    atlanır ve kullanıcı nedenini göremez.
    """
    path = Path(path)
    try:
        info = inspect_tdms(path)
    except TdmsImportError:
        raise
    except Exception as exc:                         # noqa: BLE001
        return TdmsInfo(path=path, error=f"{type(exc).__name__}: {exc}")
    if not info.channels:
        info.error = "geçerli TDMS içeriği bulunamadı (grup/kanal yok)"
    return info


# --------------------------------------------------------------------------
# Dönüşüm ayarları
# --------------------------------------------------------------------------


@dataclass
class ConversionOptions:
    """CSV çıktı ayarları."""

    include_time: bool = True
    delimiter: str = ","
    decimal: str = "."             # "," -> Türkçe Excel uyumu
    float_format: str = "%.6g"
    decimate: int = 1              # her N'inci örnek
    max_rows: Optional[int] = None
    chunk: int = 1 << 18           # akış parça boyutu (örnek)
    encoding: str = "utf-8"

    def validate(self) -> None:
        if self.decimate < 1:
            raise ValueError("Seyreltme en az 1 olmalı")
        if not self.delimiter:
            raise ValueError("Ayırıcı boş olamaz")
        if self.decimal not in (".", ","):
            raise ValueError("Ondalık ayırıcı '.' veya ',' olmalı")
        if self.decimal == self.delimiter:
            raise ValueError(
                "Ondalık ayırıcı ile sütun ayırıcısı aynı olamaz "
                "(virgüllü ondalık için sütun ayırıcısını ';' yapın)"
            )
        if self.chunk < 1024:
            raise ValueError("Parça boyutu en az 1024 olmalı")


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------


def _select(info: TdmsInfo, groups: Optional[Sequence[str]],
            channels: Optional[Sequence[str]]) -> Dict[str, List[TdmsChannelInfo]]:
    """İstenen grup/kanalları seçer, sayısal olmayanları eler."""
    wanted_groups = list(groups) if groups else info.groups
    out: Dict[str, List[TdmsChannelInfo]] = {}
    for g in wanted_groups:
        if g not in info.groups:
            continue
        chans = [c for c in info.channels_in(g) if c.numeric]
        if channels:
            wanted = {c.lower() for c in channels}
            chans = [c for c in chans
                     if c.name.lower() in wanted or c.path.lower() in wanted]
        if chans:
            out[g] = chans
    if not out:
        raise ValueError(f"{info.path.name}: seçime uyan sayısal kanal bulunamadı")
    return out


def _common_length(chans: Sequence[TdmsChannelInfo], progress: ProgressCb) -> int:
    lengths = {c.length for c in chans}
    n = min(lengths)
    if len(lengths) > 1 and progress is not None:
        detail = ", ".join(f"{c.name}={c.length}" for c in chans)
        progress(0.0, f"UYARI: kanal uzunlukları farklı ({detail}); "
                      f"{n} örneğe kırpılıyor")
    return n


def _time_base(chans: Sequence[TdmsChannelInfo],
               progress: ProgressCb) -> Tuple[Optional[float], float]:
    """(artım, başlangıç ofseti) - kanallar arasında tutarsızlık varsa uyarır."""
    increments = {c.increment for c in chans if c.increment}
    if not increments:
        if progress is not None:
            progress(0.0, "UYARI: kanallarda wf_increment yok; zaman sütunu "
                          "yazılamıyor")
        return None, 0.0
    inc = min(increments)
    if len(increments) > 1 and progress is not None:
        progress(0.0, f"UYARI: kanalların örnekleme artımları farklı "
                      f"({sorted(increments)}); {inc} kullanılıyor")
    return inc, min(c.start_offset for c in chans)


def time_format(increment: Optional[float]) -> str:
    """Zaman sütunu için yeterli ondalıklı SABİT NOKTALI biçim.

    Üstel/anlamlı-basamak biçimleri (%g) uzun kayıtlarda çöker: 10 kHz'de
    100.000 saniyede %.9g tüm zaman damgalarını aynı değere yuvarlar ve sütun
    monotonluğunu kaybeder. Basamak sayısı örnekleme artımından türetilir.
    """
    if not increment or increment <= 0:
        return "%.9g"
    decimals = int(np.ceil(-np.log10(increment))) + 2
    return "%%.%df" % int(min(12, max(3, decimals)))


def _safe_name(name: str) -> str:
    """Dosya adında kullanılabilir grup adı."""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in name).strip("_") \
        or "grup"


def _iter_chunks(tdms, group: str, chans: Sequence[TdmsChannelInfo],
                 total: int, chunk: int, decimate: int):
    """Kanallardan hizalı parçalar üretir (bellek: chunk x kanal)."""
    offset = 0
    while offset < total:
        count = min(chunk, total - offset)
        block = np.empty((count, len(chans)), dtype=np.float64)
        for j, c in enumerate(chans):
            data = tdms[group][c.name].read_data(offset, count)
            block[:, j] = np.asarray(data, dtype=np.float64)
        yield offset, (block[::decimate] if decimate > 1 else block)
        offset += count


def _write_block(fh, block: np.ndarray, fmt: str, delimiter: str,
                 decimal: str) -> None:
    """Parçayı CSV olarak yazar; gerekiyorsa ondalık ayırıcıyı çevirir."""
    if decimal == ".":
        np.savetxt(fh, block, fmt=fmt, delimiter=delimiter)
        return
    buf = io.StringIO()
    np.savetxt(buf, block, fmt=fmt, delimiter=delimiter)
    fh.write(buf.getvalue().replace(".", decimal))


# --------------------------------------------------------------------------
# Dönüşüm
# --------------------------------------------------------------------------


@dataclass
class ConversionResult:
    """Tek bir çıktı dosyasının sonucu."""

    source: Path
    target: Path
    group: str
    rows: int
    channels: int
    bytes_written: int = 0


def convert_file(
    src: Path | str,
    out: Path | str,
    options: Optional[ConversionOptions] = None,
    groups: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    progress: ProgressCb = None,
) -> List[ConversionResult]:
    """Bir TDMS dosyasını CSV'ye çevirir (grup başına bir dosya).

    `out` bir dizinse dosyalar oraya `<dosya>_<grup>.csv` adıyla yazılır.
    Tek grup seçiliyse `out` doğrudan `.csv` dosya yolu da olabilir.
    """
    TdmsFile = _load_nptdms()
    opts = options or ConversionOptions()
    opts.validate()
    src, out = Path(src), Path(out)

    info = inspect_tdms(src)
    selection = _select(info, groups, channels)

    single_file = len(selection) == 1 and out.suffix.lower() == ".csv"
    (out.parent if single_file else out).mkdir(parents=True, exist_ok=True)

    results: List[ConversionResult] = []
    with TdmsFile.open(str(src)) as tdms:
        for gi, (group, chans) in enumerate(selection.items()):
            total = _common_length(chans, progress)
            if opts.max_rows:
                total = min(total, opts.max_rows * opts.decimate)
            inc, start = _time_base(chans, progress)
            use_time = opts.include_time and inc is not None

            target = out if single_file else out / f"{src.stem}_{_safe_name(group)}.csv"
            header = ([("Time [s]")] if use_time else []) + [c.header for c in chans]
            fmt = opts.delimiter.join([opts.float_format] * len(chans))
            if use_time:
                fmt = opts.delimiter.join(
                    [time_format(inc)] + [opts.float_format] * len(chans))

            rows = 0
            with open(target, "w", encoding=opts.encoding, newline="") as fh:
                fh.write(opts.delimiter.join(header) + "\n")
                for offset, block in _iter_chunks(tdms, group, chans, total,
                                                  opts.chunk, opts.decimate):
                    if use_time:
                        idx = offset + np.arange(block.shape[0]) * opts.decimate
                        block = np.column_stack((start + idx * inc, block))
                    _write_block(fh, block, fmt, opts.delimiter, opts.decimal)
                    rows += block.shape[0]
                    if progress is not None and total:
                        frac = (gi + min(1.0, (offset + opts.chunk) / total)) / len(selection)
                        progress(min(frac, 1.0),
                                 f"{group}: {rows:,} satır")
            size = target.stat().st_size
            results.append(ConversionResult(
                source=src, target=target, group=group, rows=rows,
                channels=len(chans), bytes_written=size,
            ))
            if progress is not None:
                progress((gi + 1) / len(selection),
                         f"{target.name} yazıldı ({rows:,} satır, {size / 1e6:.1f} MB)")
    return results
