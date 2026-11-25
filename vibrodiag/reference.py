"""Referans (sağlıklı parmak izi) tabanlı arıza tespiti.

NEDEN?
    Dişli kutusu tek başına değil, MOTORA TAKILI hâlde ölçülür. Motorun
    ateşleme darbeleri, krank harmonikleri ve blok rezonansları krank ile
    senkrondur: TSA bunları bastıramaz ve mutlak eşikli kurallar (FM4 > 4.5,
    2x/1x > 0.5 ...) bu motor imzasını dişli/şaft arızası sanabilir.

    Çözüm: aynı test düzeneğinde, sağlam olduğu bilinen birkaç ünitenin
    kaydından bir REFERANS oluşturulur. Motor imzası referansın içinde de
    bulunduğu için karşılaştırmada kendiliğinden sadeleşir; geriye yalnızca
    test edilen ünitenin referanstan FARKI kalır.

NASIL?
    1. Her kayıt bloklara bölünüp analiz edilir (mevcut hat aynen kullanılır).
    2. Her bloktan ~30 öznitelik çıkarılır (dişli başına FM4, yan bant, GMF
       genliği...; şaft başına 1x/2x; genel RMS).
    3. Bloklar devir kovalarına ayrılır; her kovada öznitelik başına MEDYAN
       alınır -> kaydın "parmak izi".
    4. Referans = parmak izlerinin kova bazında merkezi (medyan) ve yayılımı
       (kayıtlar arası standart sapma; az kayıt için alt sınırlarla).
    5. Test kaydı aynı kovalarda karşılaştırılır: z = (test - merkez) / yayılım.
       Sapmalar anlamlı arıza gruplarına çevrilir (lokal diş hasarı,
       aşınma, balanssızlık, kaçıklık...).

Bu modülün Qt bağımlılığı yoktur; CLI ve testlerden doğrudan kullanılabilir.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import AppConfig, GearboxConfig
from .diagnosis.rules import DiagnosticReport, Finding, RuleEngine
from .diagnosis.thresholds import Severity
from .indicators import speed_bin_index, speed_bin_label

__all__ = [
    "FeatureSpec", "FEATURES", "feature_spec", "extract_features",
    "BinStats", "Fingerprint", "FingerprintBuilder",
    "ComparisonSettings", "Reference", "Deviation", "ComparisonResult",
    "compare", "AbsoluteSummary", "RecordingAnalysis", "analyze_recording",
]

FORMAT_VERSION = 1


# --------------------------------------------------------------------------
# Öznitelikler
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    """Karşılaştırılan tek bir öznitelik.

    amplitude: True ise fiziksel genliktir (oran/dB ile raporlanır),
               False ise boyutsuz bir indekstir (fark ile raporlanır).
    rel_floor / abs_floor: yayılımın alt sınırı. Az sayıda referans kaydında
               kayıtlar arası standart sapma güvenilmez (2-3 kayıt tesadüfen
               çok benzer olabilir); bu sınırlar aşırı hassasiyeti önler.
    role:      arıza grubuna eşleme için anlam.
    """

    name: str
    label: str
    scope: str            # "gear" | "shaft" | "overall"
    amplitude: bool
    rel_floor: float
    abs_floor: float
    role: str


FEATURES: Tuple[FeatureSpec, ...] = (
    # --- dişli (ilgili şaftın TSA'sından) ---
    FeatureSpec("fm4", "FM4", "gear", False, 0.05, 0.25, "impulse"),
    FeatureSpec("m6a", "M6A", "gear", False, 0.15, 2.0, "impulse"),
    FeatureSpec("crest_factor", "Tepe faktörü", "gear", False, 0.08, 0.25, "impulse"),
    FeatureSpec("fm0", "FM0", "gear", False, 0.10, 0.2, "breakage"),
    FeatureSpec("slf", "Yan bant oranı (SLF)", "gear", False, 0.20, 0.01, "modulation"),
    FeatureSpec("sideband_index", "Yan bant genliği", "gear", True, 0.20, 0.0, "modulation"),
    FeatureSpec("env_share", "Zarf spektrumu payı", "gear", False, 0.15, 0.05, "modulation"),
    FeatureSpec("gmf_amplitude", "GMF genliği", "gear", True, 0.10, 0.0, "mesh"),
    FeatureSpec("rms", "TSA RMS", "gear", True, 0.10, 0.0, "mesh"),
    # --- şaft (radyal/eksenel kanalların ortak LS uydurmasından) ---
    FeatureSpec("amp_1x", "1x genliği (radyal)", "shaft", True, 0.20, 0.0, "shaft1x"),
    FeatureSpec("amp_2x", "2x genliği (radyal)", "shaft", True, 0.20, 0.0, "shaft2x"),
    FeatureSpec("amp_1x_axial", "1x genliği (eksenel)", "shaft", True, 0.20, 0.0, "axial"),
    # --- genel (birincil kanal, ham zaman sinyali) ---
    FeatureSpec("rms", "Toplam RMS", "overall", True, 0.15, 0.0, "level"),
    FeatureSpec("kurtosis", "Kurtosis", "overall", False, 0.10, 0.3, "level"),
)

_SPEC_BY_KEY: Dict[Tuple[str, str], FeatureSpec] = {(f.scope, f.name): f for f in FEATURES}
_EPS = 1e-12


def feature_spec(key: str) -> Optional[FeatureSpec]:
    """'Z1.fm4' / 'S2.amp_1x' / 'overall.rms' anahtarının tanımı."""
    comp, _, name = key.partition(".")
    if comp == "overall":
        return _SPEC_BY_KEY.get(("overall", name))
    if comp.startswith("S"):
        return _SPEC_BY_KEY.get(("shaft", name))
    return _SPEC_BY_KEY.get(("gear", name))


def extract_features(res) -> Dict[str, float]:
    """Bir BlockResult'tan karşılaştırma özniteliklerini çıkarır."""
    out: Dict[str, float] = {}
    shares = getattr(res, "envelope_shares", {}) or {}
    for gk, ci in res.indicators.items():
        for spec in FEATURES:
            if spec.scope != "gear":
                continue
            if spec.name == "env_share":
                val = shares.get(ci.shaft_key, (0.0, 0.0))[1]
            else:
                val = getattr(ci, spec.name, None)
            if val is not None:
                out[f"{gk}.{spec.name}"] = float(val)
    for ev in getattr(res, "shaft_evidence", []) or []:
        out[f"{ev.shaft_key}.amp_1x"] = float(ev.amp_1x_radial)
        out[f"{ev.shaft_key}.amp_2x"] = float(ev.amp_2x_radial)
        out[f"{ev.shaft_key}.amp_1x_axial"] = float(ev.amp_1x_axial)
    st = res.channel_stats.get(res.primary_channel)
    if st is not None:
        out["overall.rms"] = float(st.rms)
        out["overall.kurtosis"] = float(st.kurtosis)
    return {k: v for k, v in out.items() if math.isfinite(v)}


# --------------------------------------------------------------------------
# Parmak izi (tek kayıt)
# --------------------------------------------------------------------------


@dataclass
class BinStats:
    """Bir devir kovasındaki öznitelik özetleri."""

    n_blocks: int
    median: Dict[str, float]
    spread: Dict[str, float]          # bloklar arası sağlam std (1.4826 * MAD)


@dataclass
class Fingerprint:
    """Tek bir kaydın özeti: devir kovası -> öznitelik medyanları."""

    name: str
    channel: str
    bin_width_pct: float
    bins: Dict[int, BinStats]
    n_blocks: int
    rpm_min: float
    rpm_max: float
    spectrum_orders: List[float] = field(default_factory=list)
    spectrum_amp: List[float] = field(default_factory=list)
    source: str = ""
    created: str = ""

    def bin_label(self, b: int) -> str:
        return speed_bin_label(b, self.bin_width_pct)

    @property
    def rpm_text(self) -> str:
        if abs(self.rpm_max - self.rpm_min) < 1.0:
            return f"{self.rpm_min:.0f} d/dk"
        return f"{self.rpm_min:.0f}–{self.rpm_max:.0f} d/dk"

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["bins"] = {str(k): asdict(v) for k, v in self.bins.items()}
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Fingerprint":
        bins = {int(k): BinStats(**v) for k, v in dict(d["bins"]).items()}  # type: ignore[arg-type]
        kw = {k: v for k, v in d.items() if k != "bins"}
        return cls(bins=bins, **kw)  # type: ignore[arg-type]


class FingerprintBuilder:
    """BlockResult'ları biriktirip parmak izi üretir (yalnızca skaler saklar)."""

    def __init__(self, name: str, channel: str, bin_width_pct: float = 10.0,
                 spectrum_max_order: float = 120.0, min_blocks_per_bin: int = 3,
                 source: str = ""):
        self.name = name
        self.channel = channel
        self.bin_width_pct = float(bin_width_pct)
        self.spectrum_max_order = float(spectrum_max_order)
        self.min_blocks_per_bin = int(min_blocks_per_bin)
        self.source = source
        self._values: Dict[int, Dict[str, List[float]]] = {}
        self._counts: Dict[int, int] = {}
        self._rpm: List[float] = []
        self._spec_orders: Optional[np.ndarray] = None
        self._spec_sum: Optional[np.ndarray] = None
        self._spec_n = 0

    @property
    def n_blocks(self) -> int:
        return len(self._rpm)

    def add(self, res) -> None:
        b = speed_bin_index(res.mean_rpm, self.bin_width_pct)
        bucket = self._values.setdefault(b, {})
        for k, v in extract_features(res).items():
            bucket.setdefault(k, []).append(v)
        self._counts[b] = self._counts.get(b, 0) + 1
        self._rpm.append(float(res.mean_rpm))

        sp = res.order_spectra.get(self.channel) or res.order_spectra.get(res.primary_channel)
        if sp is not None and sp.orders.size:
            keep = sp.orders <= self.spectrum_max_order
            orders, amp = sp.orders[keep], sp.amplitude[keep].astype(np.float64)
            if self._spec_sum is None:
                self._spec_orders, self._spec_sum = orders.copy(), amp.copy()
                self._spec_n = 1
            elif orders.size == self._spec_sum.size:
                self._spec_sum += amp
                self._spec_n += 1

    def finalize(self) -> Fingerprint:
        if not self._rpm:
            raise ValueError("Parmak izi için hiç blok analiz edilmedi.")
        keep = [b for b, n in self._counts.items() if n >= self.min_blocks_per_bin]
        if not keep:                       # çok kısa kayıt: elde ne varsa
            keep = list(self._counts)
        bins: Dict[int, BinStats] = {}
        for b in sorted(keep):
            med, spr = {}, {}
            for k, vals in self._values[b].items():
                a = np.asarray(vals, dtype=np.float64)
                m = float(np.median(a))
                med[k] = m
                spr[k] = float(1.4826 * np.median(np.abs(a - m))) if a.size > 1 else 0.0
            bins[b] = BinStats(n_blocks=self._counts[b], median=med, spread=spr)
        orders: List[float] = []
        amp: List[float] = []
        if self._spec_sum is not None and self._spec_n:
            orders = [float(v) for v in self._spec_orders]          # type: ignore[union-attr]
            amp = [float(v) for v in self._spec_sum / self._spec_n]
        return Fingerprint(
            name=self.name, channel=self.channel, bin_width_pct=self.bin_width_pct,
            bins=bins, n_blocks=self.n_blocks,
            rpm_min=float(min(self._rpm)), rpm_max=float(max(self._rpm)),
            spectrum_orders=orders, spectrum_amp=amp, source=self.source,
            created=datetime.now().isoformat(timespec="seconds"),
        )


# --------------------------------------------------------------------------
# Referans (birden çok sağlam kayıt)
# --------------------------------------------------------------------------


@dataclass
class ComparisonSettings:
    """Sapma -> şiddet eşlemesi (z = yayılım cinsinden sapma)."""

    watch_z: float = 3.0
    warning_z: float = 5.0
    alarm_z: float = 8.0
    # genlik öznitelikleri için en küçük anlamlı artış oranı (1.25 ≈ +2 dB)
    min_amplitude_ratio: float = 1.25
    # bloklar arası saçılımın yayılıma katkısı
    within_weight: float = 0.5
    # TSA sızıntısı: lider dişlinin hasar skorunun bu oranının altında kalan
    # dişliler bir kademe düşürülür
    crosstalk_ratio: float = 0.5

    def level(self, z: float, ratio: float, amplitude: bool) -> int:
        if amplitude and ratio < self.min_amplitude_ratio:
            return Severity.OK
        if z >= self.alarm_z:
            return Severity.ALARM
        if z >= self.warning_z:
            return Severity.WARNING
        if z >= self.watch_z:
            return Severity.WATCH
        return Severity.OK


@dataclass
class FeatureRef:
    center: float
    spread: float
    n: int


class Reference:
    """Sağlam kayıtların parmak izlerinden oluşan referans."""

    def __init__(self, recordings: Optional[Sequence[Fingerprint]] = None,
                 settings: Optional[ComparisonSettings] = None, name: str = "Referans"):
        self.name = name
        self.settings = settings or ComparisonSettings()
        self.recordings: List[Fingerprint] = list(recordings or [])
        self.stats: Dict[int, Dict[str, FeatureRef]] = {}
        self.spectrum_orders = np.zeros(0)
        self.spectrum_mean = np.zeros(0)
        self.spectrum_lo = np.zeros(0)
        self.spectrum_hi = np.zeros(0)
        self.rebuild()

    # --- yönetim ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.recordings)

    @property
    def channel(self) -> Optional[str]:
        return self.recordings[0].channel if self.recordings else None

    @property
    def bin_width_pct(self) -> float:
        return self.recordings[0].bin_width_pct if self.recordings else 10.0

    def add(self, fp: Fingerprint) -> None:
        if self.recordings and fp.channel != self.channel:
            raise ValueError(
                f"Kayıt '{fp.channel}' kanalıyla analiz edilmiş; referans "
                f"'{self.channel}' kanalını kullanıyor. Aynı kanal seçilmelidir.")
        self.recordings.append(fp)
        self.rebuild()

    def remove(self, index: int) -> None:
        del self.recordings[index]
        self.rebuild()

    def bins_text(self) -> str:
        return ", ".join(speed_bin_label(b, self.bin_width_pct) for b in sorted(self.stats))

    # --- istatistik -----------------------------------------------------------
    def rebuild(self) -> None:
        self.stats = {}
        groups: Dict[int, List[BinStats]] = {}
        for fp in self.recordings:
            for b, bs in fp.bins.items():
                groups.setdefault(b, []).append(bs)
        w = self.settings.within_weight
        for b, items in groups.items():
            keys = set().union(*(bs.median.keys() for bs in items))
            out: Dict[str, FeatureRef] = {}
            for k in keys:
                vals = np.array([bs.median[k] for bs in items if k in bs.median])
                within = np.array([bs.spread.get(k, 0.0) for bs in items if k in bs.median])
                if vals.size == 0:
                    continue
                center = float(np.median(vals))
                between = float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0
                spec = feature_spec(k)
                rel = spec.rel_floor if spec else 0.15
                absf = spec.abs_floor if spec else 0.0
                spread = max(between, w * float(np.median(within)),
                             rel * abs(center), absf, _EPS)
                # az kayıtla tahmin edilen yayılım iyimserdir -> şişirilir
                spread *= math.sqrt(1.0 + 1.0 / vals.size)
                out[k] = FeatureRef(center=center, spread=spread, n=int(vals.size))
            self.stats[b] = out

        specs = [fp for fp in self.recordings if fp.spectrum_amp]
        if specs:
            base = np.asarray(specs[0].spectrum_orders)
            rows = []
            for fp in specs:
                o, a = np.asarray(fp.spectrum_orders), np.asarray(fp.spectrum_amp)
                rows.append(a if o.size == base.size and np.allclose(o, base)
                            else np.interp(base, o, a))
            arr = np.vstack(rows)
            self.spectrum_orders = base
            self.spectrum_mean = arr.mean(axis=0)
            self.spectrum_lo = arr.min(axis=0)
            self.spectrum_hi = arr.max(axis=0)
        else:
            self.spectrum_orders = np.zeros(0)
            self.spectrum_mean = self.spectrum_lo = self.spectrum_hi = np.zeros(0)

    # --- kalıcılık ------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "format": "vibrodiag-reference",
            "version": FORMAT_VERSION,
            "name": self.name,
            "settings": asdict(self.settings),
            "recordings": [fp.to_dict() for fp in self.recordings],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Reference":
        if d.get("format") != "vibrodiag-reference":
            raise ValueError("Bu dosya bir VibroDiag referans dosyası değil.")
        settings = ComparisonSettings(**dict(d.get("settings", {})))  # type: ignore[arg-type]
        recs = [Fingerprint.from_dict(r) for r in d.get("recordings", [])]  # type: ignore[union-attr]
        return cls(recs, settings, name=str(d.get("name", "Referans")))

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path: Path | str) -> "Reference":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- tutarlılık -----------------------------------------------------------
    def self_check(self, gearbox: Optional[GearboxConfig] = None
                   ) -> List[Tuple[str, int, str]]:
        """Her kaydı DİĞERLERİNDEN kurulan referansla karşılaştırır.

        Referansa yanlışlıkla arızalı bir ünite girdiyse burada öne çıkar.
        Döndürür: [(kayıt adı, şiddet, kısa açıklama)].
        """
        out: List[Tuple[str, int, str]] = []
        if len(self.recordings) < 2:
            return [(fp.name, Severity.OK, "Tutarlılık için en az 2 kayıt gerekir")
                    for fp in self.recordings]
        for i, fp in enumerate(self.recordings):
            others = Reference(self.recordings[:i] + self.recordings[i + 1:], self.settings)
            try:
                cmp_ = compare(fp, others, gearbox)
            except ValueError as exc:
                out.append((fp.name, Severity.OK, str(exc)))
                continue
            worst = max(cmp_.deviations, key=lambda d: d.z, default=None)
            text = (f"En büyük sapma: {worst.component} {worst.label} "
                    f"(z = {worst.z:+.1f})") if worst else "—"
            out.append((fp.name, cmp_.report.overall_severity, text))
        return out


# --------------------------------------------------------------------------
# Karşılaştırma
# --------------------------------------------------------------------------


@dataclass
class Deviation:
    """Tek bir özniteliğin referanstan sapması."""

    key: str
    component: str          # "Z1" / "S2" / "overall"
    label: str
    role: str
    amplitude: bool
    test: float
    center: float
    spread: float
    z: float
    ratio: float
    level: int
    bins: int

    @property
    def db(self) -> float:
        return 20.0 * math.log10(max(self.ratio, 1e-9))

    def describe(self) -> str:
        if self.amplitude:
            return (f"{self.label} {self.db:+.1f} dB "
                    f"({self.center:.3g} → {self.test:.3g}, z = {self.z:+.1f})")
        return (f"{self.label} = {self.test:.3g} "
                f"(referans {self.center:.3g} ± {self.spread:.2g}, z = {self.z:+.1f})")


@dataclass
class ComparisonResult:
    deviations: List[Deviation]
    report: DiagnosticReport
    bins_compared: List[str]
    n_references: int

    def top(self, n: int = 12) -> List[Deviation]:
        return sorted(self.deviations, key=lambda d: -d.z)[:n]


def _match_bins(fp: Fingerprint, ref: Reference) -> Tuple[List[Tuple[int, int]], bool]:
    """(test kovası, referans kovası) eşleri; ikinci değer: tam eşleşme mi?"""
    common = sorted(set(fp.bins) & set(ref.stats))
    if common:
        return [(b, b) for b in common], True
    if not ref.stats:
        return [], False
    pairs = []
    for b in fp.bins:
        nearest = min(ref.stats, key=lambda r: abs(r - b))
        pairs.append((b, nearest))
    return pairs, False


def compare(fp: Fingerprint, ref: Reference,
            gearbox: Optional[GearboxConfig] = None) -> ComparisonResult:
    """Test parmak izini referansla karşılaştırır ve teşhis raporu üretir."""
    if len(ref) == 0:
        raise ValueError("Referans boş: önce sağlam kayıtlar ekleyin.")
    if ref.channel and fp.channel != ref.channel:
        raise ValueError(
            f"Test kaydı '{fp.channel}' kanalıyla analiz edildi, referans "
            f"'{ref.channel}' kanalını kullanıyor; kaydı yeniden analiz edin.")
    gb = gearbox or GearboxConfig()
    st = ref.settings
    pairs, exact = _match_bins(fp, ref)
    if not pairs:
        raise ValueError("Referansta karşılaştırılabilir devir aralığı yok.")

    per_key: Dict[str, List[Tuple[float, float, FeatureRef, int]]] = {}
    for tb, rb in pairs:
        bs = fp.bins[tb]
        for k, val in bs.median.items():
            fr = ref.stats[rb].get(k)
            if fr is None:
                continue
            per_key.setdefault(k, []).append((val, (val - fr.center) / fr.spread, fr, bs.n_blocks))

    deviations: List[Deviation] = []
    for k, items in per_key.items():
        spec = feature_spec(k)
        if spec is None:
            continue
        z = float(np.median([it[1] for it in items]))
        val, _, fr, _ = max(items, key=lambda it: it[3])      # en dolu kova
        if spec.amplitude and abs(fr.center) < _EPS and abs(val) < _EPS:
            continue
        ratio = (val / fr.center) if abs(fr.center) > _EPS else float("inf")
        comp = k.partition(".")[0]
        deviations.append(Deviation(
            key=k, component=comp, label=spec.label, role=spec.role,
            amplitude=spec.amplitude, test=val, center=fr.center, spread=fr.spread,
            z=z, ratio=ratio, level=st.level(z, ratio, spec.amplitude), bins=len(items),
        ))

    notes: List[str] = []
    labels = [speed_bin_label(tb, fp.bin_width_pct) for tb, _ in pairs]
    notes.append(f"{len(ref)} referans kaydıyla karşılaştırıldı "
                 f"(devir aralığı: {', '.join(labels)}).")
    if not exact:
        notes.append("Test kaydının devir aralığı referansta yok; EN YAKIN referans "
                     "aralığı kullanıldı. Genlik sapmaları devirden etkilenebilir, "
                     "aynı devirde referans kaydı eklenmesi önerilir.")
    if len(ref) < 3:
        notes.append("Referans 3'ten az kayıt içeriyor: üniteler arası yayılım "
                     "tahmin edilemiyor, varsayılan alt sınırlar kullanıldı. "
                     "Güvenilir sonuç için 3-5 sağlam ünite önerilir.")

    report = _diagnose(deviations, gb, st, notes)
    return ComparisonResult(deviations=deviations, report=report,
                            bins_compared=labels, n_references=len(ref))


def _diagnose(devs: Sequence[Deviation], gb: GearboxConfig,
              st: ComparisonSettings, notes: List[str]) -> DiagnosticReport:
    """Sapmaları okunur arıza bulgularına çevirir."""
    by_comp: Dict[str, List[Deviation]] = {}
    for d in devs:
        by_comp.setdefault(d.component, []).append(d)

    def lvl(items: Iterable[Deviation], *roles: str) -> int:
        return max((d.level for d in items if d.role in roles), default=Severity.OK)

    def evidence(items: Iterable[Deviation], *roles: str) -> List[str]:
        hits = sorted((d for d in items if d.role in roles and d.level > Severity.OK),
                      key=lambda d: -d.z)
        return [d.describe() for d in hits]

    findings: List[Finding] = []
    damage_score: Dict[str, float] = {}
    wear: List[Tuple[int, str, List[str]]] = []

    for gear in gb.gears:
        items = by_comp.get(gear.key, [])
        if not items:
            continue
        comp = f"{gear.name} (Z={gear.teeth})"
        imp, mod, brk = lvl(items, "impulse"), lvl(items, "modulation"), lvl(items, "breakage")
        mesh = lvl(items, "mesh")
        damage_score[comp] = max((d.z for d in items if d.role in ("impulse", "modulation")),
                                 default=0.0)
        if imp or mod >= Severity.WARNING:
            if imp >= Severity.WARNING and brk >= Severity.WARNING:
                title = "İlerlemiş Diş Hasarı / Kırık"
                rec = "Dişli sökülerek gözle kontrol edilmeli; kullanım durdurulmalı."
            elif imp:
                title = "Lokal Diş Hasarı (çatlak / kırık başlangıcı)"
                rec = "İlgili dişlinin diş dibi bölgesi endoskop ile kontrol edilmeli."
            else:
                title = "Modülasyon Artışı (eksantriklik / lokal hasar şüphesi)"
                rec = "Dişli salgısı ve yatak boşluğu kontrol edilmeli."
            sev = max(imp, mod, brk if imp else Severity.OK)
            ev = evidence(items, "impulse", "breakage", "modulation")
            n_roles = sum(1 for x in (imp, mod, brk) if x)
            findings.append(Finding(
                code="REF-GEAR", title=title, component=comp, severity=sev,
                evidence=ev, recommendation=rec,
                confidence=min(1.0, 0.35 + 0.25 * n_roles),
            ))
        elif mesh:
            wear.append((mesh, comp, evidence(items, "mesh")))

    if wear:
        if gb.gmf_degenerate:
            sev = max(w[0] for w in wear)
            ev = max(wear, key=lambda w: w[0])[2]
            findings.append(Finding(
                code="REF-WEAR", title="Kavrama Genliği Artışı (aşınma / yük / yağlama)",
                component="Kavrama bölgesi (GMF tüm dişlilerde ortak)", severity=sev,
                evidence=ev + ["Kavrama frekansları çakıştığı için dişli ayrımı yapılamaz."],
                recommendation="Diş yüzeyleri ve yağ durumu kontrol edilmeli; "
                               "yük koşulunun referansla aynı olduğundan emin olunmalı.",
                confidence=0.6,
            ))
        else:
            for sev, comp, ev in wear:
                findings.append(Finding(
                    code="REF-WEAR", title="Diş Yüzeyi Aşınması / Kavrama Genliği Artışı",
                    component=comp, severity=sev, evidence=ev,
                    recommendation="Diş yüzeyleri ve yağ durumu kontrol edilmeli.",
                    confidence=0.6,
                ))

    for sh in gb.shafts:
        items = by_comp.get(sh.key, [])
        if not items:
            continue
        comp = sh.name
        one = lvl(items, "shaft1x")
        mis = max(lvl(items, "shaft2x"), lvl(items, "axial"))
        if mis:
            findings.append(Finding(
                code="REF-MISALIGN", title="Şaft Kaçıklığı / Eğiklik",
                component=comp, severity=mis,
                evidence=evidence(items, "shaft2x", "axial", "shaft1x"),
                recommendation="Kaplin ve yatak hizası kontrol edilmeli.",
                confidence=0.7 if one else 0.55,
            ))
        elif one:
            findings.append(Finding(
                code="REF-UNBALANCE", title="Şaft Balanssızlığı",
                component=comp, severity=one, evidence=evidence(items, "shaft1x"),
                recommendation="Şaft üzerindeki dönen kütleler ve balans kontrol edilmeli.",
                confidence=0.6,
            ))

    overall = by_comp.get("overall", [])
    gen = lvl(overall, "level")
    if gen:
        # başka bulgu varsa genel artış onun sonucu olabilir -> izle düzeyine çek
        sev = gen if not findings else min(gen, Severity.WATCH)
        findings.append(Finding(
            code="REF-LEVEL", title="Genel Titreşim Seviyesi Artışı",
            component="Genel (birincil kanal)", severity=sev,
            evidence=evidence(overall, "level"),
            recommendation="Sensör montajı ve test koşulları (yük, devir) referansla "
                           "aynı mı kontrol edilmeli.",
            confidence=0.4,
        ))

    # TSA sızıntısı: güçlü bir dişli hasarı komşu dişlilerde de iz bırakır
    gear_f = [f for f in findings if f.code == "REF-GEAR"]
    if len(gear_f) > 1:
        leader = max(gear_f, key=lambda f: damage_score.get(f.component, 0.0))
        lead_score = damage_score.get(leader.component, 0.0)
        for f in gear_f:
            if f is leader:
                continue
            if damage_score.get(f.component, 0.0) < st.crosstalk_ratio * lead_score:
                f.severity = max(Severity.WATCH, f.severity - 1)
                f.confidence *= 0.5
                f.evidence.append(f"{leader.component} çok daha güçlü sapma gösteriyor; "
                                  f"bu bulgu büyük olasılıkla onun yansıması")

    findings.sort(key=lambda f: (-f.severity, -f.confidence))
    return DiagnosticReport(
        findings=findings,
        health_score=RuleEngine._health_score(findings),
        overall_severity=max((f.severity for f in findings), default=Severity.OK),
        notes=notes,
    )


# --------------------------------------------------------------------------
# Referanssız (mutlak eşikli) kayıt özeti
# --------------------------------------------------------------------------


class AbsoluteSummary:
    """Blok raporlarını kayıt düzeyinde özetler (referans yokken kullanılır).

    Bir bulgu, blokların en az yarısında UYARI/ALARM düzeyinde görüldüyse
    raporlanır; %20-50 arasında görüldüyse İZLE düzeyine çekilir.
    """

    def __init__(self) -> None:
        self.n = 0
        self._hits: Dict[Tuple[str, str], int] = {}
        self._worst: Dict[Tuple[str, str], Finding] = {}

    def add(self, report: Optional[DiagnosticReport]) -> None:
        if report is None:
            return
        self.n += 1
        for f in report.findings:
            if f.severity < Severity.WARNING:
                continue
            key = (f.code, f.component)
            self._hits[key] = self._hits.get(key, 0) + 1
            cur = self._worst.get(key)
            if cur is None or f.severity > cur.severity:
                self._worst[key] = f

    def report(self) -> DiagnosticReport:
        findings: List[Finding] = []
        for key, hits in self._hits.items():
            frac = hits / max(self.n, 1)
            if frac < 0.2:
                continue
            src = self._worst[key]
            f = Finding(code=src.code, title=src.title, component=src.component,
                        severity=src.severity if frac >= 0.5 else Severity.WATCH,
                        evidence=list(src.evidence[:4]) +
                        [f"blokların %{frac * 100:.0f}'inde görüldü"],
                        recommendation=src.recommendation,
                        confidence=src.confidence * frac)
            findings.append(f)
        findings.sort(key=lambda f: (-f.severity, -f.confidence))
        notes = [f"{self.n} blok mutlak eşiklerle değerlendirildi. Referans "
                 f"tanımlanmadığı için motor kaynaklı titreşimler arıza sanılabilir; "
                 f"sağlam ünitelerden referans oluşturulması önerilir."]
        return DiagnosticReport(
            findings=findings,
            health_score=RuleEngine._health_score(findings),
            overall_severity=max((f.severity for f in findings), default=Severity.OK),
            notes=notes,
        )


# --------------------------------------------------------------------------
# Tüm kaydın analizi (CLI + arayüz ortak giriş noktası)
# --------------------------------------------------------------------------


@dataclass
class RecordingAnalysis:
    fingerprint: Fingerprint
    absolute: DiagnosticReport
    n_blocks: int
    channel: str
    completed: bool = True


def analyze_recording(
    source,
    profile,
    config: Optional[AppConfig] = None,
    *,
    name: str = "kayıt",
    channel: Optional[str] = None,
    on_result: Optional[Callable[[object], None]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> RecordingAnalysis:
    """Kaydın tamamını analiz eder; parmak izi + referanssız özet döndürür."""
    from .pipeline import DiagnosticPipeline

    cfg = config or AppConfig()
    pipe = DiagnosticPipeline(source, profile, cfg, primary_channel=channel)
    if pipe.n_blocks == 0:
        raise ValueError("Analiz edilecek blok yok: kayıt çok kısa veya devir çok düşük.")
    gb = cfg.gearbox
    builder = FingerprintBuilder(
        name, pipe.primary_channel, cfg.analysis.speed_bin_pct,
        spectrum_max_order=gb.max_order * (cfg.analysis.mesh_harmonics + 0.5),
        source=str(getattr(source, "path", "")),
    )
    summary = AbsoluteSummary()
    completed = True
    for i in range(pipe.n_blocks):
        if should_stop is not None and should_stop():
            completed = False
            break
        res = pipe.analyze(i)
        builder.add(res)
        summary.add(res.report)
        if on_result is not None:
            on_result(res)
        if on_progress is not None:
            on_progress(i + 1, pipe.n_blocks)
    return RecordingAnalysis(
        fingerprint=builder.finalize(), absolute=summary.report(),
        n_blocks=builder.n_blocks, channel=pipe.primary_channel, completed=completed,
    )
