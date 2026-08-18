"""Dişli kutusu mimarisi, kinematik konfigürasyon ve analiz ayarları.

Bu modül uygulamanın tek "gerçek kaynağı"dır (single source of truth):
diş sayıları, şaft zinciri, örnekleme frekansı ve analiz blok ayarları
buradan gelir. Tüm hesaplama modülleri bu veri sınıflarını tüketir.

Makine öğrenmesi kullanılmaz; her şey deterministik kinematik + sinyal işleme.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Tuple

# --------------------------------------------------------------------------
# Temel yapı taşları
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Shaft:
    """Bir mil (şaft)."""

    key: str            # "S1"
    name: str           # "Krank Mili"
    ratio: float        # f_rot_shaft / f_rot_input  (giriş miline göre order)
    axis_role: str = "radial"   # bilgi amaçlı


@dataclass(frozen=True)
class Gear:
    """Bir mil üzerindeki dişli."""

    key: str            # "Z1"
    name: str           # "Krank Dişlisi"
    shaft: str          # bağlı olduğu şaft key
    teeth: int


@dataclass(frozen=True)
class Mesh:
    """İki dişlinin kavrama (mesh) kademesi."""

    key: str            # "GMF1"
    name: str           # "Kademe 1 (Z1-Z2)"
    pinion: str         # sürücü dişli key
    wheel: str          # sürülen dişli key


# --------------------------------------------------------------------------
# Dişli kutusu konfigürasyonu
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GearboxConfig:
    """Krank -> Ara Mil -> Pervane Şaftı dişli kutusu.

    Diş sayıları:
        Z1  = 29  (Krank mili dişlisi,   S1)
        Z2  = 31  (Ara mil dişlisi,      S2)  -> Kademe 1 kavraması Z1-Z2
        Z2B = 31  (Ara mil çıkış pinyonu, S2) -> Kademe 2 kavraması Z2B-Z3
        Z3  = 49  (Pervane şaftı dişlisi, S3)

    NOT (kinematik tutarlılık):
        Kullanıcı şartnamesinde f_rot3 = f_rot1 * (29/49) verilmiştir. Bu oran
        ancak ara milin ikinci kademe pinyonu 31 dişli ise sağlanır
        (Z2B = 31, yani klasik "idler / ara dişli" düzeni). Bu düzende
        GMF2 = f_rot2 * 31 = f_rot3 * 49 = GMF1 olur; yani iki kademenin
        kavrama frekansı ÇAKIŞIR (ara dişli düzeninin bilinen bir özelliği).

        Şartnamedeki "GMF2 = f_rot2 * 49" ifadesi ancak ara mil üzerindeki
        çıkış pinyonu 49 dişli ise geçerlidir; o durumda f_rot3 oranı da
        değişir. Bu belirsizliği kapatmak için ikinci kademe pinyon diş sayısı
        `stage2_pinion_teeth` alanı ile serbest bırakılmıştır (varsayılan 31).
        `gmf_degenerate` özelliği iki kademenin çakışıp çakışmadığını bildirir;
        çakışma varsa teşhis motoru hangi dişlinin hatalı olduğunu TSA ve
        yan bant aralığı (f_rot1 / f_rot2 / f_rot3) üzerinden ayırt eder.
    """

    name: str = "Krank -> Ara Mil -> Pervane Dişli Kutusu"
    z1_teeth: int = 29
    z2_teeth: int = 31
    z3_teeth: int = 49
    stage2_pinion_teeth: int = 31   # ara mil çıkış pinyonu (idler düzeni: 31)

    # --- türetilmiş yapılar -------------------------------------------------
    @property
    def shafts(self) -> Tuple[Shaft, ...]:
        r1 = 1.0
        r2 = r1 * self.z1_teeth / self.z2_teeth
        r3 = r2 * self.stage2_pinion_teeth / self.z3_teeth
        return (
            Shaft("S1", "Krank Mili", r1),
            Shaft("S2", "Ara Mil", r2),
            Shaft("S3", "Pervane Şaftı", r3),
        )

    @property
    def is_idler(self) -> bool:
        """Ara mildeki tek dişli her iki kademeye de mi giriyor? (idler düzeni)"""
        return self.stage2_pinion_teeth == self.z2_teeth

    @property
    def gears(self) -> Tuple[Gear, ...]:
        if self.is_idler:
            # Tek fiziksel dişli iki kademede birden çalışır; ayrı bir
            # "çıkış pinyonu" tanımlamak aynı dişliyi iki kez raporlar.
            return (
                Gear("Z1", "Krank Dişlisi", "S1", self.z1_teeth),
                Gear("Z2", "Ara Mil Dişlisi (ara dişli)", "S2", self.z2_teeth),
                Gear("Z3", "Pervane Şaftı Dişlisi", "S3", self.z3_teeth),
            )
        return (
            Gear("Z1", "Krank Dişlisi", "S1", self.z1_teeth),
            Gear("Z2", "Ara Mil Dişlisi", "S2", self.z2_teeth),
            Gear("Z2B", "Ara Mil Çıkış Pinyonu", "S2", self.stage2_pinion_teeth),
            Gear("Z3", "Pervane Şaftı Dişlisi", "S3", self.z3_teeth),
        )

    @property
    def meshes(self) -> Tuple[Mesh, ...]:
        stage2_pinion = "Z2" if self.is_idler else "Z2B"
        return (
            Mesh("GMF1", "Kademe 1 (Z1-Z2)", "Z1", "Z2"),
            Mesh("GMF2", f"Kademe 2 ({stage2_pinion}-Z3)", stage2_pinion, "Z3"),
        )

    # --- yardımcı erişimciler ----------------------------------------------
    def shaft(self, key: str) -> Shaft:
        for s in self.shafts:
            if s.key == key:
                return s
        raise KeyError(f"Bilinmeyen şaft: {key}")

    def gear(self, key: str) -> Gear:
        for g in self.gears:
            if g.key == key:
                return g
        raise KeyError(f"Bilinmeyen dişli: {key}")

    def mesh(self, key: str) -> Mesh:
        for m in self.meshes:
            if m.key == key:
                return m
        raise KeyError(f"Bilinmeyen kavrama: {key}")

    def shaft_ratio(self, key: str) -> float:
        """Şaftın giriş miline (krank) göre devir oranı."""
        return self.shaft(key).ratio

    def gears_on_shaft(self, shaft_key: str) -> Tuple[Gear, ...]:
        return tuple(g for g in self.gears if g.shaft == shaft_key)

    def mesh_order(self, mesh_key: str) -> float:
        """Kavrama frekansının krank order cinsinden değeri."""
        m = self.mesh(mesh_key)
        pinion = self.gear(m.pinion)
        return self.shaft_ratio(pinion.shaft) * pinion.teeth

    @property
    def gmf_degenerate(self) -> bool:
        """İki kademenin kavrama frekansı çakışıyor mu? (idler düzeni)"""
        o1 = self.mesh_order("GMF1")
        o2 = self.mesh_order("GMF2")
        return abs(o1 - o2) < 1e-9 * max(o1, o2)

    @property
    def max_order(self) -> float:
        """İlgi duyulan en yüksek krank order'ı (kavrama harmonikleri dahil)."""
        return max(self.mesh_order(m.key) for m in self.meshes)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "z1_teeth": self.z1_teeth,
            "z2_teeth": self.z2_teeth,
            "z3_teeth": self.z3_teeth,
            "stage2_pinion_teeth": self.stage2_pinion_teeth,
        }


# --------------------------------------------------------------------------
# Edinim (acquisition) ve analiz ayarları
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AcquisitionConfig:
    """İvmeölçer edinim ayarları."""

    sample_rate: float = 10_000.0          # Hz
    channels: Tuple[str, ...] = ("X", "Y", "Z")
    radial_channels: Tuple[str, ...] = ("X", "Y")   # radyal eksenler
    axial_channels: Tuple[str, ...] = ("Z",)        # eksenel eksen
    units: str = "g"

    def channel_index(self, name: str) -> int:
        return self.channels.index(name)


@dataclass(frozen=True)
class AnalysisConfig:
    """Blok tabanlı analiz ayarları (bellek güvenli akış işleme)."""

    revs_per_block: int = 32          # blok başına krank turu
    block_overlap: float = 0.0        # 0..0.9 blok örtüşmesi
    samples_per_rev: int = 512        # açısal yeniden örnekleme çözünürlüğü
    mesh_harmonics: int = 3           # dikkate alınan GMF harmonik sayısı
    shaft_harmonics: int = 6          # dikkate alınan f_rot harmonik sayısı
    sideband_count: int = 3           # GMF çevresinde bakılan yan bant sayısı
    resample_kind: str = "cubic"      # "cubic" | "linear"
    antialias: bool = True            # açısal örneklemeden önce alçak geçiren
    kurtogram_max_level: int = 7      # STFT tabanlı kurtogram derinlik
    kurtogram_min_bw_orders: float = 10.0  # asgari demodülasyon bandı (f_rot1 katı)
    envelope_max_order: float = 20.0  # zarf spektrumunda gösterilen max order
    max_plot_points: int = 8000       # UI'ya gönderilen max nokta (decimation)
    min_rpm: float = 20.0             # bunun altındaki devirler analiz dışı
    speed_bin_pct: float = 10.0       # trend/temel çizgi hız kovası genişliği (%)
    detrend: bool = True

    def validate(self) -> None:
        if not (0.0 <= self.block_overlap < 0.95):
            raise ValueError("block_overlap 0..0.95 aralığında olmalı")
        if self.revs_per_block < 4:
            raise ValueError("revs_per_block >= 4 olmalı")
        if self.samples_per_rev < 32 or (self.samples_per_rev & (self.samples_per_rev - 1)):
            raise ValueError("samples_per_rev 2'nin kuvveti ve >= 32 olmalı")
        if self.resample_kind not in ("cubic", "linear"):
            raise ValueError("resample_kind 'cubic' veya 'linear' olmalı")


@dataclass
class AppConfig:
    """Uygulamanın tüm konfigürasyonu."""

    gearbox: GearboxConfig = field(default_factory=GearboxConfig)
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".vibrodiag" / "cache")

    def validate(self) -> None:
        self.analysis.validate()
        if self.acquisition.sample_rate <= 0:
            raise ValueError("sample_rate > 0 olmalı")

    # --- kalıcılık ----------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "gearbox": self.gearbox.to_dict(),
            "acquisition": {
                "sample_rate": self.acquisition.sample_rate,
                "channels": list(self.acquisition.channels),
                "radial_channels": list(self.acquisition.radial_channels),
                "axial_channels": list(self.acquisition.axial_channels),
                "units": self.acquisition.units,
            },
            "analysis": {
                k: getattr(self.analysis, k)
                for k in (
                    "revs_per_block", "block_overlap", "samples_per_rev",
                    "mesh_harmonics", "shaft_harmonics", "sideband_count",
                    "resample_kind", "antialias", "kurtogram_max_level",
                    "kurtogram_min_bw_orders",
                    "envelope_max_order", "max_plot_points", "min_rpm",
                    "speed_bin_pct", "detrend",
                )
            },
            "cache_dir": str(self.cache_dir),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AppConfig":
        cfg = cls()
        if "gearbox" in data:
            cfg.gearbox = GearboxConfig(**dict(data["gearbox"]))  # type: ignore[arg-type]
        if "acquisition" in data:
            acq = dict(data["acquisition"])  # type: ignore[arg-type]
            for key in ("channels", "radial_channels", "axial_channels"):
                if key in acq:
                    acq[key] = tuple(acq[key])
            cfg.acquisition = AcquisitionConfig(**acq)
        if "analysis" in data:
            cfg.analysis = AnalysisConfig(**dict(data["analysis"]))  # type: ignore[arg-type]
        if "cache_dir" in data:
            cfg.cache_dir = Path(str(data["cache_dir"]))
        cfg.validate()
        return cfg

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "AppConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


DEFAULT_CONFIG = AppConfig()
