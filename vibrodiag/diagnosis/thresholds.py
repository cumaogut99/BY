"""Kural motoru eşik değerleri.

Tüm eşikler açıkça tanımlanmış, dışarıdan JSON ile değiştirilebilir sabitlerdir.
Varsayılanlar literatürdeki sağlıklı dişli davranışına dayanır:
  FM4  ~ 3    (Gauss)      -> 4.5 üstü lokal hasar şüphesi
  M6A  ~ 15                -> 25/60 uyarı/alarm
  M8A  ~ 105               -> 200/800 uyarı/alarm
  NA4* ~ 3                 -> 4/8 uyarı/alarm
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

__all__ = ["Thresholds", "Severity", "SEVERITY_COLORS", "SEVERITY_LABELS"]


class Severity:
    OK = 0
    WATCH = 1
    WARNING = 2
    ALARM = 3

    @staticmethod
    def name(level: int) -> str:
        return SEVERITY_LABELS.get(int(level), "BİLİNMİYOR")


SEVERITY_LABELS = {
    Severity.OK: "NORMAL",
    Severity.WATCH: "İZLE",
    Severity.WARNING: "UYARI",
    Severity.ALARM: "ALARM",
}

SEVERITY_COLORS = {
    Severity.OK: "#22c55e",       # yeşil
    Severity.WATCH: "#eab308",    # sarı
    Severity.WARNING: "#f97316",  # turuncu
    Severity.ALARM: "#ef4444",    # kırmızı
}


@dataclass
class Thresholds:
    """Kural motoru eşikleri."""

    # --- genel istatistikler ---
    crest_warn: float = 5.0
    crest_alarm: float = 8.0
    kurtosis_warn: float = 4.0
    kurtosis_alarm: float = 6.0
    rms_rise_pct: float = 20.0          # temel çizgiye göre RMS artışı (%)

    # --- dişli indeksleri ---
    fm4_warn: float = 4.5
    fm4_alarm: float = 6.0
    fm4_healthy_band: float = 3.5       # bu değerin altı "dağılmış aşınma" işareti
    # M6A/M8A yüksek dereceli momentlerdir: Gauss gürültüde beklenen değerleri
    # 15 ve 105 olsa da örnek varyansları çok büyüktür. Bu yüzden TEK BAŞINA
    # teşhis tetiklemezler (bkz. R4), yalnızca destekleyici kanıttırlar.
    m6a_warn: float = 40.0
    m6a_alarm: float = 120.0
    m8a_warn: float = 500.0
    m8a_alarm: float = 2000.0
    # NA4* tek blokta doğal olarak dalgalanır (sağlıklı veride 2-5 arası
    # salınım gözlenir); eşikler buna göre ve kalıcılık (persistence)
    # mekanizmasıyla birlikte belirlenmiştir.
    na4_warn: float = 5.0
    na4_alarm: float = 10.0
    fm0_rise_pct: float = 40.0          # FM0'ın temel çizgiye göre artışı
    fm0_alarm_factor: float = 2.0       # FM0 temel çizginin bu katına çıkarsa
    # Mutlak FM0 eşikleri: hata kaydın EN BAŞINDAN beri varsa trend kuralı
    # tetiklenemez; bu eşikler o durumu yakalar. Sağlıklı dişlide FM0 ~2-3'tür,
    # makineye göre kalibre edilmelidir.
    fm0_abs_warn: float = 5.0
    fm0_abs_alarm: float = 8.0
    slf_warn: float = 0.30
    slf_alarm: float = 0.60
    sideband_rise_pct: float = 50.0
    energy_ratio_warn: float = 0.35
    gmf_rise_pct: float = 25.0          # GMF genliğinin trend artışı

    # --- şaft kuralları ---
    unbalance_ratio: float = 0.60       # 1x genliği / toplam RMS
    unbalance_alarm_ratio: float = 0.75
    misalign_2x_ratio: float = 0.50     # 2x / 1x
    misalign_alarm_ratio: float = 1.00
    misalign_axial_ratio: float = 0.50  # eksenel 1x / radyal 1x

    # --- zarf spektrumu ---
    envelope_dominance: float = 0.35    # ilgili f_rot tepesi / zarf toplam tepe
    envelope_alarm_dominance: float = 0.55
    sk_impulsive: float = 3.0           # spectral kurtosis darbelilik eşiği

    # --- dişli ayrımı ---
    # TSA, senkron olmayan darbeleri ~1/sqrt(N) oranında bastırır; tam
    # yok etmez. Bu yüzden GÜÇLÜ bir lokal hasar, komşu dişlilerin TSA'sında
    # da zayıf bir iz bırakır. Lider dişlinin hasar skorunun bu oranından
    # düşük kalan bulgular "sızıntı" kabul edilip bir kademe düşürülür.
    crosstalk_ratio: float = 0.5

    # --- genel ---
    min_blocks_for_trend: int = 5
    # Kalıcılık (persistence): bir bulgu tam şiddetiyle raporlanmadan önce
    # son `persist_window` bloğun en az `persist_min_hits` tanesinde görülmelidir.
    # Tek bloktaki istatistiksel sıçramaların alarm üretmesini engeller.
    persist_window: int = 5
    persist_min_hits: int = 3

    def to_dict(self) -> Mapping[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, float]) -> "Thresholds":
        known = {f for f in cls().to_dict()}
        return cls(**{k: float(v) for k, v in d.items() if k in known})

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(dict(self.to_dict()), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Thresholds":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


DEFAULT_THRESHOLDS = Thresholds()
