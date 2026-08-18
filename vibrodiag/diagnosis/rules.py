"""Kural Tabanlı Çıkarım Motoru (Deterministic Expert System).

Makine öğrenmesi YOKTUR. Her teşhis, açıkça yazılmış eşik/kombinasyon
kurallarından üretilir ve üretilen her bulgu "neden" (kanıt) listesi taşır.

Kural setleri:
  R1  Şaft Balanssızlığı (Unbalance)
  R2  Şaft Eğikliği / Kaçıklık (Misalignment)
  R3  Genel Diş Yüzeyi Aşınması (Distributed Wear / Pitting)
  R4  Lokal Diş Çatlağı / Erken Hasar
  R5  İlerlemiş Diş Kırığı / Kopma
  R6  Genel darbelilik / mekanik gevşeklik uyarısı (destekleyici)

HANGİ DİŞLİ? sorusunun cevabı:
  Her dişlinin indeksleri, o dişlinin bağlı olduğu şaftın TSA sinyalinden
  hesaplanır. TSA, o şaftla senkron olmayan her şeyi bastırdığı için
  indeksler doğrudan ilgili dişliyi işaret eder. Ek doğrulama:
  GMF çevresindeki yan bant ARALIĞI (f_rot1 / f_rot2 / f_rot3) ve zarf
  spektrumundaki baskın dönüş frekansı.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..indicators import GearIndicators, Trend
from ..kinematics import KinematicState
from .thresholds import DEFAULT_THRESHOLDS, SEVERITY_COLORS, Severity, Thresholds

__all__ = [
    "Finding", "DiagnosticReport", "GearEvidence", "ShaftEvidence",
    "DiagnosticInput", "RuleEngine", "FindingStabilizer",
]


# --------------------------------------------------------------------------
# Kanıt (evidence) yapıları
# --------------------------------------------------------------------------


@dataclass
class GearEvidence:
    """Tek bir dişli için kural motoru girdisi."""

    gear_key: str
    gear_name: str
    shaft_key: str
    shaft_name: str
    teeth: int
    mesh_key: str
    indicators: GearIndicators
    trends: Dict[str, Trend] = field(default_factory=dict)
    envelope_shaft_peak: float = 0.0     # zarf spektrumunda o şaftın f_rot tepesi
    envelope_peak_ratio: float = 0.0     # tepe / zarf spektrum maksimumu

    def trend(self, key: str) -> Optional[Trend]:
        return self.trends.get(key)


@dataclass
class ShaftEvidence:
    """Tek bir şaft için kural motoru girdisi (order spektrumundan)."""

    shaft_key: str
    shaft_name: str
    order: float
    amp_1x_radial: float = 0.0
    amp_2x_radial: float = 0.0
    amp_3x_radial: float = 0.0
    amp_1x_axial: float = 0.0
    amp_2x_axial: float = 0.0
    radial_rms: float = 0.0
    axial_rms: float = 0.0

    @property
    def ratio_1x(self) -> float:
        return self.amp_1x_radial / self.radial_rms if self.radial_rms > 1e-12 else 0.0

    @property
    def ratio_2x_1x(self) -> float:
        return self.amp_2x_radial / self.amp_1x_radial if self.amp_1x_radial > 1e-12 else 0.0

    @property
    def axial_ratio(self) -> float:
        return self.amp_1x_axial / self.amp_1x_radial if self.amp_1x_radial > 1e-12 else 0.0


@dataclass
class DiagnosticInput:
    """Kural motoruna verilen tam kanıt seti (tek blok)."""

    kinematics: KinematicState
    gears: List[GearEvidence] = field(default_factory=list)
    shafts: List[ShaftEvidence] = field(default_factory=list)
    overall_rms: float = 0.0
    overall_crest: float = 0.0
    overall_kurtosis: float = 0.0
    rms_trend: Optional[Trend] = None
    spectral_kurtosis_max: float = 0.0
    envelope_band: Tuple[float, float] = (0.0, 0.0)
    gmf_degenerate: bool = False
    n_blocks_seen: int = 0
    steady_speed: bool = True
    speed_bin_label: str = ""        # mevcut çalışma noktası (devir kovası)
    blocks_in_speed_bin: int = 0     # bu çalışma noktasında görülen blok sayısı


# --------------------------------------------------------------------------
# Bulgu / rapor
# --------------------------------------------------------------------------


@dataclass
class Finding:
    """Tek bir teşhis bulgusu."""

    code: str
    title: str
    component: str                  # "Krank Dişlisi (Z=29)" gibi
    severity: int
    evidence: List[str] = field(default_factory=list)
    recommendation: str = ""
    confidence: float = 0.0         # 0..1 - kaç kanıt kuralı doğrulandı

    @property
    def severity_label(self) -> str:
        return Severity.name(self.severity)

    @property
    def color(self) -> str:
        return SEVERITY_COLORS[self.severity]

    def as_text(self) -> str:
        head = f"DURUM: {self.severity_label} - {self.component}: {self.title}"
        why = " | ".join(self.evidence)
        line = f"{head}\n  Neden: {why}"
        if self.recommendation:
            line += f"\n  Öneri: {self.recommendation}"
        return line

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["severity_label"] = self.severity_label
        return d


@dataclass
class DiagnosticReport:
    """Bir bloğun tüm teşhis sonucu."""

    findings: List[Finding] = field(default_factory=list)
    health_score: float = 100.0
    overall_severity: int = Severity.OK
    notes: List[str] = field(default_factory=list)

    @property
    def severity_label(self) -> str:
        return Severity.name(self.overall_severity)

    @property
    def color(self) -> str:
        return SEVERITY_COLORS[self.overall_severity]

    def worst_by_component(self) -> Dict[str, Finding]:
        out: Dict[str, Finding] = {}
        for f in self.findings:
            cur = out.get(f.component)
            if cur is None or f.severity > cur.severity:
                out[f.component] = f
        return out

    def as_text(self) -> str:
        if not self.findings:
            body = "DURUM: NORMAL - Tüm indeksler eşiklerin altında, belirgin hasar bulgusu yok."
        else:
            body = "\n\n".join(f.as_text() for f in self.findings)
        head = f"GENEL DURUM: {self.severity_label}  (Sağlık skoru: {self.health_score:.0f}/100)"
        tail = ("\n\nNOT: " + " ".join(self.notes)) if self.notes else ""
        return f"{head}\n{'-' * 60}\n{body}{tail}"


# --------------------------------------------------------------------------
# Kural motoru
# --------------------------------------------------------------------------


class RuleEngine:
    """Eşik ve kombinasyon kurallarını uygulayan deterministik motor."""

    def __init__(self, thresholds: Optional[Thresholds] = None):
        self.th = thresholds or DEFAULT_THRESHOLDS

    # --- yardımcılar --------------------------------------------------------
    @staticmethod
    def _level(value: float, warn: float, alarm: float) -> int:
        if value >= alarm:
            return Severity.ALARM
        if value >= warn:
            return Severity.WARNING
        if value >= 0.8 * warn:
            return Severity.WATCH
        return Severity.OK

    @staticmethod
    def _rising(trend: Optional[Trend], pct: float) -> bool:
        return trend is not None and trend.n >= 3 and trend.pct_change >= pct and trend.slope > 0

    # --- ana giriş ----------------------------------------------------------
    def evaluate(self, data: DiagnosticInput) -> DiagnosticReport:
        findings: List[Finding] = []
        notes: List[str] = []

        for sh in data.shafts:
            findings.extend(self._rule_unbalance(sh))
            findings.extend(self._rule_misalignment(sh))

        findings.extend(self._rule_wear(data))

        for g in data.gears:
            findings.extend(self._rule_local_crack(g, data))
            findings.extend(self._rule_tooth_breakage(g, data))

        findings.extend(self._rule_global_impulsive(data))
        self._resolve_gear_crosstalk(findings, data)

        if data.gmf_degenerate:
            notes.append(
                "Kademe 1 ve Kademe 2 kavrama frekansları çakışıyor (ara dişli düzeni); "
                "dişli ayrımı TSA ve yan bant aralığı (f_rot1/f_rot2/f_rot3) ile yapılmıştır."
            )
        if not data.steady_speed:
            notes.append("Blok içinde devir kararsız; order takibi uygulandı, "
                         "genlikler yine de temkinli yorumlanmalıdır.")
        if data.speed_bin_label and data.blocks_in_speed_bin < self.th.min_blocks_for_trend:
            notes.append(
                f"Bu çalışma noktasında ({data.speed_bin_label}) yalnızca "
                f"{data.blocks_in_speed_bin} blok birikti. Trend ve NA4* temel çizgileri "
                f"hız kovası bazında tutulur; devir taramasında trend kuralları ancak "
                f"aynı devir aralığına yeterince blok düştüğünde devreye girer."
            )
        elif data.n_blocks_seen < self.th.min_blocks_for_trend:
            notes.append(
                f"Trend kuralları için en az {self.th.min_blocks_for_trend} blok gerekir "
                f"(şu an {data.n_blocks_seen}); aşınma/ilerleme kuralları kısıtlı çalışıyor."
            )

        findings.sort(key=lambda f: (-f.severity, -f.confidence))
        overall = max((f.severity for f in findings), default=Severity.OK)
        return DiagnosticReport(
            findings=findings,
            health_score=self._health_score(findings),
            overall_severity=overall,
            notes=notes,
        )

    # --- R1: Balanssızlık ---------------------------------------------------
    def _rule_unbalance(self, sh: ShaftEvidence) -> List[Finding]:
        r = sh.ratio_1x
        if r < self.th.unbalance_ratio:
            return []
        # 2x bileşeni baskınsa tablo kaçıklık tablosudur; R2 zaten raporlar.
        # Aynı olayı iki ayrı arıza gibi göstermemek için burada susulur.
        if sh.ratio_2x_1x >= self.th.misalign_2x_ratio:
            return []
        sev = Severity.ALARM if r >= self.th.unbalance_alarm_ratio else Severity.WARNING
        ev = [
            f"Radyal 1x f_rot genliği toplam RMS'in %{r * 100:.0f}'i "
            f"(eşik %{self.th.unbalance_ratio * 100:.0f})",
            f"1x = {sh.amp_1x_radial:.4g}, radyal RMS = {sh.radial_rms:.4g}",
        ]
        if sh.ratio_2x_1x < 0.3:
            ev.append(f"2x/1x = {sh.ratio_2x_1x:.2f} (< 0.30) -> saf balanssızlık profili")
        conf = min(1.0, 0.5 + 0.5 * (r - self.th.unbalance_ratio) /
                   max(1e-6, 1.0 - self.th.unbalance_ratio))
        return [Finding(
            code="R1_UNBALANCE",
            title="Şaft Balanssızlığı (Unbalance)",
            component=f"{sh.shaft_name}",
            severity=sev,
            evidence=ev,
            recommendation="Rotor balans kontrolü yapılmalı; kaplin ve rotor üzerindeki "
                           "birikinti/aşınma incelenmeli.",
            confidence=conf,
        )]

    # --- R2: Kaçıklık -------------------------------------------------------
    def _rule_misalignment(self, sh: ShaftEvidence) -> List[Finding]:
        r2 = sh.ratio_2x_1x
        axial = sh.axial_ratio
        hits: List[str] = []
        sev = Severity.OK
        if r2 >= self.th.misalign_2x_ratio:
            sev = max(sev, Severity.ALARM if r2 >= self.th.misalign_alarm_ratio
                      else Severity.WARNING)
            hits.append(f"2x/1x = {r2:.2f} (eşik {self.th.misalign_2x_ratio:.2f}) "
                        f"-> 2x f_rot baskın")
        if axial >= self.th.misalign_axial_ratio and sh.amp_1x_axial > 0:
            sev = max(sev, Severity.WARNING)
            hits.append(f"Eksenel/Radyal 1x oranı = {axial:.2f} "
                        f"(eşik {self.th.misalign_axial_ratio:.2f}) -> eksenel bileşen yüksek")
        if sev == Severity.OK or not hits:
            return []
        return [Finding(
            code="R2_MISALIGNMENT",
            title="Şaft Eğikliği / Kaçıklık (Misalignment)",
            component=f"{sh.shaft_name}",
            severity=sev,
            evidence=hits + [f"1x = {sh.amp_1x_radial:.4g}, 2x = {sh.amp_2x_radial:.4g}"],
            recommendation="Kaplin/yatak hizalaması lazerle kontrol edilmeli; "
                           "montaj ayak gevşekliği ve yatak boşluğu gözden geçirilmeli.",
            confidence=min(1.0, 0.4 + 0.3 * len(hits)),
        )]

    # --- R3: Genel diş yüzeyi aşınması (KAVRAMA bazlı) ----------------------
    def _rule_wear(self, data: DiagnosticInput) -> List[Finding]:
        """Dağılmış aşınma bir DİŞLİ değil, bir KAVRAMA (mesh) olgusudur.

        GMF genliği kavramanın her iki dişlisinin TSA'sında birden görülür;
        dişli başına ayrı bulgu üretmek aynı olayı çoğaltır. Bu yüzden kural
        kavrama başına bir kez çalışır ve bulgu, kavramaya giren dişli çiftini
        birlikte adlandırır. Ayrım (hangi dişli) ancak lokal hasar
        indeksleriyle (R4/R5) mümkündür; dağılmış aşınmada iki dişli de
        aynı temas yüzeyini paylaşır.
        """
        gb = data.kinematics.gearbox
        by_gear = {g.gear_key: g for g in data.gears}
        th = self.th
        candidates: List[Tuple[str, str, GearEvidence]] = []

        for mesh in gb.meshes:
            ev_gear = by_gear.get(mesh.pinion) or by_gear.get(mesh.wheel)
            if ev_gear is None:
                continue
            pinion, wheel = gb.gear(mesh.pinion), gb.gear(mesh.wheel)
            label = f"{mesh.name} kavraması [Z={pinion.teeth} <-> Z={wheel.teeth}]"
            candidates.append((mesh.key, label, ev_gear))

        # kavrama frekansları çakışıyorsa iki kademe ayırt edilemez -> tek bulgu
        if data.gmf_degenerate and len(candidates) > 1:
            teeth = " / ".join(f"Z={gb.gear(g.key).teeth}" for g in gb.gears)
            merged_label = f"Her iki kavrama kademesi [{teeth}]"
            candidates = [("+".join(k for k, _, _ in candidates),
                           merged_label, candidates[0][2])]

        out: List[Finding] = []
        for mesh_key, label, g in candidates:
            ci = g.indicators
            t_gmf = g.trend("gmf_amplitude")
            t_rms = g.trend("rms")
            gmf_rising = self._rising(t_gmf, th.gmf_rise_pct)
            rms_rising = self._rising(t_rms, th.rms_rise_pct)
            fm4_flat = ci.fm4 <= th.fm4_healthy_band
            if not (gmf_rising and fm4_flat) or t_gmf is None:
                continue
            ev = [f"GMF genliği temel çizgiye göre %{t_gmf.pct_change:+.0f} arttı "
                  f"({t_gmf.baseline:.4g} -> {t_gmf.current:.4g})"]
            if rms_rising and t_rms is not None:
                ev.append(f"TSA RMS %{t_rms.pct_change:+.0f} arttı")
            ev.append(f"FM4 = {ci.fm4:.2f} (~3 civarı) -> lokal darbe YOK, "
                      f"hasar diş yüzeyine dağılmış")
            if data.gmf_degenerate:
                ev.append("İki kademenin kavrama frekansı çakıştığı için aşınmanın "
                          "hangi kademede olduğu GMF genliğinden ayırt edilemez")
            sev = (Severity.WARNING
                   if (rms_rising and t_gmf.pct_change > 2 * th.gmf_rise_pct)
                   else Severity.WATCH)
            out.append(Finding(
                code="R3_DISTRIBUTED_WEAR",
                title="Genel Diş Yüzeyi Aşınması / Pitting (dağılmış)",
                component=label,
                severity=sev,
                evidence=ev,
                recommendation="Yağ analizi ve diş yüzeyi (pitting/scuffing) muayenesi; "
                               "yağlama rejimi ve yük profili gözden geçirilmeli.",
                confidence=0.5 + (0.25 if rms_rising else 0.0),
            ))
        return out

    # --- R4: Lokal diş çatlağı ---------------------------------------------
    def _rule_local_crack(self, g: GearEvidence, data: DiagnosticInput) -> List[Finding]:
        ci = g.indicators
        th = self.th
        hits: List[str] = []
        sev = Severity.OK

        # --- birincil tetikleyiciler: FM4 ve NA4* ---
        # M6A/M8A tek başına tetiklemez: 6./8. dereceden momentlerin örnek
        # varyansı çok yüksektir ve sağlıklı gürültüde de eşik aşabilirler.
        fm4_lvl = self._level(ci.fm4, th.fm4_warn, th.fm4_alarm)
        if fm4_lvl >= Severity.WARNING:
            sev = max(sev, fm4_lvl)
            hits.append(f"FM4 = {ci.fm4:.2f} (eşik > {th.fm4_warn})")
        na4_lvl = self._level(ci.na4_star, th.na4_warn, th.na4_alarm)
        if na4_lvl >= Severity.WARNING:
            sev = max(sev, na4_lvl)
            hits.append(f"NA4* = {ci.na4_star:.2f} (eşik > {th.na4_warn})")

        if not hits:
            return []

        # --- destekleyici kanıtlar (severity'yi bir kademe yükseltebilir) ---
        if ci.m6a >= th.m6a_warn:
            hits.append(f"M6A = {ci.m6a:.1f} (eşik > {th.m6a_warn})")
            if ci.m6a >= th.m6a_alarm:
                sev = max(sev, Severity.ALARM)
        if ci.m8a >= th.m8a_warn:
            hits.append(f"M8A = {ci.m8a:.1f} (eşik > {th.m8a_warn})")
            if ci.m8a >= th.m8a_alarm:
                sev = max(sev, Severity.ALARM)

        # yan bant doğrulaması -> hangi dişli olduğunu pekiştirir
        sb_trend = g.trend("sideband_index")
        if ci.slf >= th.slf_warn:
            hits.append(
                f"GMF çevresinde f_rot({g.shaft_name}) aralıklı yan bantlar: "
                f"SLF = {ci.slf:.2f} (eşik > {th.slf_warn})"
            )
        elif self._rising(sb_trend, th.sideband_rise_pct):
            hits.append(f"Yan bant seviyesi %{sb_trend.pct_change:+.0f} yükseliyor")

        if ci.crest_factor >= th.crest_warn:
            hits.append(f"TSA Crest Factor = {ci.crest_factor:.2f} (darbeli karakter)")

        conf = min(1.0, 0.35 + 0.15 * len(hits))
        return [Finding(
            code="R4_LOCAL_TOOTH_CRACK",
            title="Lokal Diş Çatlağı / Erken Safha Hasar",
            component=f"{g.gear_name} (Z={g.teeth}, {g.mesh_key})",
            severity=sev,
            evidence=hits,
            recommendation="İlgili dişlinin diş dibi bölgesi endoskop/manyetik parçacık ile "
                           "kontrol edilmeli; indeks trendi sıklaştırılarak izlenmeli.",
            confidence=conf,
        )]

    # --- R5: İlerlemiş diş kırığı ------------------------------------------
    def _rule_tooth_breakage(self, g: GearEvidence, data: DiagnosticInput) -> List[Finding]:
        ci = g.indicators
        th = self.th
        t_fm0 = g.trend("fm0")
        fm0_rising = self._rising(t_fm0, th.fm0_rise_pct) or (
            t_fm0 is not None and t_fm0.baseline > 0
            and ci.fm0 >= th.fm0_alarm_factor * t_fm0.baseline
        )
        fm0_abs = ci.fm0 >= th.fm0_abs_warn
        fm0_high = fm0_rising or fm0_abs
        slf_high = ci.slf >= th.slf_alarm
        env_dominant = g.envelope_peak_ratio >= th.envelope_dominance

        score = sum((fm0_high, slf_high, env_dominant))
        if score < 2:
            return []

        ev: List[str] = []
        if fm0_rising and t_fm0 is not None:
            ev.append(f"FM0 = {ci.fm0:.2f} (temel çizgi {t_fm0.baseline:.2f}, "
                      f"%{t_fm0.pct_change:+.0f}) -> TSA tepe-tepe değeri kavrama "
                      f"enerjisine göre fırladı")
        elif fm0_abs:
            ev.append(f"FM0 = {ci.fm0:.2f} (mutlak eşik > {th.fm0_abs_warn}) -> TSA "
                      f"tepe-tepe değeri kavrama enerjisine göre çok yüksek")
        if slf_high:
            ev.append(f"SLF = {ci.slf:.2f} (alarm > {th.slf_alarm}) -> güçlü yan bant "
                      f"modülasyonu")
        if env_dominant:
            ev.append(
                f"Zarf spektrumunda f_rot({g.shaft_name}) baskın: "
                f"tepe oranı {g.envelope_peak_ratio:.2f} "
                f"(eşik {th.envelope_dominance:.2f}), bant "
                f"{data.envelope_band[0]:.0f}-{data.envelope_band[1]:.0f} Hz"
            )
        sev = Severity.WARNING
        if score == 3 or ci.fm0 >= th.fm0_abs_alarm or (
                g.envelope_peak_ratio >= th.envelope_alarm_dominance and slf_high):
            sev = Severity.ALARM
        return [Finding(
            code="R5_TOOTH_BREAKAGE",
            title="İlerlemiş Diş Kırığı / Diş Kopması",
            component=f"{g.gear_name} (Z={g.teeth}, {g.mesh_key})",
            severity=sev,
            evidence=ev,
            recommendation="ACİL: Yük düşürülmeli ve dişli kutusu ilk fırsatta açılarak "
                           "ilgili dişli değiştirilmelidir. Yağ filtresinde metal parçacık "
                           "kontrolü yapılmalı.",
            confidence=min(1.0, 0.4 + 0.2 * score),
        )]

    # --- R6: Genel darbelilik ----------------------------------------------
    def _rule_global_impulsive(self, data: DiagnosticInput) -> List[Finding]:
        th = self.th
        hits: List[str] = []
        sev = Severity.OK
        lvl_c = self._level(data.overall_crest, th.crest_warn, th.crest_alarm)
        if lvl_c >= Severity.WARNING:
            sev = max(sev, lvl_c)
            hits.append(f"Ham sinyal Crest Factor = {data.overall_crest:.2f} "
                        f"(eşik > {th.crest_warn})")
        lvl_k = self._level(data.overall_kurtosis, th.kurtosis_warn, th.kurtosis_alarm)
        if lvl_k >= Severity.WARNING:
            sev = max(sev, lvl_k)
            hits.append(f"Ham sinyal Kurtosis = {data.overall_kurtosis:.2f} "
                        f"(eşik > {th.kurtosis_warn})")
        if data.spectral_kurtosis_max >= th.sk_impulsive:
            hits.append(
                f"Spectral Kurtosis maks. = {data.spectral_kurtosis_max:.2f} "
                f"({data.envelope_band[0]:.0f}-{data.envelope_band[1]:.0f} Hz bandında "
                f"darbeli enerji)"
            )
            sev = max(sev, Severity.WATCH)
        if data.rms_trend is not None and self._rising(data.rms_trend, th.rms_rise_pct):
            hits.append(f"Genel RMS %{data.rms_trend.pct_change:+.0f} yükseliyor")
            sev = max(sev, Severity.WATCH)
        if sev == Severity.OK or not hits:
            return []
        return [Finding(
            code="R6_IMPULSIVE",
            title="Darbeli Titreşim / Genel Seviye Artışı (destekleyici bulgu)",
            component="Dişli Kutusu (genel)",
            severity=sev,
            evidence=hits,
            recommendation="Bulgu tek başına dişliyi işaret etmez; rulman ve mekanik "
                           "gevşeklik de değerlendirilmeli.",
            confidence=0.4,
        )]

    # --- dişli ayrımı: TSA sızıntısını lider dişliye bağla ------------------
    def _resolve_gear_crosstalk(
        self, findings: List[Finding], data: DiagnosticInput
    ) -> None:
        """Birden fazla dişli hasar bildirdiğinde ikincil olanları ayıklar.

        TSA, hedef şaftla senkron olmayan darbeleri ~1/sqrt(N) oranında
        bastırır ama sıfırlamaz. Bu yüzden GÜÇLÜ bir lokal hasar, komşu
        dişlilerin TSA'sında da zayıf bir iz bırakır ve o dişliler için de
        eşik aşılabilir.

        Gerçek hasar, kendi dişlisinde belirgin şekilde EN YÜKSEK indeksleri
        üretir. Bu yüzden hasar skoru lider dişlinin belirli bir oranının
        altında kalan bulgular "sızıntı" olarak işaretlenir, bir kademe
        düşürülür ve gerekçesine liderin adı yazılır. Böylece rapor tek bir
        dişliyi işaret eder, kanıt zinciri de görünür kalır.
        """
        th = self.th
        scores: Dict[str, float] = {}
        names: Dict[str, str] = {}
        for g in data.gears:
            ci = g.indicators
            scores[g.gear_key] = max(
                ci.fm4 / max(th.fm4_warn, 1e-9),
                ci.na4_star / max(th.na4_warn, 1e-9),
                ci.m6a / max(th.m6a_warn, 1e-9),
            )
            names[g.gear_key] = g.gear_name

        gear_findings = [f for f in findings
                         if f.code in ("R4_LOCAL_TOOTH_CRACK", "R5_TOOTH_BREAKAGE")]
        if len(gear_findings) < 2 or not scores:
            return

        leader_key = max(scores, key=lambda k: scores[k])
        leader_score = scores[leader_key]
        if leader_score <= 0:
            return

        for f in gear_findings:
            key = next((g.gear_key for g in data.gears
                        if g.gear_name in f.component), None)
            if key is None or key == leader_key:
                continue
            ratio = scores[key] / leader_score
            if ratio >= th.crosstalk_ratio:
                continue
            f.severity = max(Severity.WATCH, f.severity - 1)
            f.confidence *= 0.5
            f.evidence.append(
                f"Hasar göstergeleri {names[leader_key]} dişlisinde "
                f"{1 / max(ratio, 1e-6):.1f} kat daha yüksek -> bu bulgu büyük olasılıkla "
                f"TSA sızıntısıdır (senkron olmayan darbeler tam bastırılamaz); "
                f"şiddet bir kademe düşürüldü"
            )
        findings.sort(key=lambda x: (-x.severity, -x.confidence))

    # --- sağlık skoru -------------------------------------------------------
    @staticmethod
    def _health_score(findings: Sequence[Finding]) -> float:
        penalty = {Severity.OK: 0.0, Severity.WATCH: 5.0,
                   Severity.WARNING: 20.0, Severity.ALARM: 45.0}
        score = 100.0
        for f in findings:
            score -= penalty[f.severity] * (0.5 + 0.5 * f.confidence)
        return float(np.clip(score, 0.0, 100.0))


# --------------------------------------------------------------------------
# Kalıcılık (persistence) filtresi
# --------------------------------------------------------------------------


class FindingStabilizer:
    """Tek blokta görülen bulguları bir kademe düşürerek yanlış alarmı azaltır.

    Titreşim indekslerinin (özellikle yüksek dereceli momentler ve NA4*)
    blok bazında doğal saçılımı vardır. Gerçek hasar KALICIDIR: ardışık
    bloklarda tekrar eder. Bu filtre, son `window` bloğun en az `min_hits`
    tanesinde görülmeyen bulguları "doğrulama bekleniyor" notuyla bir kademe
    aşağı çeker. Durum yalnızca (kod, bileşen) sayaçlarından ibarettir.
    """

    def __init__(self, window: int = 5, min_hits: int = 3):
        self.window = int(window)
        self.min_hits = int(min_hits)
        self._hist: Dict[Tuple[str, str], List[int]] = {}

    def reset(self) -> None:
        self._hist.clear()

    def apply(self, report: DiagnosticReport) -> DiagnosticReport:
        seen = {(f.code, f.component) for f in report.findings}
        for key in set(self._hist.keys()) | seen:
            h = self._hist.setdefault(key, [])
            h.append(1 if key in seen else 0)
            if len(h) > self.window:
                del h[:-self.window]

        for f in report.findings:
            hits = sum(self._hist.get((f.code, f.component), []))
            if f.severity >= Severity.WARNING and hits < self.min_hits:
                f.severity = max(Severity.WATCH, f.severity - 1)
                f.evidence.append(
                    f"(son {self.window} blokta {hits} kez görüldü; kalıcılık "
                    f"eşiği {self.min_hits} - şiddet bir kademe düşürüldü)"
                )
                f.confidence *= 0.6
        report.findings.sort(key=lambda x: (-x.severity, -x.confidence))
        report.overall_severity = max((f.severity for f in report.findings),
                                      default=Severity.OK)
        report.health_score = RuleEngine._health_score(report.findings)
        return report
