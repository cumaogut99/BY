"""Analiz hattı (pipeline): blok bazlı, bellek güvenli teşhis akışı.

Bir blok için sıra:
    ham blok (memmap)  ->  açısal yeniden örnekleme (order tracking)
                       ->  TSA (şaft başına)
                       ->  ayrıştırma (regular/difference/residual)
                       ->  sağlık indeksleri (dişli başına)
                       ->  fast kurtogram -> bant -> Hilbert zarfı
                       ->  zarf order spektrumu
                       ->  kural tabanlı çıkarım -> rapor

Bellek disiplini:
  * Hiçbir aşamada tüm kayıt belleğe alınmaz; her şey blok yerelidir.
  * Sonuç nesneleri UI için ZATEN seyreltilmiş (decimated) diziler taşır.
  * Durum (trend, NA4* temel çizgisi) yalnızca skaler biriktirir.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .config import AppConfig
from .diagnosis.rules import (
    DiagnosticInput,
    DiagnosticReport,
    FindingStabilizer,
    GearEvidence,
    RuleEngine,
    ShaftEvidence,
)
from .diagnosis.thresholds import Thresholds
from .dsp.decomposition import GearSignals, decompose_tsa
from .dsp.envelope import EnvelopeResult, envelope_order_spectrum, envelope_signal
from .dsp.harmonic import HarmonicFit, fit_orders, interfering_orders, remove_orders
from .dsp.kurtogram import KurtogramResult, fast_kurtogram
from .dsp.order_tracking import (
    AngularResampler,
    Block,
    plan_blocks,
    resample_array_to_angle,
)
from .dsp.spectrum import OrderSpectrum, decimate_xy, order_spectrum
from .dsp.tsa import TsaResult, compute_tsa
from .indicators import (
    BasicStats,
    GearIndicators,
    Na4StarTracker,
    Trend,
    TrendTracker,
    basic_stats,
    gear_indicators,
    speed_bin_index,
    speed_bin_label,
)
from .io.sources import SignalSource
from .io.tacho import RpmProfile
from .kinematics import FrequencyMarker, KinematicState, compute_state

__all__ = ["BlockResult", "DiagnosticPipeline"]

# indeks trendi tutulacak alanlar
_TRACKED_METRICS = ("gmf_amplitude", "rms", "fm0", "fm4", "slf", "sideband_index",
                    "na4_star", "m6a", "crest_factor")


@dataclass
class BlockResult:
    """Tek bloğun tüm analiz çıktısı (UI'ya hazır, seyreltilmiş)."""

    index: int
    block: Block
    kinematics: KinematicState

    # zaman / açı dalga formu (seyreltilmiş)
    time_x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    time_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    angle_x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    angle_y: np.ndarray = field(default_factory=lambda: np.zeros(0))

    order_spectra: Dict[str, OrderSpectrum] = field(default_factory=dict)
    channel_stats: Dict[str, BasicStats] = field(default_factory=dict)
    tsa: Dict[str, TsaResult] = field(default_factory=dict)
    gear_signals: Dict[str, GearSignals] = field(default_factory=dict)
    indicators: Dict[str, GearIndicators] = field(default_factory=dict)
    trends: Dict[str, Dict[str, Trend]] = field(default_factory=dict)
    kurtogram: Optional[KurtogramResult] = None
    envelope: Optional[EnvelopeResult] = None
    report: Optional[DiagnosticReport] = None
    primary_channel: str = ""
    markers: Tuple[FrequencyMarker, ...] = ()
    speed_bin_label: str = ""
    elapsed_ms: float = 0.0

    @property
    def mean_rpm(self) -> float:
        return self.block.mean_rpm

    def indicator_row(self) -> Dict[str, float]:
        """Trend/CSV dışa aktarımı için düz satır."""
        row: Dict[str, float] = {
            "block": float(self.index),
            "t0": self.block.t0,
            "rpm": self.block.mean_rpm,
            "health_score": self.report.health_score if self.report else 100.0,
            "severity": float(self.report.overall_severity) if self.report else 0.0,
        }
        for gk, ci in self.indicators.items():
            for name, val in ci.scalar_items().items():
                row[f"{gk}.{name}"] = val
        return row


class DiagnosticPipeline:
    """Kaynak + devir profili + konfigürasyon üzerinden blok analizleri üretir."""

    def __init__(
        self,
        source: SignalSource,
        profile: RpmProfile,
        config: Optional[AppConfig] = None,
        thresholds: Optional[Thresholds] = None,
        primary_channel: Optional[str] = None,
        max_blocks: Optional[int] = None,
        t_start: float = 0.0,
        t_end: Optional[float] = None,
    ):
        self.source = source
        self.profile = profile
        self.config = config or AppConfig()
        self.config.validate()
        self.rules = RuleEngine(thresholds)
        self.stabilizer = FindingStabilizer(
            window=self.rules.th.persist_window,
            min_hits=self.rules.th.persist_min_hits,
        )
        self.acq = self.config.acquisition
        self.ana = self.config.analysis
        self.gearbox = self.config.gearbox

        self.channels: Tuple[str, ...] = tuple(
            c for c in self.acq.channels if c in source.channel_names
        ) or tuple(source.channel_names)
        self.primary_channel = primary_channel or self._auto_primary_channel()

        self.resampler = AngularResampler(
            source,
            profile,
            samples_per_rev=self.ana.samples_per_rev,
            kind=self.ana.resample_kind,
            antialias=self.ana.antialias,
            detrend=self.ana.detrend,
        )
        # Analiz aralığı: kullanıcı gezinti grafiğinde bir dilim seçtiyse
        # bloklar yalnızca o dilim için planlanır (veri okunmaz).
        self.t_start = max(0.0, float(t_start))
        self.t_end = float(t_end) if t_end is not None else None
        self.blocks: List[Block] = plan_blocks(
            profile,
            source.duration,
            revs_per_block=self.ana.revs_per_block,
            overlap=self.ana.block_overlap,
            min_rpm=self.ana.min_rpm,
            max_blocks=max_blocks,
            t_start=self.t_start,
            t_end=self.t_end,
        )
        self._trends = TrendTracker(window=256, baseline_blocks=8)
        self._channel_harmonic_fits: Dict[str, HarmonicFit] = {}
        # Trend ve NA4* temel çizgileri HIZ KOVASI bazında tutulur; devir
        # taramasında (run-up/coast-down) hız değişimi hasar sanılmaz.
        self._speed_bin: int = 0
        self._na4: Dict[str, Na4StarTracker] = {}
        self._n_seen = 0

    # --- kurulum yardımcıları ----------------------------------------------
    def _auto_primary_channel(self) -> str:
        """En darbeli (en yüksek kurtosis) radyal kanalı seçer."""
        radial = [c for c in self.acq.radial_channels if c in self.channels]
        cands = radial or list(self.channels)
        n = min(int(self.acq.sample_rate * 2), self.source.n_samples)
        if n < 64:
            return cands[0]
        best, best_k = cands[0], -np.inf
        for c in cands:
            x = self.source.read_channel(0, n, c).astype(np.float64)
            k = basic_stats(x).kurtosis
            if k > best_k:
                best, best_k = c, k
        return best

    def _shaft_fit_orders(self) -> Tuple[float, ...]:
        """LS uydurmasında kullanılacak kinematik order listesi (krank çerçevesi)."""
        gb = self.gearbox
        orders = set()
        for sh in gb.shafts:
            for h in range(1, 4):
                orders.add(round(h * sh.ratio, 9))
        for m in gb.meshes:
            orders.add(round(gb.mesh_order(m.key), 9))
        return tuple(sorted(o for o in orders if o > 0))

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def reset_state(self) -> None:
        """Trend ve NA4* temel çizgilerini sıfırlar."""
        self._trends.reset()
        self._na4.clear()
        self.stabilizer.reset()
        self._n_seen = 0

    # --- blok arama ---------------------------------------------------------
    @property
    def block_starts(self) -> np.ndarray:
        """Blok başlangıç zamanları (ikili arama için, bir kez kurulur)."""
        arr = getattr(self, "_block_starts", None)
        if arr is None or arr.size != len(self.blocks):
            arr = np.array([b.t0 for b in self.blocks], dtype=np.float64)
            self._block_starts = arr
        return arr

    def block_at_time(self, t: float) -> Optional[int]:
        """Verilen zamanı (saniye) kapsayan bloğun indeksi; yoksa en yakını.

        Blok sayısı yüz binleri bulabildiği için ikili arama kullanılır.
        """
        if not self.blocks:
            return None
        starts = self.block_starts
        i = int(np.searchsorted(starts, float(t), side="right")) - 1
        return int(min(max(i, 0), len(self.blocks) - 1))

    # --- ana analiz ---------------------------------------------------------
    def analyze(self, index: int, update_state: bool = True) -> BlockResult:
        """Tek bloğu analiz eder.

        `update_state=False`: trend/NA4*/kararlılık durumları GEÇİCİ kopyalar
        üzerinde işletilir ve çağrı sonunda geri alınır. İmleç bir bloğa
        götürüldüğünde o blok yeniden hesaplanır; bu, sıralı taramanın
        biriktirdiği temel çizgileri bozmadan istenen bloğu göstermeyi sağlar.
        Böylece TÜM blok sonuçlarını bellekte tutmak gerekmez.
        """
        if update_state:
            return self._analyze(index)
        saved = (self._trends, self._na4, self.stabilizer,
                 self._n_seen, self._speed_bin)
        self._trends = copy.deepcopy(self._trends)
        self._na4 = copy.deepcopy(self._na4)
        self.stabilizer = copy.deepcopy(self.stabilizer)
        try:
            return self._analyze(index)
        finally:
            (self._trends, self._na4, self.stabilizer,
             self._n_seen, self._speed_bin) = saved

    def _analyze(self, index: int) -> BlockResult:
        import time as _time
        t_start = _time.perf_counter()
        if not (0 <= index < len(self.blocks)):
            raise IndexError(f"Blok indeksi aralık dışı: {index}")
        block = self.blocks[index]
        ana, gb = self.ana, self.gearbox

        kin = compute_state(
            gb, block.mean_rpm,
            mesh_harmonics=ana.mesh_harmonics,
            shaft_harmonics=min(ana.shaft_harmonics, 3),
            sideband_count=ana.sideband_count,
        )
        res = BlockResult(
            index=index, block=block, kinematics=kin,
            primary_channel=self.primary_channel, markers=kin.markers,
        )

        # --- 1) kanal bazlı order spektrumları (krank açısı) ----------------
        # Spektrum, açısal Nyquist'in %80'ine kadar hesaplanır: kavrama
        # harmoniklerinin yanı sıra yapısal rezonans bölgesi de görünür olur.
        # Arayüz varsayılan görünümü kavrama bölgesine odaklar (yakınlaştırma
        # ile tamamı incelenebilir).
        max_order = min(0.8 * ana.samples_per_rev / 2.0, 400.0)
        fit_order_list = self._shaft_fit_orders()
        self._channel_harmonic_fits = {}
        for ch in self.channels:
            rb = self.resampler.resample(block, ch, "S1", 1.0)
            if rb is None:
                continue
            res.order_spectra[ch] = order_spectrum(rb, max_order=max_order, channel=ch)
            self._channel_harmonic_fits[ch] = fit_orders(
                rb.signal, fit_order_list, rb.samples_per_rev
            )

        # --- 2) ham zaman bloğu (kurtogram + zarf + genel istatistik) -------
        x_time, fs = self.resampler.read_time_block(block, self.primary_channel)
        for ch in self.channels:
            if ch == self.primary_channel:
                res.channel_stats[ch] = basic_stats(x_time)
            else:
                xc, _ = self.resampler.read_time_block(block, ch)
                res.channel_stats[ch] = basic_stats(xc)

        # zaman dalga formu (seyreltilmiş, tepe koruyan)
        if x_time.size:
            t_axis = block.t0 + np.arange(x_time.size) / fs
            res.time_x, res.time_y = decimate_xy(t_axis, x_time, ana.max_plot_points)

        # --- 3) şaft başına TSA + dişli başına ayrıştırma/indeksler ---------
        shaft_tsa: Dict[str, TsaResult] = {}
        ratios = {sh.key: sh.ratio for sh in gb.shafts}
        for shaft in gb.shafts:
            rb = self.resampler.resample(
                block, self.primary_channel, shaft.key, shaft.ratio
            )
            if rb is None:
                continue
            # Diğer şaftların bileşenleri bu çerçevede tam sayı olmayan
            # order'lardadır; TSA onları tam bastıramaz ve kalan artık
            # difference sinyalinde SAHTE darbe (yüksek FM4) üretir.
            # Kinematikten bilinen order'larda LS ile temizlenir.
            inter = interfering_orders(ratios, shaft.key, harmonics=3)
            if inter:
                # bu şaftın KENDİ bileşenleri (şaft harmonikleri + kavrama
                # harmonikleri) modele dahil edilir ama çıkarılmaz
                protect = [float(h) for h in range(1, ana.shaft_harmonics + 1)]
                for gear in gb.gears_on_shaft(shaft.key):
                    protect += [float(h * gear.teeth)
                                for h in range(1, ana.mesh_harmonics + 1)]
                rb.signal = remove_orders(
                    rb.signal, inter, rb.samples_per_rev, protect_orders=protect
                )
            tsa = compute_tsa(rb)
            shaft_tsa[shaft.key] = tsa
            res.tsa[shaft.key] = tsa
        self._speed_bin = speed_bin_index(block.mean_rpm, ana.speed_bin_pct)
        res.speed_bin_label = speed_bin_label(self._speed_bin, ana.speed_bin_pct)
        res.indicators, res.gear_signals, res.trends = self._gear_analysis(shaft_tsa)

        # krank TSA'sı açı dalga formu olarak gösterilir
        if "S1" in shaft_tsa:
            t = shaft_tsa["S1"]
            res.angle_x, res.angle_y = decimate_xy(
                t.angle, t.tsa, ana.max_plot_points
            )

        # --- 4) kurtogram + zarf order spektrumu ---------------------------
        kurt: Optional[KurtogramResult] = None
        env_res: Optional[EnvelopeResult] = None
        if x_time.size >= 256:
            try:
                kurt = fast_kurtogram(
                    x_time, fs,
                    max_level=ana.kurtogram_max_level,
                    min_bandwidth=ana.kurtogram_min_bw_orders * kin.f_rot1,
                )
            except ValueError:
                kurt = None
        if kurt is not None:
            env = envelope_signal(x_time, fs, kurt.band)
            env_angle = resample_array_to_angle(
                env, block.t0, fs, self.profile, block.theta0, block.n_revs,
                shaft_ratio=1.0, samples_per_rev=ana.samples_per_rev,
            )
            if env_angle is not None and env_angle.size >= 16:
                env_res = envelope_order_spectrum(
                    env_angle, ana.samples_per_rev, kurt.band,
                    max_order=ana.envelope_max_order,
                )
        res.kurtogram = kurt
        res.envelope = env_res

        # --- 5) kural motoru ------------------------------------------------
        res.report = self._diagnose(res, kin)
        self._n_seen += 1
        res.elapsed_ms = (_time.perf_counter() - t_start) * 1000.0
        return res

    # --- dişli analizi ------------------------------------------------------
    def _gear_analysis(
        self, shaft_tsa: Dict[str, TsaResult]
    ) -> Tuple[Dict[str, GearIndicators], Dict[str, GearSignals], Dict[str, Dict[str, Trend]]]:
        ana = self.ana
        inds: Dict[str, GearIndicators] = {}
        sigs: Dict[str, GearSignals] = {}
        trends: Dict[str, Dict[str, Trend]] = {}

        for gear in self.gearbox.gears:
            tsa = shaft_tsa.get(gear.shaft)
            if tsa is None:
                continue
            gs = decompose_tsa(
                tsa.tsa,
                teeth=gear.teeth,
                mesh_harmonics=ana.mesh_harmonics,
                shaft_harmonics=ana.shaft_harmonics,
                sideband_count=ana.sideband_count,
            )
            # temel çizgi anahtarına hız kovası da girer
            tracker = self._na4.setdefault(
                f"{gear.key}@{self._speed_bin}", Na4StarTracker()
            )
            ci = gear_indicators(
                gs,
                gear_key=gear.key,
                gear_name=gear.name,
                shaft_key=gear.shaft,
                channel=self.primary_channel,
                sync_ratio=tsa.sync_ratio,
                na4_tracker=tracker,
            )
            sigs[gear.key] = gs
            inds[gear.key] = ci
            trends[gear.key] = {
                m: self._trends.update(
                    f"{gear.key}.{m}@{self._speed_bin}", getattr(ci, m)
                )
                for m in _TRACKED_METRICS
            }
        return inds, sigs, trends

    # --- kural motoru girdisi ----------------------------------------------
    def _diagnose(self, res: BlockResult, kin: KinematicState) -> DiagnosticReport:
        gb = self.gearbox
        radial = [c for c in self.acq.radial_channels if c in res.order_spectra]
        axial = [c for c in self.acq.axial_channels if c in res.order_spectra]

        # Şaft order'ları birbirine yakın olduğu için genlikler FFT bin'inden
        # değil, TÜM kinematik order'ların ortak LS uydurmasından okunur
        # (pencere sızıntısı komşu şaftta sahte 1x üretiyordu).
        fits = self._channel_harmonic_fits
        shafts: List[ShaftEvidence] = []
        for sh in gb.shafts:
            o = sh.ratio
            ev = ShaftEvidence(shaft_key=sh.key, shaft_name=sh.name, order=o)
            best_amp, best_ch = -1.0, None
            for ch in radial:
                f = fits.get(ch)
                a1 = f.amplitude_of(o) if f is not None else 0.0
                if a1 > best_amp:
                    best_amp, best_ch = a1, ch
            if best_ch is not None:
                f = fits[best_ch]
                ev.amp_1x_radial = f.amplitude_of(o)
                ev.amp_2x_radial = f.amplitude_of(2 * o)
                ev.amp_3x_radial = f.amplitude_of(3 * o)
                ev.radial_rms = res.order_spectra[best_ch].total_rms
            if axial:
                fa = fits.get(axial[0])
                if fa is not None:
                    ev.amp_1x_axial = fa.amplitude_of(o)
                    ev.amp_2x_axial = fa.amplitude_of(2 * o)
                ev.axial_rms = res.order_spectra[axial[0]].total_rms
            shafts.append(ev)

        env_peak = self._envelope_shaft_shares(res)

        gears: List[GearEvidence] = []
        for gear in gb.gears:
            ci = res.indicators.get(gear.key)
            if ci is None:
                continue
            # bir dişli birden fazla kademeye girebilir (ara dişli düzeni)
            mesh_key = "+".join(
                m.key for m in gb.meshes if gear.key in (m.pinion, m.wheel)
            )
            pk, ratio = env_peak.get(gear.shaft, (0.0, 0.0))
            gears.append(GearEvidence(
                gear_key=gear.key,
                gear_name=gear.name,
                shaft_key=gear.shaft,
                shaft_name=gb.shaft(gear.shaft).name,
                teeth=gear.teeth,
                mesh_key=mesh_key,
                indicators=ci,
                trends=res.trends.get(gear.key, {}),
                envelope_shaft_peak=pk,
                envelope_peak_ratio=ratio,
            ))

        prim = res.channel_stats.get(res.primary_channel, BasicStats())
        rms_trend = self._trends.update(f"overall.rms@{self._speed_bin}", prim.rms)
        data = DiagnosticInput(
            kinematics=kin,
            gears=gears,
            shafts=shafts,
            overall_rms=prim.rms,
            overall_crest=prim.crest_factor,
            overall_kurtosis=prim.kurtosis,
            rms_trend=rms_trend,
            spectral_kurtosis_max=res.kurtogram.best_kurtosis if res.kurtogram else 0.0,
            envelope_band=res.kurtogram.band if res.kurtogram else (0.0, 0.0),
            gmf_degenerate=gb.gmf_degenerate,
            n_blocks_seen=self._n_seen + 1,
            steady_speed=res.block.steady,
            speed_bin_label=res.speed_bin_label,
            blocks_in_speed_bin=self._blocks_in_bin(),
        )
        return self.stabilizer.apply(self.rules.evaluate(data))


    def _blocks_in_bin(self) -> int:
        """Mevcut hız kovasında şimdiye kadar görülen blok sayısı."""
        key = next((k for k in self._na4 if k.endswith(f"@{self._speed_bin}")), None)
        if key is None:
            return 0
        hist = self._trends.history(f"Z1.rms@{self._speed_bin}")
        return int(hist.size)

    # --- zarf spektrumunda şaft ayrımı --------------------------------------
    def _envelope_shaft_shares(
        self, res: BlockResult
    ) -> Dict[str, Tuple[float, float]]:
        """Her şaft için (harmonik toplam genlik, baskınlık payı) hesaplar.

        Şaft order'ları birbirine yakındır (S1=1.000, S2=0.935, S3=0.592);
        tek bir 1x tepesi ile ayrım güvenilir değildir. Bu yüzden her şaftın
        İLK 4 HARMONİĞİ toplanır - harmonikler arası fark order'la büyüdüğü
        için ayrım keskinleşir. Baskınlık payı, şaftlar arasında normalize
        edilir: sağlıklı durumda paylar birbirine yakın (~1/N) çıkar, gerçek
        modülasyonda ilgili şaft belirgin şekilde öne geçer.
        """
        out: Dict[str, Tuple[float, float]] = {}
        env = res.envelope
        shafts = self.gearbox.shafts
        if env is None or env.amplitude.size < 8:
            return {sh.key: (0.0, 0.0) for sh in shafts}

        resolution = 1.0 / max(self.ana.revs_per_block, 1)
        # ayrım için tolerans: en yakın iki şaft order'ının yarısını aşmamalı
        gaps = [abs(a.ratio - b.ratio) for i, a in enumerate(shafts)
                for b in shafts[i + 1:] if abs(a.ratio - b.ratio) > 1e-9]
        tol = min(1.5 * resolution, 0.5 * min(gaps)) if gaps else 1.5 * resolution

        valid = env.freqs > 0.25
        noise_floor = float(np.median(env.amplitude[valid])) if np.any(valid) else 0.0

        scores: Dict[str, float] = {}
        first_peaks: Dict[str, float] = {}
        for sh in shafts:
            total = 0.0
            for h in range(1, 5):
                order = h * sh.ratio
                if order > float(env.freqs[-1]):
                    break
                _, pk = env.peak_at(order, tol)
                total += pk
                if h == 1:
                    first_peaks[sh.key] = pk
            scores[sh.key] = total

        total_score = sum(scores.values())
        for sh in shafts:
            share = scores[sh.key] / total_score if total_score > 1e-15 else 0.0
            # tepe gerçekten bir çizgi mi, gürültü tabanı mı?
            snr = (first_peaks.get(sh.key, 0.0) / noise_floor) if noise_floor > 1e-15 else 0.0
            if snr < 3.0:
                share *= max(snr, 0.0) / 3.0
            out[sh.key] = (scores[sh.key], float(np.clip(share, 0.0, 1.0)))
        return out

    # --- toplu çalışma ------------------------------------------------------
    def iter_results(
        self, indices: Optional[Iterable[int]] = None
    ) -> Iterator[BlockResult]:
        """Blokları sırayla analiz eder (üretici; bellek sabit kalır)."""
        for i in (indices if indices is not None else range(self.n_blocks)):
            yield self.analyze(int(i))
