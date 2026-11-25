"""Sentetik dişli kutusu titreşim verisi üreteci.

Amaç: uygulamayı gerçekçi (ve hatası BİLİNEN) veriyle doğrulamak ve büyük
dosya yolunu (memmap + chunk) uçtan uca denemek.

Üretilen bileşenler:
  * Şaft dönüş harmonikleri (balanssızlık/kaçıklık için 1x, 2x)
  * Kavrama frekansları (GMF1, GMF2) ve harmonikleri
  * Lokal diş hatası: her tur bir kez, dişlinin açısal konumunda,
    yapı rezonansını uyaran sönümlü darbe (-> yan bantlar + yüksek FM4)
  * Dağılmış aşınma: GMF genliğinde artış (FM4 ~3 kalır)
  * Geniş bant gürültü

Veri, chunk'lar halinde doğrudan diske yazılır; üretim sırasında da bellek
tüketimi sabittir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import AcquisitionConfig, GearboxConfig
from .io.sources import RawBinarySource, SourceMeta
from .io.tacho import RpmProfile

__all__ = ["FaultSpec", "SimulationSpec", "simulate_to_file"]


@dataclass
class FaultSpec:
    """Enjekte edilecek hata."""

    kind: str                # "healthy"|"local_crack"|"broken_tooth"|"wear"|"unbalance"|"misalignment"
    target: str = "Z1"       # dişli key (dişli hataları) veya şaft key (şaft hataları)
    severity: float = 1.0    # 0..3 ölçek
    phase: float = 0.0       # hatanın açısal konumu (0..1 tur)
    ramp: bool = False       # True ise şiddet kayıt boyunca 0'dan severity'ye artar
    ramp_start: float = 0.0  # rampanın başladığı zaman oranı (0..1)


@dataclass
class SimulationSpec:
    """Simülasyon senaryosu."""

    duration: float = 20.0
    rpm_start: float = 1200.0
    rpm_end: Optional[float] = None       # None -> sabit devir
    rpm_ripple: float = 0.0               # devirde dalgalanma genliği (d/dk)
    rpm_ripple_hz: float = 0.5
    noise: float = 0.05
    resonance_hz: float = 2400.0
    resonance_q: float = 0.004            # darbe sönüm zaman sabiti (s)
    mesh_amp: Tuple[float, ...] = (1.0, 0.45, 0.2)   # GMF harmonik genlikleri
    shaft_amp: Tuple[float, ...] = (0.35, 0.12, 0.05)
    faults: List[FaultSpec] = field(default_factory=list)
    # --- motor kaynaklı uyarımlar (dişli kutusu motora takılıyken ölçülür) ---
    # Krank milinin (order, genlik) çiftleri: örn. 4 silindirli 4 zamanlı
    # motorda ateşleme 2. order'dadır. Krank ile senkron olduğu için TSA bunları
    # bastıramaz; mutlak eşikli kurallar bunları dişli/şaft arızası sanabilir.
    engine_orders: Tuple[Tuple[float, float], ...] = ()
    engine_firing: float = 0.0            # yanma darbesi genliği (0 -> yok)
    engine_firing_per_rev: float = 2.0    # krank turu başına ateşleme sayısı
    engine_resonance_hz: float = 1500.0   # blok yapısının rezonansı
    gain: float = 1.0                     # sensör/montaj kazancı (ünite farkı)
    seed: int = 0
    chunk_seconds: float = 2.0


def _rpm_profile(spec: SimulationSpec, tacho_rate: float = 100.0) -> RpmProfile:
    n = max(4, int(spec.duration * tacho_rate))
    t = np.linspace(0.0, spec.duration, n)
    if spec.rpm_end is None or spec.rpm_end == spec.rpm_start:
        rpm = np.full(n, spec.rpm_start)
    else:
        rpm = np.linspace(spec.rpm_start, spec.rpm_end, n)
    if spec.rpm_ripple:
        rpm = rpm + spec.rpm_ripple * np.sin(2 * np.pi * spec.rpm_ripple_hz * t)
    return RpmProfile(t, rpm)


def _severity_at(f: "FaultSpec", t_mid: float, duration: float) -> float:
    """Zamanla ilerleyen (ramp) hatalar için anlık şiddet."""
    if not f.ramp or duration <= 0:
        return f.severity
    frac = (t_mid / duration - f.ramp_start) / max(1e-9, 1.0 - f.ramp_start)
    return f.severity * float(np.clip(frac, 0.0, 1.0))


def simulate_to_file(
    out_path: Path | str,
    spec: SimulationSpec,
    gearbox: Optional[GearboxConfig] = None,
    acquisition: Optional[AcquisitionConfig] = None,
) -> Tuple[RawBinarySource, RpmProfile]:
    """Senaryoyu üretip ham ikili dosyaya yazar; (kaynak, devir profili) döndürür."""
    gb = gearbox or GearboxConfig()
    acq = acquisition or AcquisitionConfig()
    fs = acq.sample_rate
    rng = np.random.default_rng(spec.seed)
    profile = _rpm_profile(spec)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_total = int(spec.duration * fs)
    chunk = int(spec.chunk_seconds * fs)
    n_ch = len(acq.channels)

    # hataların dişli/şaft eşlemesi
    gear_faults = [f for f in spec.faults
                   if f.kind in ("local_crack", "broken_tooth", "wear")]
    shaft_faults = [f for f in spec.faults if f.kind in ("unbalance", "misalignment")]

    written = 0
    with open(out_path, "wb") as fh:
        while written < n_total:
            n = min(chunk, n_total - written)
            t = (written + np.arange(n)) / fs
            theta = profile.revs_at(t)              # krank turu
            block = np.zeros((n, n_ch), dtype=np.float64)
            t_mid = float(t[t.size // 2])
            sev_of = {id(f): _severity_at(f, t_mid, spec.duration)
                      for f in spec.faults}

            # --- şaft harmonikleri ---
            for sh in gb.shafts:
                ph = theta * sh.ratio
                for h, amp in enumerate(spec.shaft_amp, start=1):
                    sig = amp * np.sin(2 * np.pi * h * ph + 0.3 * h)
                    block[:, 0] += sig
                    block[:, 1] += 0.8 * sig
                    block[:, 2] += 0.3 * sig

            # --- şaft hataları ---
            for f in shaft_faults:
                sh = gb.shaft(f.target)
                ph = theta * sh.ratio
                sev = sev_of[id(f)]
                if f.kind == "unbalance":
                    a = 2.5 * sev
                    block[:, 0] += a * np.sin(2 * np.pi * ph)
                    block[:, 1] += a * np.sin(2 * np.pi * ph + np.pi / 2)
                elif f.kind == "misalignment":
                    a = 1.5 * sev
                    block[:, 0] += a * np.sin(2 * np.pi * ph)
                    block[:, 1] += 0.9 * a * np.sin(2 * np.pi * ph + 0.4)
                    block[:, 0] += 1.6 * a * np.sin(2 * np.pi * 2 * ph + 0.7)
                    block[:, 1] += 1.4 * a * np.sin(2 * np.pi * 2 * ph + 1.1)
                    block[:, 2] += 1.2 * a * np.sin(2 * np.pi * ph + 0.2)

            # --- kavrama bileşenleri ---
            for mesh in gb.meshes:
                mesh_order = gb.mesh_order(mesh.key)
                wear_gain = 1.0
                for f in gear_faults:
                    if f.kind == "wear" and f.target in (mesh.pinion, mesh.wheel):
                        wear_gain += 0.9 * sev_of[id(f)]
                gm_phase = 2 * np.pi * mesh_order * theta
                for h, amp in enumerate(spec.mesh_amp, start=1):
                    sig = amp * wear_gain * np.sin(h * gm_phase + 0.5 * h)
                    block[:, 0] += sig
                    block[:, 1] += 0.7 * sig
                    block[:, 2] += 0.45 * sig

            # --- lokal dişli hataları (darbe + AM) ---
            for f in gear_faults:
                if f.kind == "wear":
                    continue
                gear = gb.gear(f.target)
                sev = sev_of[id(f)]
                if sev <= 0:
                    continue
                ratio = gb.shaft_ratio(gear.shaft)
                shaft_rev = theta * ratio - f.phase
                amp = (4.0 if f.kind == "local_crack" else 12.0) * sev
                imp = _impulse_train(shaft_rev, t, fs, amp, spec.resonance_hz,
                                     spec.resonance_q)
                block[:, 0] += imp
                block[:, 1] += 0.75 * imp
                block[:, 2] += 0.4 * imp
                # kavrama genliğinin o dişlinin turunda modülasyonu (yan bantlar)
                mesh_key = next((m.key for m in gb.meshes
                                 if f.target in (m.pinion, m.wheel)), None)
                if mesh_key is not None:
                    mo = gb.mesh_order(mesh_key)
                    m_depth = min(0.9, 0.25 * sev)
                    am = 1.0 + m_depth * np.cos(2 * np.pi * theta * ratio)
                    sig = spec.mesh_amp[0] * (am - 1.0) * np.sin(2 * np.pi * mo * theta)
                    block[:, 0] += sig
                    block[:, 1] += 0.7 * sig

            # --- motor uyarımları (krank senkron) ---
            for order, amp in spec.engine_orders:
                sig = amp * np.sin(2 * np.pi * order * theta + 0.9 * order)
                block[:, 0] += sig
                block[:, 1] += 0.9 * sig
                block[:, 2] += 0.6 * sig
            if spec.engine_firing > 0:
                fire = _impulse_train(theta * spec.engine_firing_per_rev, t, fs,
                                      spec.engine_firing, spec.engine_resonance_hz,
                                      spec.resonance_q)
                block[:, 0] += fire
                block[:, 1] += 0.8 * fire
                block[:, 2] += 0.6 * fire

            if spec.gain != 1.0:
                block *= spec.gain

            # --- gürültü ---
            if spec.noise > 0:
                block += spec.noise * rng.standard_normal((n, n_ch))

            block.astype(np.float32, copy=False).tofile(fh)
            written += n

    SourceMeta(
        sample_rate=fs,
        channels=tuple(acq.channels),
        dtype="float32",
        n_samples=n_total,
        units=acq.units,
    ).save(out_path.with_suffix(out_path.suffix + ".meta.json"))
    src = RawBinarySource(out_path, fs, acq.channels, dtype=np.float32)
    return src, profile


def _impulse_train(
    shaft_rev: np.ndarray,
    t: np.ndarray,
    fs: float,
    amplitude: float,
    resonance_hz: float,
    tau: float,
) -> np.ndarray:
    """Her şaft turunda bir kez, rezonansı uyaran sönümlü darbe üretir."""
    out = np.zeros(t.size, dtype=np.float64)
    if shaft_rev.size < 2:
        return out
    r0, r1 = float(np.floor(shaft_rev[0])), float(np.ceil(shaft_rev[-1]))
    targets = np.arange(r0, r1 + 1.0)
    if targets.size == 0:
        return out
    # tur geçişlerinin örnek indeksleri
    idx = np.searchsorted(shaft_rev, targets)
    idx = idx[(idx > 0) & (idx < t.size)]
    if idx.size == 0:
        return out
    ring_len = int(min(t.size, max(64, 6 * tau * fs)))
    d = np.arange(ring_len) / fs
    ring = amplitude * np.exp(-d / tau) * np.sin(2 * np.pi * resonance_hz * d)
    for i in idx:
        m = min(ring_len, t.size - i)
        out[i:i + m] += ring[:m]
    return out
