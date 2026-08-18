"""Kinematik frekans hesaplamaları (order tabanlı).

Verilen krank devrinden (RPM) tüm şaft dönüş frekansları, kavrama (mesh)
frekansları, harmonikleri ve yan bantları deterministik olarak türetilir.
Hiçbir istatistiksel öğrenme yoktur; saf dişli kinematiği.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .config import GearboxConfig


@dataclass(frozen=True)
class FrequencyMarker:
    """Spektrumda işaretlenecek karakteristik bileşen."""

    key: str            # "f_rot1", "GMF1", "2xGMF1", "GMF1+1f_rot1" ...
    label: str          # kullanıcıya gösterilecek etiket
    order: float        # krank order cinsinden (devir katı)
    frequency: float    # Hz
    kind: str           # "shaft" | "mesh" | "sideband"
    source: str         # ilgili şaft/dişli/kavrama key


@dataclass(frozen=True)
class KinematicState:
    """Belirli bir krank devri için tüm karakteristik frekanslar."""

    rpm: float
    gearbox: GearboxConfig
    shaft_freq: Dict[str, float]      # "S1" -> Hz
    shaft_order: Dict[str, float]     # "S1" -> order (krank katı)
    mesh_freq: Dict[str, float]       # "GMF1" -> Hz
    mesh_order: Dict[str, float]      # "GMF1" -> order
    markers: Tuple[FrequencyMarker, ...] = field(default_factory=tuple)

    @property
    def f_rot1(self) -> float:
        return self.shaft_freq["S1"]

    @property
    def f_rot2(self) -> float:
        return self.shaft_freq["S2"]

    @property
    def f_rot3(self) -> float:
        return self.shaft_freq["S3"]

    def gear_shaft_freq(self, gear_key: str) -> float:
        """Bir dişlinin bağlı olduğu şaftın dönüş frekansı."""
        return self.shaft_freq[self.gearbox.gear(gear_key).shaft]

    def summary_lines(self) -> List[str]:
        lines = [f"RPM (krank) = {self.rpm:.1f} d/dk"]
        for s in self.gearbox.shafts:
            lines.append(
                f"  {s.name:<16s} f_rot = {self.shaft_freq[s.key]:8.3f} Hz "
                f"(order {self.shaft_order[s.key]:.4f})"
            )
        for m in self.gearbox.meshes:
            lines.append(
                f"  {m.name:<16s} GMF   = {self.mesh_freq[m.key]:8.3f} Hz "
                f"(order {self.mesh_order[m.key]:.4f})"
            )
        return lines


def compute_state(
    gearbox: GearboxConfig,
    rpm: float,
    *,
    mesh_harmonics: int = 3,
    shaft_harmonics: int = 3,
    sideband_count: int = 3,
) -> KinematicState:
    """Krank devrine göre tüm kinematik frekansları hesaplar."""
    f_in = float(rpm) / 60.0

    shaft_order = {s.key: s.ratio for s in gearbox.shafts}
    shaft_freq = {k: f_in * r for k, r in shaft_order.items()}

    mesh_order: Dict[str, float] = {}
    mesh_freq: Dict[str, float] = {}
    for m in gearbox.meshes:
        o = gearbox.mesh_order(m.key)
        mesh_order[m.key] = o
        mesh_freq[m.key] = f_in * o

    markers = build_markers(
        gearbox,
        f_in,
        mesh_harmonics=mesh_harmonics,
        shaft_harmonics=shaft_harmonics,
        sideband_count=sideband_count,
    )
    return KinematicState(
        rpm=float(rpm),
        gearbox=gearbox,
        shaft_freq=shaft_freq,
        shaft_order=shaft_order,
        mesh_freq=mesh_freq,
        mesh_order=mesh_order,
        markers=markers,
    )


def build_markers(
    gearbox: GearboxConfig,
    f_in: float,
    *,
    mesh_harmonics: int = 3,
    shaft_harmonics: int = 3,
    sideband_count: int = 3,
) -> Tuple[FrequencyMarker, ...]:
    """Grafiklerde gösterilecek dikey işaretçi listesini üretir."""
    out: List[FrequencyMarker] = []

    for s in gearbox.shafts:
        for h in range(1, shaft_harmonics + 1):
            o = s.ratio * h
            prefix = "" if h == 1 else f"{h}x"
            out.append(
                FrequencyMarker(
                    key=f"{prefix}f_rot_{s.key}",
                    label=f"{prefix}f_rot ({s.name})",
                    order=o,
                    frequency=f_in * o,
                    kind="shaft",
                    source=s.key,
                )
            )

    for m in gearbox.meshes:
        base = gearbox.mesh_order(m.key)
        pinion = gearbox.gear(m.pinion)
        wheel = gearbox.gear(m.wheel)
        for h in range(1, mesh_harmonics + 1):
            o = base * h
            prefix = "" if h == 1 else f"{h}x"
            out.append(
                FrequencyMarker(
                    key=f"{prefix}{m.key}",
                    label=f"{prefix}{m.key} ({m.name})",
                    order=o,
                    frequency=f_in * o,
                    kind="mesh",
                    source=m.key,
                )
            )
            # her iki dişlinin şaft frekansı aralıklı yan bantlar
            for gear in (pinion, wheel):
                spacing = gearbox.shaft_ratio(gear.shaft)
                for k in range(1, sideband_count + 1):
                    for sign in (-1, +1):
                        so = o + sign * k * spacing
                        if so <= 0:
                            continue
                        out.append(
                            FrequencyMarker(
                                key=f"{prefix}{m.key}{'+' if sign > 0 else '-'}{k}f_{gear.shaft}",
                                label=f"{prefix}{m.key} {'+' if sign > 0 else '-'}{k}·f_rot({gear.name})",
                                order=so,
                                frequency=f_in * so,
                                kind="sideband",
                                source=gear.key,
                            )
                        )
    return tuple(out)


def sideband_orders(
    center_order: float, spacing_order: float, count: int
) -> np.ndarray:
    """Merkez order etrafındaki ± yan bant order dizisi."""
    k = np.arange(1, count + 1, dtype=np.float64)
    return np.concatenate((center_order - k[::-1] * spacing_order,
                           center_order + k * spacing_order))


def mean_rpm_to_order_axis(freq_hz: np.ndarray, f_rot1: float) -> np.ndarray:
    """Hz eksenini krank order eksenine çevirir."""
    if f_rot1 <= 0:
        raise ValueError("f_rot1 > 0 olmalı")
    return np.asarray(freq_hz, dtype=np.float64) / f_rot1


def required_samples_per_rev(gearbox: GearboxConfig, mesh_harmonics: int, safety: int = 4) -> int:
    """Kavrama harmoniklerini aliasing'siz taşıyacak minimum örnek/tur (2'nin kuvveti)."""
    max_order = gearbox.max_order * mesh_harmonics
    need = safety * max_order
    n = 32
    while n < need:
        n *= 2
    return int(n)
