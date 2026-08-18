"""Veri giriş katmanı: bellek eşlemeli kaynaklar, akış dönüşümü, devir profili."""

from .ingest import array_to_binary, ensure_binary, text_to_binary
from .sources import (
    InMemorySource,
    NpySource,
    RawBinarySource,
    SignalSource,
    SourceMeta,
    open_source,
)
from .tacho import RpmProfile, constant_rpm_profile, load_rpm_csv, rpm_from_tacho_pulses

__all__ = [
    "array_to_binary", "ensure_binary", "text_to_binary",
    "InMemorySource", "NpySource", "RawBinarySource", "SignalSource",
    "SourceMeta", "open_source",
    "RpmProfile", "constant_rpm_profile", "load_rpm_csv", "rpm_from_tacho_pulses",
]
