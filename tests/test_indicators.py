"""Sağlık indeksi testleri (sağlıklı referans değerleri + hata tepkisi)."""

import numpy as np
import pytest

from vibrodiag.dsp.decomposition import decompose_tsa
from vibrodiag.indicators import (
    Na4StarTracker,
    TrendTracker,
    basic_stats,
    gear_indicators,
)

SPR, TEETH = 512, 29


def _tsa(seed=0, crack=0.0):
    a = np.arange(SPR) / SPR
    rng = np.random.default_rng(seed)
    x = (np.sin(2 * np.pi * a) + 0.5 * np.sin(2 * np.pi * TEETH * a)
         + 0.02 * rng.standard_normal(SPR))
    if crack:
        d = np.arange(40)
        x[100:140] += crack * np.exp(-d / 6.0) * np.sin(2 * np.pi * 0.25 * d)
    return x


def test_basic_stats_on_known_sine():
    a = np.sin(2 * np.pi * np.arange(2048) / 256)
    st = basic_stats(a)
    assert st.rms == pytest.approx(1 / np.sqrt(2), rel=1e-3)
    assert st.peak == pytest.approx(1.0, rel=1e-3)
    assert st.crest_factor == pytest.approx(np.sqrt(2), rel=1e-3)
    assert st.kurtosis == pytest.approx(1.5, rel=1e-2)      # sinüs kurtosis'i 1.5


def test_basic_stats_on_gaussian():
    x = np.random.default_rng(0).standard_normal(200_000)
    st = basic_stats(x)
    assert st.kurtosis == pytest.approx(3.0, abs=0.1)
    assert st.skewness == pytest.approx(0.0, abs=0.05)


def test_healthy_gear_indices_are_near_reference_values():
    gs = decompose_tsa(_tsa(), TEETH)
    ci = gear_indicators(gs, gear_key="Z1")
    assert ci.fm4 == pytest.approx(3.0, abs=0.8)      # Gauss ~3
    assert 8 < ci.m6a < 40                            # referans ~15
    assert 40 < ci.m8a < 500                          # referans ~105
    assert ci.slf < 0.15
    assert ci.gmf_amplitude == pytest.approx(0.5, abs=0.02)


def test_local_crack_raises_moment_based_indices():
    healthy = gear_indicators(decompose_tsa(_tsa(), TEETH))
    faulty = gear_indicators(decompose_tsa(_tsa(crack=1.5), TEETH))
    assert faulty.fm4 > 4.5 > healthy.fm4
    assert faulty.m6a > 10 * healthy.m6a
    assert faulty.m8a > 100 * healthy.m8a
    assert faulty.slf > healthy.slf


def test_fm0_rises_with_peak_to_peak_growth():
    base = _tsa()
    broken = base.copy()
    broken[200] += 6.0                                 # tek diş kopması benzeri
    assert (gear_indicators(decompose_tsa(broken, TEETH)).fm0
            > gear_indicators(decompose_tsa(base, TEETH)).fm0)


def test_na4_star_freezes_baseline_and_keeps_growing():
    tracker = Na4StarTracker(freeze_factor=1.5, min_samples=3)
    rng = np.random.default_rng(1)
    na4_values, na4s_values = [], []
    for i in range(10):
        scale = 1.0 if i < 6 else 3.0 * (i - 4)
        na4, na4s = tracker.update(rng.standard_normal(512) * scale)
        na4_values.append(na4)
        na4s_values.append(na4s)
    assert tracker.frozen
    # NA4 paydası büyüdüğü için doygunlaşır, NA4* yüksek kalır
    assert na4s_values[-1] > na4_values[-1] * 5
    assert all(v == pytest.approx(3.0, abs=1.5) for v in na4_values[:5])


def test_na4_star_stays_near_three_for_stationary_signal():
    tracker = Na4StarTracker()
    rng = np.random.default_rng(2)
    vals = [tracker.update(rng.standard_normal(2048))[1] for _ in range(12)]
    assert not tracker.frozen
    assert np.median(vals) == pytest.approx(3.0, abs=0.6)


def test_trend_tracker_detects_rise():
    tt = TrendTracker(baseline_blocks=3, rise_pct=25.0)
    trend = None
    for v in (1.0, 1.02, 0.99, 1.1, 1.4, 1.9):
        trend = tt.update("gmf", v)
    assert trend.rising and trend.slope > 0
    assert trend.pct_change == pytest.approx(90.0, rel=0.05)


def test_trend_tracker_flat_series_not_rising():
    tt = TrendTracker(baseline_blocks=3)
    trend = None
    for v in (1.0, 1.01, 0.99, 1.0, 1.02, 0.98):
        trend = tt.update("rms", v)
    assert not trend.rising


def test_indicator_scalars_are_exportable():
    ci = gear_indicators(decompose_tsa(_tsa(), TEETH), gear_key="Z1", gear_name="Krank")
    row = ci.scalar_items()
    assert {"fm0", "fm4", "m6a", "m8a", "na4_star", "slf"} <= set(row)
    assert all(isinstance(v, float) for v in row.values())


# ------------------------------------------------------------ hız kovaları
def test_speed_bins_separate_operating_points():
    from vibrodiag.indicators import speed_bin_index, speed_bin_label
    # %10 genişlikte kovalar: 1200 ve 1250 aynı, 1200 ve 3000 farklı olmalı
    assert speed_bin_index(1200.0) == speed_bin_index(1250.0)
    assert speed_bin_index(1200.0) != speed_bin_index(3000.0)
    assert speed_bin_index(600.0) < speed_bin_index(3000.0)
    label = speed_bin_label(speed_bin_index(1200.0))
    lo, hi = (float(v) for v in label.split(" ")[0].split("-"))
    assert lo <= 1200.0 <= hi


def test_speed_bin_is_monotonic_and_handles_zero():
    from vibrodiag.indicators import speed_bin_index
    prev = speed_bin_index(100.0)
    for rpm in (200.0, 400.0, 800.0, 1600.0, 3200.0):
        cur = speed_bin_index(rpm)
        assert cur > prev
        prev = cur
    assert speed_bin_index(0.0) < -1000
