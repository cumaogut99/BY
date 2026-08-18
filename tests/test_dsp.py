"""Sinyal işleme zinciri testleri: order tracking, TSA, ayrıştırma, kurtogram, zarf."""

import numpy as np
import pytest

from vibrodiag.dsp.decomposition import decompose_tsa
from vibrodiag.dsp.envelope import envelope_order_spectrum, envelope_signal, envelope_spectrum
from vibrodiag.dsp.harmonic import fit_orders, interfering_orders, remove_orders
from vibrodiag.dsp.kurtogram import fast_kurtogram, spectral_kurtosis
from vibrodiag.dsp.order_tracking import AngularResampler, plan_blocks, resample_array_to_angle
from vibrodiag.dsp.spectrum import minmax_decimate, order_spectrum
from vibrodiag.dsp.tsa import TsaAccumulator, compute_tsa
from vibrodiag.io.sources import InMemorySource
from vibrodiag.io.tacho import RpmProfile, constant_rpm_profile

FS = 10_000.0


def _swept_source(duration=12.0, rpm0=900.0, slope=50.0, orders=((1.0, 1.0), (29.0, 0.7))):
    """Devri rampa yapan sentetik sinyal; bileşenler ORDER cinsinden sabittir."""
    t = np.arange(int(FS * duration)) / FS
    theta = rpm0 / 60.0 * t + slope / 120.0 * t ** 2      # kümülatif tur
    x = np.zeros_like(t)
    for order, amp in orders:
        x += amp * np.sin(2 * np.pi * order * theta)
    src = InMemorySource(x.astype(np.float32), FS, ("X",))
    tt = np.linspace(0, duration, int(duration * 20) + 1)
    profile = RpmProfile(tt, rpm0 + slope * tt)
    return src, profile


# ------------------------------------------------------------ order tracking
def test_angular_resampling_locks_orders_under_speed_ramp():
    src, profile = _swept_source()
    blocks = plan_blocks(profile, src.duration, revs_per_block=32, overlap=0.5)
    assert len(blocks) > 5
    ar = AngularResampler(src, profile, samples_per_rev=256)
    rb = ar.resample(blocks[len(blocks) // 2], "X", "S1", 1.0)
    assert rb is not None and rb.signal.size == 32 * 256

    sp = order_spectrum(rb, max_order=40)
    # devir rampasına rağmen tepe noktaları tam order 1 ve 29'da
    assert sp.amplitude_at(1.0) == pytest.approx(1.0, rel=0.05)
    assert sp.amplitude_at(29.0) == pytest.approx(0.7, rel=0.05)
    assert sp.amplitude_at(15.0) < 0.02


def test_blocks_have_constant_revolution_count():
    src, profile = _swept_source()
    blocks = plan_blocks(profile, src.duration, revs_per_block=16, overlap=0.0)
    for b in blocks:
        d_theta = float(profile.revs_at(b.t1) - profile.revs_at(b.t0))
        assert d_theta == pytest.approx(16.0, rel=1e-4)
        # devir arttıkça blok süresi kısalır
        assert b.duration > 0


def test_slower_shaft_gets_fewer_revolutions():
    src, profile = _swept_source()
    blocks = plan_blocks(profile, src.duration, revs_per_block=32)
    ar = AngularResampler(src, profile, samples_per_rev=128)
    rb = ar.resample(blocks[0], "X", "S3", 29 / 49)
    assert rb.n_revs == int(np.floor(32 * 29 / 49))


def test_plan_blocks_skips_low_speed_segments():
    t = np.linspace(0, 10, 101)
    profile = RpmProfile(t, np.where(t < 5, 5.0, 1200.0))     # ilk yarı çok yavaş
    blocks = plan_blocks(profile, 10.0, revs_per_block=16, min_rpm=100.0)
    assert blocks and all(b.mean_rpm >= 100.0 for b in blocks)


# --------------------------------------------------------------------- TSA
def test_tsa_suppresses_non_synchronous_content():
    spr, n_rev = 256, 40
    angle = np.arange(spr * n_rev) / spr
    sync = np.sin(2 * np.pi * 5 * angle)                 # 5. order: senkron
    async_ = np.sin(2 * np.pi * 5.37 * angle)            # senkron değil
    from vibrodiag.dsp.order_tracking import ResampledBlock
    rb = ResampledBlock(sync + async_, spr, n_rev, "S1", 1.0, 1200.0, 0.0, 1.0, "X")
    tsa = compute_tsa(rb)
    residual = tsa.tsa - np.sin(2 * np.pi * 5 * np.arange(spr) / spr)
    assert np.std(residual) < 0.15                       # 1/sqrt(N) bastırma
    assert tsa.n_revs == n_rev
    assert 0.0 <= tsa.sync_ratio <= 1.0


def test_tsa_accumulator_matches_direct_mean():
    rng = np.random.default_rng(0)
    revs = rng.standard_normal((25, 64))
    acc = TsaAccumulator(64)
    acc.add_revolutions(revs[:10])
    acc.add_revolutions(revs[10:])
    np.testing.assert_allclose(acc.mean, revs.mean(axis=0), atol=1e-12)
    assert acc.count == 25


# ----------------------------------------------------------- decomposition
def test_decomposition_separates_components_exactly():
    spr, teeth = 512, 29
    a = np.arange(spr) / spr
    tsa = (1.0 * np.sin(2 * np.pi * a)                      # 1x şaft
           + 0.5 * np.sin(2 * np.pi * teeth * a)            # GMF
           + 0.2 * np.sin(2 * np.pi * (teeth + 1) * a)      # yan bant
           + 0.2 * np.sin(2 * np.pi * (teeth - 1) * a)      # yan bant
           + 0.1 * np.sin(2 * np.pi * 100 * a))             # diğer
    gs = decompose_tsa(tsa, teeth, mesh_harmonics=3, shaft_harmonics=6, sideband_count=3)

    assert gs.amplitude_at_order(1) == pytest.approx(1.0, abs=1e-9)
    assert gs.amplitude_at_order(teeth) == pytest.approx(0.5, abs=1e-9)
    # regular = şaft + GMF ; difference = yan bantlar + diğer ; residual = diğer
    assert np.std(gs.regular) == pytest.approx(np.sqrt((1.0 ** 2 + 0.5 ** 2) / 2), abs=1e-9)
    assert np.std(gs.difference) == pytest.approx(
        np.sqrt((0.2 ** 2 + 0.2 ** 2 + 0.1 ** 2) / 2), abs=1e-9)
    assert np.std(gs.residual) == pytest.approx(0.1 / np.sqrt(2), abs=1e-9)
    np.testing.assert_allclose(gs.regular + gs.difference, tsa, atol=1e-9)


def test_sideband_amplitudes_are_found():
    spr, teeth = 512, 31
    a = np.arange(spr) / spr
    tsa = np.sin(2 * np.pi * teeth * a) + 0.3 * np.sin(2 * np.pi * (teeth + 2) * a)
    gs = decompose_tsa(tsa, teeth, sideband_count=3)
    sb = gs.sideband_amplitudes(1)
    assert np.max(sb) == pytest.approx(0.3, abs=1e-9)


# -------------------------------------------------------------- harmonic LS
def test_least_squares_beats_fft_bin_reading_for_close_orders():
    spr, n_rev = 512, 32
    rev = np.arange(spr * n_rev) / spr
    x = 5.0 * np.sin(2 * np.pi * rev) + 0.3 * np.sin(2 * np.pi * 0.935484 * rev + 1.0)
    fit = fit_orders(x, [1.0, 0.935484, 0.591837], spr)
    assert fit.amplitude_of(1.0) == pytest.approx(5.0, rel=1e-3)
    assert fit.amplitude_of(0.935484) == pytest.approx(0.3, rel=1e-2)
    assert fit.amplitude_of(0.591837) < 0.01


def test_remove_orders_deletes_only_targeted_components():
    spr = 256
    rev = np.arange(spr * 20) / spr
    keep = np.sin(2 * np.pi * 3.0 * rev)
    drop = 2.0 * np.sin(2 * np.pi * 1.69 * rev)
    # korunacak bileşen modele dahil edilirse çapraz konuşma yok olur
    cleaned = remove_orders(keep + drop, [1.69], spr, protect_orders=[3.0])
    np.testing.assert_allclose(cleaned, keep, atol=1e-9)
    # dahil edilmezse küçük bir yanlılık kalır (sonlu pencerede diklik bozulur)
    naive = remove_orders(keep + drop, [1.69], spr)
    assert 1e-4 < np.abs(naive - keep).max() < 0.05


def test_interfering_orders_skips_integers():
    ratios = {"S1": 1.0, "S2": 29 / 31, "S3": 29 / 49}
    inter = interfering_orders(ratios, "S1", harmonics=3)
    assert all(abs(o - round(o)) > 0.02 for o in inter)
    assert len(inter) == 6


# --------------------------------------------------------------- kurtogram
def _impulsive_signal(rep_hz=30.0, carrier=2500.0, duration=2.0, noise=0.2, seed=3):
    n = int(FS * duration)
    rng = np.random.default_rng(seed)
    x = 0.5 * np.sin(2 * np.pi * 870 * np.arange(n) / FS) + noise * rng.standard_normal(n)
    d = np.arange(400)
    ring = 3.0 * np.exp(-d / 120.0) * np.sin(2 * np.pi * carrier * d / FS)
    for it in np.arange(0, duration, 1.0 / rep_hz):
        i0 = int(it * FS)
        m = min(ring.size, n - i0)
        x[i0:i0 + m] += ring[:m]
    return x


def test_kurtogram_finds_impulsive_band_and_envelope_reveals_repetition():
    x = _impulsive_signal()
    k = fast_kurtogram(x, FS, max_level=7, min_bandwidth=200.0)
    assert k.kurtosis_map.ndim == 2
    assert k.best_kurtosis > 3.0
    assert k.best_bandwidth >= 200.0
    env = envelope_spectrum(x, FS, k.band, max_freq=150.0)
    peak_idx = int(np.argmax(env.amplitude[env.freqs > 5]))
    peak_hz = env.freqs[env.freqs > 5][peak_idx]
    assert peak_hz == pytest.approx(30.0, abs=1.0)


def test_kurtogram_stays_low_for_stationary_noise():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(int(FS * 2))
    k = fast_kurtogram(x, FS, max_level=7, min_bandwidth=200.0)
    assert k.best_kurtosis < 3.0        # Gauss gürültüde SK ~ 0


def test_spectral_kurtosis_rejects_too_few_segments():
    x = np.random.default_rng(0).standard_normal(1000)
    f, sk = spectral_kurtosis(x, FS, nperseg=512, min_segments=16)
    assert sk.size == 0


# ----------------------------------------------------------------- envelope
def test_envelope_signal_is_band_limited():
    n = int(FS)
    t = np.arange(n) / FS
    x = np.sin(2 * np.pi * 200 * t) + np.sin(2 * np.pi * 3000 * t)
    env = envelope_signal(x, FS, (2500.0, 3500.0))
    # yalnızca 3000 Hz bileşeni geçer -> zarfı neredeyse sabittir
    assert np.std(env) < 0.1


def test_envelope_order_spectrum_axis():
    spr = 128
    e = 1.0 + 0.5 * np.sin(2 * np.pi * 2.0 * np.arange(spr * 16) / spr)
    res = envelope_order_spectrum(e, spr, (100.0, 500.0), max_order=10.0)
    assert res.domain == "order"
    assert res.freqs[-1] <= 10.0
    assert res.peak_at(2.0, 0.2)[1] == pytest.approx(0.5, rel=0.05)


def test_resample_array_to_angle_tracks_speed():
    profile = constant_rpm_profile(1200.0, 5.0)      # 20 tur/s
    n = int(FS * 2)
    t = np.arange(n) / FS
    x = np.sin(2 * np.pi * 40.0 * t)                 # 2. order
    out = resample_array_to_angle(x, 0.0, FS, profile, 0.0, 32, 1.0, 128)
    assert out.size == 32 * 128
    sp = np.abs(np.fft.rfft(out)) * 2 / out.size
    orders = np.fft.rfftfreq(out.size, d=1.0 / 128)
    assert orders[int(np.argmax(sp))] == pytest.approx(2.0, abs=0.05)


# --------------------------------------------------------------- decimation
def test_minmax_decimation_preserves_extremes():
    y = np.random.default_rng(0).standard_normal(500_000)
    y[123_456] = 42.0
    y[400_000] = -37.0
    idx, vals = minmax_decimate(y, 2000)
    assert vals.size <= 2100
    assert vals.max() == pytest.approx(42.0)
    assert vals.min() == pytest.approx(-37.0)


def test_decimation_is_noop_for_small_arrays():
    y = np.arange(100.0)
    idx, vals = minmax_decimate(y, 2000)
    np.testing.assert_array_equal(vals, y)
