"""Veri kaynağı, akış dönüşümü ve devir profili testleri."""

import numpy as np
import pytest

from vibrodiag.io.ingest import array_to_binary, ensure_binary, text_to_binary
from vibrodiag.io.sources import InMemorySource, RawBinarySource, open_source
from vibrodiag.io.tacho import RpmProfile, constant_rpm_profile, rpm_from_tacho_pulses


def test_inmemory_source_read_and_channels():
    data = np.arange(300, dtype=np.float32).reshape(100, 3)
    src = InMemorySource(data, 10_000.0, ("X", "Y", "Z"))
    assert src.n_samples == 100 and src.n_channels == 3
    assert src.duration == pytest.approx(0.01)
    block = src.read(10, 5, ["Z"])
    assert block.shape == (5, 1)
    np.testing.assert_allclose(block[:, 0], data[10:15, 2])


def test_read_clips_out_of_range_requests():
    src = InMemorySource(np.zeros((50, 1), np.float32), 1000.0, ("X",))
    assert src.read(40, 100).shape[0] == 10
    assert src.read(80, 10).shape[0] == 0


def test_read_channel_reuses_output_buffer():
    src = InMemorySource(np.random.randn(500, 2).astype(np.float32), 1000.0, ("A", "B"))
    buf = np.empty(128, dtype=np.float32)
    out = src.read_channel(0, 128, "B", out=buf)
    assert out.base is buf or out is buf          # kopya değil, görünüm
    np.testing.assert_allclose(out, src.read(0, 128, ["B"])[:, 0])


def test_binary_roundtrip_with_sidecar(tmp_path):
    data = np.random.randn(2000, 3).astype(np.float32)
    path = tmp_path / "d.f32"
    array_to_binary(data, path, 10_000.0, ("X", "Y", "Z"))
    src = open_source(path)                        # meta yan dosyadan okunur
    assert isinstance(src, RawBinarySource)
    assert src.sample_rate == 10_000.0
    np.testing.assert_allclose(src.read(0, 2000), data, rtol=1e-6)


def test_text_to_binary_streams_in_small_chunks(tmp_path):
    data = np.random.randn(3000, 3).astype(np.float32)
    csv = tmp_path / "raw.csv"
    with open(csv, "w") as fh:
        fh.write("X,Y,Z\n")
        for row in data:
            fh.write("%.6f,%.6f,%.6f\n" % tuple(row))
    # chunk boyutu dosyadan çok küçük: akış yolunun doğruluğunu zorlar
    src = text_to_binary(csv, tmp_path / "out.f32", 10_000.0, chunk_bytes=1024)
    assert src.n_samples == 3000
    np.testing.assert_allclose(src.read(0, 3000), data, atol=1e-5)


def test_ensure_binary_uses_cache(tmp_path):
    csv = tmp_path / "raw.csv"
    csv.write_text("\n".join("1.0,2.0,3.0" for _ in range(100)))
    first = ensure_binary(csv, tmp_path / "cache", 1000.0, ("X", "Y", "Z"))
    second = ensure_binary(csv, tmp_path / "cache", 1000.0, ("X", "Y", "Z"))
    assert first.path == second.path
    assert second.n_samples == 100


# --------------------------------------------------------------- tacho
def test_cumulative_revolutions_match_analytic_integral():
    # rpm(t) = 600 + 120 t  ->  theta(t) = 10 t + t^2
    t = np.linspace(0, 10, 201)
    p = RpmProfile(t, 600 + 120 * t)
    for tt in (0.0, 2.5, 7.3, 10.0):
        assert float(p.revs_at(tt)) == pytest.approx(10 * tt + tt ** 2, rel=1e-6)


def test_mean_rpm_between_uses_angle_difference():
    t = np.linspace(0, 10, 201)
    p = RpmProfile(t, 600 + 120 * t)
    assert p.mean_rpm_between(2, 4) == pytest.approx(960.0, rel=1e-6)


def test_time_at_revs_inverts_theta():
    p = constant_rpm_profile(1200.0, 10.0)         # 20 tur/s
    t = p.time_at_revs(np.array([0.0, 20.0, 100.0]), 0.0, 10.0)
    np.testing.assert_allclose(t, [0.0, 1.0, 5.0], atol=1e-6)


def test_is_steady_detects_ramp():
    t = np.linspace(0, 10, 201)
    p = RpmProfile(t, 600 + 120 * t)
    assert not p.is_steady(0, 10)
    assert p.is_steady(5.0, 5.05)


def test_rpm_from_pulses():
    p = rpm_from_tacho_pulses(np.arange(0, 2, 0.05))
    assert p.mean_rpm == pytest.approx(1200.0, rel=1e-9)


def test_profile_rejects_bad_input():
    with pytest.raises(ValueError):
        RpmProfile([0.0], [100.0])
    with pytest.raises(ValueError):
        RpmProfile([0.0, 1.0], [100.0, -5.0])
