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


# --------------------------------------------- gerçek dünya CSV düzenleri
def test_sniff_detects_time_column_and_sample_rate(tmp_path):
    from vibrodiag.io.ingest import sniff_text_file
    csv = tmp_path / "olcum.csv"
    with open(csv, "w") as fh:
        fh.write("Time [s],AccX [g],AccY [g],AccZ [g]\n")
        for i in range(50):
            fh.write(f"{i / 10000.0:.6f},0.1,0.2,0.3\n")
    fmt = sniff_text_file(csv)
    assert fmt.n_cols == 4
    assert fmt.delimiter == ","
    assert fmt.time_column == 0
    assert fmt.sample_rate == pytest.approx(10_000.0, rel=1e-3)
    assert fmt.data_columns == [1, 2, 3]
    # boşluk içeren kolon adları parçalanmamalı
    assert fmt.header == ["Time [s]", "AccX [g]", "AccY [g]", "AccZ [g]"]


def test_time_column_is_dropped_automatically(tmp_path):
    data = np.random.randn(400, 3).astype(np.float32)
    csv = tmp_path / "with_time.csv"
    with open(csv, "w") as fh:
        fh.write("t,X,Y,Z\n")
        for i, row in enumerate(data):
            fh.write("%.6f,%.5f,%.5f,%.5f\n" % (i / 10_000.0, *row))
    src = text_to_binary(csv, tmp_path / "o.f32", 10_000.0, ("X", "Y", "Z"))
    assert src.n_samples == 400
    np.testing.assert_allclose(src.read(0, 400), data, atol=1e-4)


def test_index_column_is_detected_but_not_used_for_sample_rate(tmp_path):
    from vibrodiag.io.ingest import sniff_text_file
    csv = tmp_path / "idx.csv"
    with open(csv, "w") as fh:
        fh.write("n,X,Y,Z\n")
        for i in range(40):
            fh.write(f"{i},0.1,0.2,0.3\n")
    fmt = sniff_text_file(csv)
    assert fmt.index_column == 0
    assert fmt.time_column is None
    assert fmt.sample_rate is None          # sıra no'dan Fs türetilemez
    assert fmt.data_columns == [1, 2, 3]


def test_no_time_column_when_first_column_is_vibration(tmp_path):
    from vibrodiag.io.ingest import sniff_text_file
    csv = tmp_path / "plain.csv"
    rng = np.random.default_rng(0)
    with open(csv, "w") as fh:
        for row in rng.standard_normal((40, 3)):
            fh.write("%.5f,%.5f,%.5f\n" % tuple(row))
    fmt = sniff_text_file(csv)
    assert fmt.time_column is None and fmt.index_column is None
    assert fmt.data_columns == [0, 1, 2]


def test_usecols_overrides_detection(tmp_path):
    data = np.random.randn(200, 5).astype(np.float32)
    csv = tmp_path / "many.csv"
    with open(csv, "w") as fh:
        for row in data:
            fh.write(",".join("%.5f" % v for v in row) + "\n")
    src = text_to_binary(csv, tmp_path / "sel.f32", 10_000.0, ("X", "Y", "Z"),
                         usecols=[4, 2, 0])
    np.testing.assert_allclose(src.read(0, 200)[:, 0], data[:, 4], atol=1e-4)
    np.testing.assert_allclose(src.read(0, 200)[:, 2], data[:, 0], atol=1e-4)


def test_column_mismatch_gives_actionable_error(tmp_path):
    csv = tmp_path / "wide.csv"
    with open(csv, "w") as fh:
        for _ in range(20):
            fh.write("0.1,0.2,0.3,0.4,0.5,0.6\n")
    with pytest.raises(ValueError, match="usecols"):
        text_to_binary(csv, tmp_path / "x.f32", 10_000.0, ("X", "Y", "Z"))


def test_cache_key_depends_on_column_selection(tmp_path):
    from vibrodiag.io.ingest import cached_binary_path
    csv = tmp_path / "c.csv"
    csv.write_text("\n".join("1,2,3,4" for _ in range(30)))
    a = cached_binary_path(csv, tmp_path, usecols=[1, 2, 3])
    b = cached_binary_path(csv, tmp_path, usecols=[0, 1, 2])
    assert a != b


# --------------------------------------- eşlenmiş sayfaların bırakılması
def test_release_pages_keeps_data_readable(tmp_path):
    """Eşleme yenilendikten sonra da aynı veri okunmalı."""
    import numpy as np
    from vibrodiag.io.ingest import array_to_binary
    from vibrodiag.io.sources import open_source

    rng = np.random.default_rng(3)
    data = rng.standard_normal((20_000, 3)).astype(np.float32)
    path = tmp_path / "rel.f32"
    array_to_binary(data, path, 1000.0, ("X", "Y", "Z"))

    src = open_source(path)
    before = src.read_channel(5_000, 4_000, "Y").copy()
    src.release_pages()
    after = src.read_channel(5_000, 4_000, "Y")
    assert np.array_equal(before, after)
    assert src.n_samples == 20_000
    src.release_pages()
    assert np.allclose(src.read(0, 10)[:, 0], data[:10, 0])
    src.close()


def test_release_pages_is_safe_while_another_thread_reads(tmp_path):
    """Okuma sürerken eşleme yenilenirse süreç çökmemeli (kilit korumalı)."""
    import threading

    import numpy as np
    from vibrodiag.io.ingest import array_to_binary
    from vibrodiag.io.sources import open_source

    data = np.arange(60_000 * 2, dtype=np.float32).reshape(60_000, 2)
    path = tmp_path / "race.f32"
    array_to_binary(data, path, 1000.0, ("A", "B"))
    src = open_source(path)

    errors: list[BaseException] = []
    stop = threading.Event()

    def _reader() -> None:
        try:
            while not stop.is_set():
                got = src.read_channel(1_000, 5_000, "A")
                assert got[0] == data[1_000, 0]
        except BaseException as exc:                      # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_reader)
    thread.start()
    try:
        for _ in range(60):
            src.release_pages()
    finally:
        stop.set()
        thread.join(10)
    assert not errors, f"eşzamanlı okuma/yenileme hatası: {errors[0]!r}"
    src.close()


def test_in_memory_source_release_pages_is_a_noop():
    import numpy as np
    from vibrodiag.io.sources import InMemorySource

    src = InMemorySource(np.ones((100, 1), np.float32), 100.0, ("A",))
    src.release_pages()                       # tanımlı olmalı, veri kaybolmamalı
    assert float(src.read_channel(0, 100, "A").sum()) == 100.0
