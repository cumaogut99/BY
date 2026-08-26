"""Zaman ekseni LOD piramidi (`.tlod`) testleri.

Kritik iddialar:
  * Tepe değerler (tek örneklik darbeler) hiçbir katmanda kaybolmaz.
  * Piramitten okuma ham veri boyutundan bağımsız sayıda örnek dokunur.
  * Piramit yeniden üretilmez (önbellek), kaynak değişirse geçersizleşir.
"""

import json

import numpy as np
import pytest

from vibrodiag.io import lod as L
from vibrodiag.io.ingest import array_to_binary
from vibrodiag.io.sources import InMemorySource, open_source


@pytest.fixture
def spiky(tmp_path):
    """Bilinen tepe noktaları olan çok kanallı ham dosya."""
    rng = np.random.default_rng(7)
    n = 300_000
    data = rng.standard_normal((n, 3)).astype(np.float32) * 0.1
    data[123_457, 0] = 9.5           # tek örneklik pozitif tepe
    data[201_003, 1] = -7.25         # tek örneklik negatif tepe
    path = tmp_path / "spiky.f32"
    array_to_binary(data, path, 10_000.0, ("X", "Y", "Z"))
    return data, open_source(path)


def test_pyramid_preserves_single_sample_peaks(spiky, tmp_path):
    data, src = spiky
    pyramid = L.build_lod(src, tmp_path / "spiky.f32.tlod")
    prov = L.EnvelopeProvider(src, pyramid)

    _, lo, hi = prov.read(0.0, src.duration, "X", max_points=200)
    assert float(hi.max()) == pytest.approx(9.5, abs=1e-5), "pozitif tepe kayboldu"
    _, lo, hi = prov.read(0.0, src.duration, "Y", max_points=200)
    assert float(lo.min()) == pytest.approx(-7.25, abs=1e-5), "negatif tepe kayboldu"
    pyramid.close()
    src.close()


def test_pyramid_envelope_matches_raw_minmax(spiky, tmp_path):
    """Kaba katmanın min/max'ı gerçek min/max ile aynı olmalı."""
    data, src = spiky
    pyramid = L.build_lod(src, tmp_path / "spiky.f32.tlod")
    prov = L.EnvelopeProvider(src, pyramid)
    _, lo, hi = prov.read(0.0, src.duration, "Z", max_points=64)
    assert float(hi.max()) == pytest.approx(float(data[:, 2].max()), abs=1e-5)
    assert float(lo.min()) == pytest.approx(float(data[:, 2].min()), abs=1e-5)
    pyramid.close()
    src.close()


def test_pyramid_is_small_relative_to_raw(spiky, tmp_path):
    _, src = spiky
    out = tmp_path / "spiky.f32.tlod"
    pyramid = L.build_lod(src, out)
    raw = (tmp_path / "spiky.f32").stat().st_size
    # katman 0 ham verinin ~1/32'si, üst katmanlar 1/3 kadar daha ekler
    assert out.stat().st_size < raw * 0.06
    pyramid.close()
    src.close()


def test_reading_touches_only_a_slice(spiky, tmp_path):
    """Dar bir aralık istendiğinde tüm piramit okunmamalı."""
    _, src = spiky
    pyramid = L.build_lod(src, tmp_path / "spiky.f32.tlod")
    span = src.n_samples // 5              # katman 0 bu aralıkta hâlâ yeterli
    level = pyramid.pick_level(span, 100)
    assert level is not None, "dar aralık için katman seçilemedi"
    lv = pyramid.levels[level]
    assert span // lv.factor >= 100
    got = pyramid.read_envelope(0, 0, span, 100)
    assert got is not None and got[0].size <= 200
    pyramid.close()
    src.close()


def test_zoom_beyond_pyramid_falls_back_to_raw(spiky, tmp_path):
    """Katman 0'dan daha yakına inildiğinde ham veri okunur (tepe korunur)."""
    data, src = spiky
    pyramid = L.build_lod(src, tmp_path / "spiky.f32.tlod")
    prov = L.EnvelopeProvider(src, pyramid)
    t_peak = 123_457 / src.sample_rate
    assert pyramid.pick_level(int(0.02 * src.sample_rate), 2000) is None
    _, lo, hi = prov.read(t_peak - 0.01, t_peak + 0.01, "X", max_points=2000)
    assert float(hi.max()) == pytest.approx(9.5, abs=1e-5)
    pyramid.close()
    src.close()


def test_ensure_lod_reuses_cache_and_detects_change(spiky, tmp_path):
    _, src = spiky
    first = L.ensure_lod(src, tmp_path)
    assert first is not None
    path = first.path
    mtime = path.stat().st_mtime_ns
    first.close()

    second = L.ensure_lod(src, tmp_path)                 # önbellekten
    assert second is not None and second.path == path
    assert path.stat().st_mtime_ns == mtime, "piramit gereksiz yere yeniden üretildi"
    second.close()

    # başlıktaki kaynak damgası bozulursa piramit yeniden üretilir
    raw = path.read_bytes()
    (hlen,) = np.frombuffer(raw[8:12], dtype="<u4")
    header = json.loads(raw[12:12 + int(hlen)].decode("utf-8"))
    header["source"]["n_samples"] += 1
    blob = json.dumps(header).encode("utf-8")
    patched = bytearray(raw)
    patched[8:12] = np.array([len(blob)], dtype="<u4").tobytes()
    patched[12:12 + len(blob)] = blob
    patched[12 + len(blob):L.HEADER_BLOCK] = b"\x00" * (L.HEADER_BLOCK - 12 - len(blob))
    path.write_bytes(bytes(patched))

    third = L.ensure_lod(src, tmp_path)
    assert third is not None and third.matches(src), "eski piramit yenilenmedi"
    third.close()
    src.close()


def test_corrupt_pyramid_is_rebuilt(spiky, tmp_path):
    _, src = spiky
    built = L.ensure_lod(src, tmp_path)
    assert built is not None
    path = built.path
    built.close()
    path.write_bytes(b"bozuk veri")
    again = L.ensure_lod(src, tmp_path)
    assert again is not None and again.matches(src)
    again.close()
    src.close()


def test_provider_without_pyramid_reads_in_chunks():
    """Piramit yoksa da zarf sabit bellekle üretilir (bellek içi kaynak)."""
    rng = np.random.default_rng(1)
    data = rng.standard_normal((50_000, 2)).astype(np.float32)
    data[31_415, 0] = 12.0
    src = InMemorySource(data, 5_000.0, ("A", "B"))
    prov = L.EnvelopeProvider(src, None)
    t, lo, hi = prov.read(0.0, src.duration, "A", max_points=500)
    assert 0 < t.size <= 501
    assert float(hi.max()) == pytest.approx(12.0, abs=1e-5)
    assert float(lo.min()) == pytest.approx(float(data[:, 0].min()), abs=1e-5)


def test_in_memory_source_has_no_pyramid_path():
    src = InMemorySource(np.zeros((10, 1), np.float32), 100.0, ("A",))
    assert L.lod_path_for(src) is None
    assert L.ensure_lod(src) is None
