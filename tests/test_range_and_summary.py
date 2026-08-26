"""Aralık seçimi, durum bozmayan blok hesabı ve skaler özet deposu testleri."""

import numpy as np
import pytest

from vibrodiag.config import AppConfig
from vibrodiag.dsp.order_tracking import plan_blocks
from vibrodiag.io.tacho import constant_rpm_profile
from vibrodiag.pipeline import DiagnosticPipeline
from vibrodiag.summary import BlockSummaryStore


# ------------------------------------------------------------ aralık planlama
def test_plan_blocks_respects_t_end():
    profile = constant_rpm_profile(1200.0, 60.0)
    full = plan_blocks(profile, 60.0, revs_per_block=32)
    part = plan_blocks(profile, 60.0, revs_per_block=32, t_start=10.0, t_end=25.0)
    assert 0 < len(part) < len(full)
    assert part[0].t0 >= 10.0 - 1e-9
    assert part[-1].t1 <= 25.0 + 1e-9


def test_plan_blocks_empty_when_range_is_inverted_or_tiny():
    profile = constant_rpm_profile(1200.0, 60.0)
    assert plan_blocks(profile, 60.0, revs_per_block=32, t_start=30.0, t_end=10.0) == []
    assert plan_blocks(profile, 60.0, revs_per_block=32, t_start=10.0, t_end=10.05) == []


def test_plan_blocks_clamps_t_end_to_the_record(sim_factory):
    profile = constant_rpm_profile(1200.0, 20.0)
    blocks = plan_blocks(profile, 20.0, revs_per_block=32, t_end=1e6)
    assert blocks and blocks[-1].t1 <= 20.0 + 1e-9


def test_pipeline_range_limits_blocks(sim_factory):
    source, profile = sim_factory("rangepipe", (), 40.0)
    full = DiagnosticPipeline(source, profile, AppConfig())
    part = DiagnosticPipeline(source, profile, AppConfig(), t_start=10.0, t_end=25.0)
    assert 0 < part.n_blocks < full.n_blocks
    assert part.blocks[0].t0 >= 10.0 - 1e-6
    assert part.blocks[-1].t1 <= 25.0 + 1e-6


def test_block_at_time_finds_the_covering_block(sim_factory):
    source, profile = sim_factory("blockat", (), 30.0)
    pipe = DiagnosticPipeline(source, profile, AppConfig())
    for index in (0, pipe.n_blocks // 2, pipe.n_blocks - 1):
        block = pipe.blocks[index]
        mid = 0.5 * (block.t0 + block.t1)
        assert pipe.block_at_time(mid) == index
    # aralık dışı istekler kırpılır
    assert pipe.block_at_time(-5.0) == 0
    assert pipe.block_at_time(1e6) == pipe.n_blocks - 1


# ------------------------------------------------ durum bozmayan blok hesabı
def test_preview_does_not_disturb_sequential_state(sim_factory):
    """İmleç önizlemesi trend/NA4* temel çizgilerini bozmamalı.

    Aynı bloklar iki kez taranır; ikinci taramanın arasına ileri bloklara
    yapılan `update_state=False` çağrıları serpiştirilir. Sonuçlar birebir
    aynı çıkmalıdır.
    """
    source, profile = sim_factory("preview", (), 24.0)
    clean = DiagnosticPipeline(source, profile, AppConfig())
    baseline = [clean.analyze(i).indicator_row() for i in range(6)]

    mixed = DiagnosticPipeline(source, profile, AppConfig())
    rows = []
    for i in range(6):
        rows.append(mixed.analyze(i).indicator_row())
        mixed.analyze(min(i + 3, mixed.n_blocks - 1), update_state=False)
        mixed.analyze(0, update_state=False)

    assert [sorted(r) for r in rows] == [sorted(r) for r in baseline]
    for got, want in zip(rows, baseline):
        for key in want:
            assert got[key] == pytest.approx(want[key], rel=1e-9, abs=1e-12), key


def test_preview_is_repeatable(sim_factory):
    """Aynı blok iki kez önizlenince aynı sonucu vermeli (durum sızmıyor)."""
    source, profile = sim_factory("repeat", (), 20.0)
    pipe = DiagnosticPipeline(source, profile, AppConfig())
    first = pipe.analyze(3, update_state=False).indicator_row()
    second = pipe.analyze(3, update_state=False).indicator_row()
    for key in first:
        assert first[key] == pytest.approx(second[key], rel=1e-9, abs=1e-12), key


# ------------------------------------------------------------- özet deposu
def test_summary_store_grows_and_keeps_order():
    store = BlockSummaryStore(capacity=16)
    for i in range(200):
        store.append_row({"block": float(i), "t0": i * 0.5, "Z1.fm4": 3.0 + i})
    assert len(store) == 200
    assert store.column("block").tolist() == [float(i) for i in range(200)]
    assert store.column("Z1.fm4")[-1] == pytest.approx(202.0)
    assert store.last("t0") == pytest.approx(99.5)


def test_summary_store_backfills_late_columns():
    store = BlockSummaryStore(capacity=8)
    store.append_row({"block": 0.0})
    store.append_row({"block": 1.0, "Z2.rms": 5.0})
    col = store.column("Z2.rms")
    assert np.isnan(col[0]) and col[1] == pytest.approx(5.0)
    # sonradan eksilen sütun da NaN ile doldurulur
    store.append_row({"block": 2.0})
    assert np.isnan(store.column("Z2.rms")[2])


def test_summary_store_memory_is_linear_in_columns():
    store = BlockSummaryStore(capacity=64)
    for i in range(64):
        store.append_row({"block": float(i), "Z1.fm4": 1.0, "Z1.rms": 2.0})
    assert store.bytes_per_block == sum(
        8 if name in ("block", "t0", "t1") else 4 for name in store.columns
    )
    assert store.nbytes() == store.bytes_per_block * store.capacity


def test_summary_store_rows_and_clear(sim_factory):
    source, profile = sim_factory("storerows", (), 16.0)
    pipe = DiagnosticPipeline(source, profile, AppConfig())
    store = BlockSummaryStore()
    for i in range(3):
        store.append(pipe.analyze(i))
    rows = list(store.rows())
    assert len(rows) == 3
    assert all("health_score" in r and "t1" in r for r in rows)
    assert store.gear_keys(), "dişli sütunları türetilemedi"
    store.clear()
    assert len(store) == 0 and store.column("block").size == 0
