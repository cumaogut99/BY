"""Kinematik ve konfigürasyon testleri."""

import pytest

from vibrodiag.config import AppConfig, GearboxConfig
from vibrodiag.kinematics import compute_state, required_samples_per_rev


def test_shaft_ratios_match_specification():
    gb = GearboxConfig()
    assert gb.shaft_ratio("S1") == pytest.approx(1.0)
    assert gb.shaft_ratio("S2") == pytest.approx(29 / 31)
    # şartnamedeki f_rot3 = f_rot1 * 29/49
    assert gb.shaft_ratio("S3") == pytest.approx(29 / 49)


def test_frequencies_at_1800_rpm():
    st = compute_state(GearboxConfig(), 1800.0)
    assert st.f_rot1 == pytest.approx(30.0)
    assert st.f_rot2 == pytest.approx(30.0 * 29 / 31)
    assert st.f_rot3 == pytest.approx(30.0 * 29 / 49)
    assert st.mesh_freq["GMF1"] == pytest.approx(st.f_rot1 * 29)
    # ara dişli düzeninde GMF2 = f_rot2 * 31 = f_rot3 * 49
    assert st.mesh_freq["GMF2"] == pytest.approx(st.f_rot2 * 31)
    assert st.mesh_freq["GMF2"] == pytest.approx(st.f_rot3 * 49)


def test_idler_layout_is_degenerate_and_reported():
    gb = GearboxConfig()
    assert gb.is_idler
    assert gb.gmf_degenerate
    assert [g.key for g in gb.gears] == ["Z1", "Z2", "Z3"]


def test_separate_stage2_pinion_changes_kinematics():
    gb = GearboxConfig(stage2_pinion_teeth=17)
    assert not gb.is_idler
    assert not gb.gmf_degenerate
    assert "Z2B" in [g.key for g in gb.gears]
    assert gb.shaft_ratio("S3") == pytest.approx((29 / 31) * (17 / 49))
    assert gb.mesh_order("GMF2") == pytest.approx(gb.shaft_ratio("S2") * 17)


def test_markers_cover_shafts_meshes_and_sidebands():
    st = compute_state(GearboxConfig(), 1200.0, mesh_harmonics=2,
                       shaft_harmonics=2, sideband_count=2)
    kinds = {m.kind for m in st.markers}
    assert kinds == {"shaft", "mesh", "sideband"}
    for m in st.markers:
        assert m.frequency == pytest.approx(m.order * st.f_rot1)


def test_required_samples_per_rev_is_power_of_two():
    n = required_samples_per_rev(GearboxConfig(), mesh_harmonics=3)
    assert n & (n - 1) == 0
    assert n >= 4 * 29 * 3


def test_config_roundtrip(tmp_path):
    cfg = AppConfig()
    path = tmp_path / "cfg.json"
    cfg.save(path)
    back = AppConfig.load(path)
    assert back.gearbox.to_dict() == cfg.gearbox.to_dict()
    assert back.analysis.samples_per_rev == cfg.analysis.samples_per_rev
