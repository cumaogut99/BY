"""Uçtan uca hat testleri: sentetik hata -> doğru dişli teşhisi."""

import numpy as np
import pytest

from vibrodiag.config import AnalysisConfig, AppConfig
from vibrodiag.diagnosis.thresholds import Severity
from vibrodiag.pipeline import DiagnosticPipeline
from vibrodiag.simulate import FaultSpec


def _run(sim_factory, name, faults=(), duration=16.0, rpm=1200.0, rpm_end=None,
         seed=5, config=None):
    source, profile = sim_factory(name, faults, duration, rpm, rpm_end, seed)
    pipe = DiagnosticPipeline(source, profile, config or AppConfig())
    results = list(pipe.iter_results())
    return pipe, results


def _components(report):
    return " | ".join(f.component for f in report.findings)


# ---------------------------------------------------------------- sağlıklı
def test_healthy_gearbox_reports_normal(sim_factory):
    pipe, results = _run(sim_factory, "healthy")
    assert pipe.n_blocks > 5
    last = results[-1].report
    assert last.overall_severity <= Severity.WATCH
    assert last.health_score > 90
    assert not any(f.code.startswith("R4") or f.code.startswith("R5")
                   for f in last.findings)


def test_block_plan_is_speed_locked(sim_factory):
    pipe, results = _run(sim_factory, "ramp", rpm=900.0, rpm_end=1500.0)
    # devir artarken blok süreleri kısalır ama tur sayısı sabittir
    durations = [r.block.duration for r in results]
    assert durations[0] > durations[-1]
    for r in results:
        assert r.block.n_revs == pipe.ana.revs_per_block


# ------------------------------------------------- hata -> doğru dişli/şaft
@pytest.mark.parametrize("gear_key,gear_name,teeth", [
    ("Z1", "Krank Dişlisi", 29),
    ("Z2", "Ara Mil Dişlisi", 31),
    ("Z3", "Pervane Şaftı Dişlisi", 49),
])
def test_local_crack_is_attributed_to_the_faulty_gear(sim_factory, gear_key,
                                                      gear_name, teeth):
    pipe, results = _run(sim_factory, f"crack_{gear_key}",
                         [FaultSpec("local_crack", gear_key, 1.2)])
    report = results[-1].report
    cracks = [f for f in report.findings
              if f.code in ("R4_LOCAL_TOOTH_CRACK", "R5_TOOTH_BREAKAGE")]
    assert cracks, f"hata bulunamadı: {_components(report)}"
    assert all(gear_name in f.component for f in cracks)
    assert all(f"Z={teeth}" in f.component for f in cracks)

    # indeksler de yalnızca o dişlide yükselmeli
    inds = results[-1].indicators
    assert inds[gear_key].fm4 > 4.5
    for other in inds:
        if other != gear_key:
            assert inds[other].fm4 < 4.5


@pytest.mark.parametrize("shaft_key,shaft_name", [
    ("S1", "Krank Mili"), ("S2", "Ara Mil"), ("S3", "Pervane Şaftı"),
])
def test_unbalance_is_attributed_to_the_right_shaft(sim_factory, shaft_key, shaft_name):
    pipe, results = _run(sim_factory, f"unb_{shaft_key}",
                         [FaultSpec("unbalance", shaft_key, 1.5)])
    report = results[-1].report
    unb = [f for f in report.findings if f.code == "R1_UNBALANCE"]
    assert unb, f"balanssızlık bulunamadı: {_components(report)}"
    assert unb[0].component == shaft_name


def test_misalignment_detected_with_dominant_2x(sim_factory):
    pipe, results = _run(sim_factory, "misalign", [FaultSpec("misalignment", "S2", 1.2)])
    report = results[-1].report
    mis = [f for f in report.findings if f.code == "R2_MISALIGNMENT"]
    assert mis and mis[0].component == "Ara Mil"


def test_broken_tooth_escalates_to_alarm(sim_factory):
    pipe, results = _run(sim_factory, "broken", [FaultSpec("broken_tooth", "Z3", 2.0)])
    report = results[-1].report
    assert report.overall_severity == Severity.ALARM
    assert any(f.code == "R5_TOOTH_BREAKAGE" and "Z=49" in f.component
               for f in report.findings)


def test_progressive_wear_triggers_trend_rule(sim_factory):
    pipe, results = _run(
        sim_factory, "wear_ramp",
        [FaultSpec("wear", "Z1", 1.2, ramp=True, ramp_start=0.2)],
        duration=60.0, seed=3,
    )
    codes = {f.code for f in results[-1].report.findings}
    assert "R3_DISTRIBUTED_WEAR" in codes
    # aşınmada FM4 ~3 kalmalı (lokal darbe yok)
    assert results[-1].indicators["Z1"].fm4 < 4.5


# ----------------------------------------------------------- çıktı bütünlüğü
def test_result_carries_all_plot_payloads(sim_factory):
    pipe, results = _run(sim_factory, "payload", [FaultSpec("local_crack", "Z1", 1.0)])
    res = results[-1]
    assert res.time_x.size and res.time_x.size <= pipe.ana.max_plot_points + 8
    assert res.angle_x.size and res.angle_y.size == res.angle_x.size
    assert set(res.order_spectra) == set(pipe.channels)
    assert res.kurtogram is not None and res.kurtogram.kurtosis_map.ndim == 2
    assert res.envelope is not None and res.envelope.domain == "order"
    assert set(res.tsa) == {"S1", "S2", "S3"}
    assert set(res.indicators) == {"Z1", "Z2", "Z3"}
    assert res.markers and any(m.kind == "mesh" for m in res.markers)
    row = res.indicator_row()
    assert "Z1.fm4" in row and "health_score" in row


def test_envelope_band_respects_minimum_bandwidth(sim_factory):
    pipe, results = _run(sim_factory, "band", [FaultSpec("local_crack", "Z1", 1.0)])
    res = results[-1]
    f_rot1 = res.kinematics.f_rot1
    assert res.kurtogram.best_bandwidth >= pipe.ana.kurtogram_min_bw_orders * f_rot1 * 0.99


def test_order_spectrum_peaks_at_mesh_order(sim_factory):
    pipe, results = _run(sim_factory, "mesh_peak")
    sp = results[-1].order_spectra[pipe.primary_channel]
    assert sp.amplitude_at(29.0) > 5 * sp.amplitude_at(20.0)


def test_reset_state_clears_trends(sim_factory):
    pipe, results = _run(sim_factory, "reset")
    pipe.reset_state()
    assert pipe._n_seen == 0
    fresh = pipe.analyze(0)
    assert fresh.trends["Z1"]["fm4"].n == 1


def test_custom_analysis_config_changes_block_count(sim_factory):
    source, profile = sim_factory("cfgtest", (), 16.0, 1200.0, None, 5)
    cfg = AppConfig()
    cfg.analysis = AnalysisConfig(revs_per_block=64, samples_per_rev=256)
    pipe = DiagnosticPipeline(source, profile, cfg)
    assert pipe.n_blocks > 0
    res = pipe.analyze(0)
    assert res.tsa["S1"].samples_per_rev == 256
    assert res.tsa["S1"].n_revs == 64


# --------------------------------------------- değişken devir (tarama) senaryoları
def test_orders_stay_locked_across_a_wide_speed_sweep(sim_factory):
    """600 -> 3000 d/dk run-up boyunca GMF tepesi order 29'da kalmalı."""
    pipe, results = _run(sim_factory, "sweep_wide", duration=60.0,
                         rpm=600.0, rpm_end=3000.0, seed=6)
    rpms = [r.mean_rpm for r in results]
    assert min(rpms) < 750 and max(rpms) > 2900        # tarama gerçekten geniş
    for res in results[::5]:
        sp = res.order_spectra[pipe.primary_channel]
        window = (sp.orders > 25) & (sp.orders < 33)
        peak_order = sp.orders[window][int(np.argmax(sp.amplitude[window]))]
        assert peak_order == pytest.approx(29.0, abs=0.05)


def test_healthy_sweep_produces_no_warnings(sim_factory):
    """Devir taraması tek başına hasar sinyali üretmemeli.

    Devir yükseldikçe analiz bandı genişler ve artık varyansı doğal olarak
    büyür; temel çizgiler hız kovası bazında tutulmasaydı NA4* patlar ve
    sağlıklı bir run-up hasar gibi görünürdü.
    """
    pipe, results = _run(sim_factory, "sweep_healthy", duration=60.0,
                         rpm=600.0, rpm_end=3000.0, seed=6)
    warned = [r for r in results if r.report.overall_severity >= Severity.WARNING]
    assert not warned, [f.component for f in warned[0].report.findings]


@pytest.mark.parametrize("name,rpm,rpm_end,gear_key,gear_name", [
    ("runup", 600.0, 3000.0, "Z1", "Krank Dişlisi"),
    ("coast", 2400.0, 700.0, "Z3", "Pervane Şaftı Dişlisi"),
])
def test_fault_is_found_throughout_a_sweep(sim_factory, name, rpm, rpm_end,
                                           gear_key, gear_name):
    pipe, results = _run(sim_factory, f"sweep_{name}",
                         [FaultSpec("local_crack", gear_key, 1.3)],
                         duration=60.0, rpm=rpm, rpm_end=rpm_end, seed=6)
    flagged = 0
    for res in results:
        gear_findings = [f for f in res.report.findings
                         if f.code.startswith(("R4", "R5"))
                         and f.severity >= Severity.WARNING]
        if any(gear_name in f.component for f in gear_findings):
            flagged += 1
    # hatalı dişli blokların büyük çoğunluğunda işaret edilmeli
    assert flagged >= 0.9 * len(results)

    # ve hasar indeksleri her blokta en yüksek o dişlide olmalı
    for res in results[::5]:
        worst = max(res.indicators.values(), key=lambda ci: ci.fm4)
        assert worst.gear_key == gear_key


def test_speed_bins_are_reported(sim_factory):
    pipe, results = _run(sim_factory, "bins", duration=60.0,
                         rpm=600.0, rpm_end=3000.0, seed=6)
    labels = {r.speed_bin_label for r in results}
    assert len(labels) > 3                     # tarama birçok kovaya yayılmalı
    assert all("d/dk" in lbl for lbl in labels)


def test_rpm_ripple_does_not_break_tsa(tmp_path):
    """Devirdeki dalgalanma (piston kaynaklı) order takibiyle giderilmeli."""
    from vibrodiag.simulate import SimulationSpec, simulate_to_file
    spec = SimulationSpec(duration=20.0, rpm_start=1200.0, rpm_ripple=120.0,
                          rpm_ripple_hz=0.7, faults=[], seed=6)
    src, prof = simulate_to_file(tmp_path / "r.f32", spec)
    pipe = DiagnosticPipeline(src, prof, AppConfig())
    results = list(pipe.iter_results())
    assert results
    for res in results:
        # senkron enerji oranı yüksek kalmalı: TSA bozulmamış demektir
        assert res.tsa["S1"].sync_ratio > 0.8
        assert res.report.overall_severity <= Severity.WATCH


# ------------------------------------------------- Hz tanım bölgesi spektrumu
def test_frequency_spectrum_is_produced_for_every_channel(sim_factory):
    pipe, results = _run(sim_factory, "hzspec", [FaultSpec("local_crack", "Z1", 1.2)])
    res = results[-1]
    assert set(res.spectra_hz) == set(pipe.channels)

    sp = res.spectra_hz[pipe.primary_channel]
    fs = pipe.source.sample_rate
    assert sp.freqs[-1] == pytest.approx(fs / 2, rel=0.01)     # Nyquist'e kadar
    assert sp.resolution == pytest.approx(fs / (res.block.duration * fs), rel=0.05)

    # kavrama frekansı Hz ekseninde beklenen yerde ve baskın olmalı
    gmf = res.kinematics.mesh_freq["GMF1"]
    assert sp.amplitude_at(gmf) > 5 * sp.amplitude_at(gmf * 0.6)


def test_frequency_and_order_spectra_agree_on_total_energy(sim_factory):
    """İki spektrum aynı sinyali farklı eksende gösterir; toplam enerji uyumlu."""
    pipe, results = _run(sim_factory, "energy", ())
    res = results[-1]
    ch = pipe.primary_channel
    rms_hz = res.spectra_hz[ch].total_rms
    rms_time = res.channel_stats[ch].rms
    assert rms_hz == pytest.approx(rms_time, rel=0.05)


def test_frequency_spectrum_tracks_speed_while_order_spectrum_does_not(sim_factory):
    """Devir değişince GMF Hz'de kayar, order'da sabit kalır."""
    pipe, results = _run(sim_factory, "hzshift", (), duration=60.0,
                         rpm=900.0, rpm_end=1800.0, seed=6)
    first, last = results[0], results[-1]
    ch = pipe.primary_channel

    gmf_first = first.kinematics.mesh_freq["GMF1"]
    gmf_last = last.kinematics.mesh_freq["GMF1"]
    assert gmf_last > 1.4 * gmf_first                     # devir gerçekten arttı

    # Hz ekseninde tepe kayar
    assert first.spectra_hz[ch].amplitude_at(gmf_first) > \
        5 * first.spectra_hz[ch].amplitude_at(gmf_last)
    # order ekseninde ise iki blokta da 29. order'da
    for res in (first, last):
        sp = res.order_spectra[ch]
        assert sp.amplitude_at(29.0) > 5 * sp.amplitude_at(20.0)
