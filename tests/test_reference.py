"""Referans (sağlam parmak izi) tabanlı teşhis testleri.

Senaryo: dişli kutusu motora takılı ölçülüyor. Motorun ateşleme darbeleri
ve krank harmonikleri krank ile senkrondur; mutlak eşikli kurallar bunları
"krank dişlisi çatlağı" ve "kaçıklık" sanar. Referans kıyası ise motor
imzasını sağlam kayıtlarda da gördüğü için sadeleştirir.
"""

import json

import pytest

from vibrodiag.config import AppConfig
from vibrodiag.diagnosis.thresholds import Severity
from vibrodiag.reference import (
    AbsoluteSummary, ComparisonSettings, Fingerprint, Reference,
    analyze_recording, compare, feature_spec,
)
from vibrodiag.simulate import FaultSpec, SimulationSpec, simulate_to_file

ENGINE = dict(engine_orders=((2.0, 0.6), (4.0, 0.25), (1.0, 0.2)), engine_firing=3.0)


@pytest.fixture(scope="module")
def engine_unit(tmp_path_factory):
    """Motora takılı ünite kaydı üretir: (isim, seed, kazanç, kavrama, hatalar)."""
    root = tmp_path_factory.mktemp("engine")
    cache = {}

    def _make(name, seed, gain=1.0, mesh=1.0, faults=(), rpm=1200.0, rpm_end=None):
        if name not in cache:
            spec = SimulationSpec(
                duration=16.0, rpm_start=rpm, rpm_end=rpm_end, seed=seed, gain=gain,
                mesh_amp=(1.0 * mesh, 0.45 * mesh, 0.2 * mesh), faults=list(faults),
                **ENGINE)
            cache[name] = simulate_to_file(root / f"{name}.f32", spec)
        return cache[name]

    return _make


@pytest.fixture(scope="module")
def reference(engine_unit):
    fps, ch = [], None
    units = [(1.0, 1.0), (1.08, 0.93), (0.94, 1.06), (1.03, 1.0)]
    for i, (gain, mesh) in enumerate(units):
        src, prof = engine_unit(f"ref{i}", 10 + i, gain, mesh)
        ra = analyze_recording(src, prof, name=f"ref{i}", channel=ch)
        ch = ra.channel
        fps.append(ra.fingerprint)
    return Reference(fps)


def _analyse(engine_unit, reference, name, seed, **kw):
    src, prof = engine_unit(name, seed, **kw)
    ra = analyze_recording(src, prof, name=name, channel=reference.channel)
    return ra, compare(ra.fingerprint, reference)


def _components(report, min_level=Severity.WARNING):
    return {f.component for f in report.findings if f.severity >= min_level}


def test_absolute_rules_false_alarm_on_engine_signature(engine_unit, reference):
    """Problemin kendisi: sağlam ünite mutlak eşiklerle ARIZALI görünür."""
    ra, _ = _analyse(engine_unit, reference, "healthy", 99, gain=0.97, mesh=1.04)
    assert ra.absolute.overall_severity >= Severity.WARNING


def test_healthy_unit_is_normal_against_reference(engine_unit, reference):
    _, cmp_ = _analyse(engine_unit, reference, "healthy", 99, gain=0.97, mesh=1.04)
    assert cmp_.report.overall_severity == Severity.OK, cmp_.report.as_text()
    assert max(d.z for d in cmp_.deviations) < 3.0


@pytest.mark.parametrize("fault,expected", [
    (FaultSpec("local_crack", "Z2", 0.6), "Ara Mil Dişlisi"),
    (FaultSpec("local_crack", "Z3", 0.6), "Pervane Şaftı Dişlisi"),
    (FaultSpec("unbalance", "S3", 0.3), "Pervane Şaftı"),
    (FaultSpec("misalignment", "S1", 0.3), "Krank Mili"),
])
def test_faults_are_localised(engine_unit, reference, fault, expected):
    _, cmp_ = _analyse(engine_unit, reference, f"{fault.kind}{fault.target}", 50,
                       faults=[fault])
    comps = _components(cmp_.report)
    assert comps, cmp_.report.as_text()
    assert all(c.startswith(expected) for c in comps), cmp_.report.as_text()
    # motor imzası yüzünden başka bileşen suçlanmamalı
    worst = cmp_.report.findings[0]
    assert worst.component.startswith(expected)


def test_misalignment_and_unbalance_titles(engine_unit, reference):
    _, mis = _analyse(engine_unit, reference, "misalignmentS1", 50,
                      faults=[FaultSpec("misalignment", "S1", 0.3)])
    _, unb = _analyse(engine_unit, reference, "unbalanceS3", 50,
                      faults=[FaultSpec("unbalance", "S3", 0.3)])
    assert mis.report.findings[0].code == "REF-MISALIGN"
    assert unb.report.findings[0].code == "REF-UNBALANCE"


def test_wear_shows_as_shared_mesh_finding(engine_unit, reference):
    _, cmp_ = _analyse(engine_unit, reference, "wear", 60,
                       faults=[FaultSpec("wear", "Z1", 1.5)])
    codes = {f.code for f in cmp_.report.findings if f.severity >= Severity.WATCH}
    assert "REF-WEAR" in codes, cmp_.report.as_text()
    assert "REF-GEAR" not in codes


def test_self_check_flags_a_faulty_reference_member(engine_unit, reference):
    src, prof = engine_unit("badref", 70, faults=[FaultSpec("local_crack", "Z2", 0.6)])
    bad = analyze_recording(src, prof, name="badref", channel=reference.channel)
    polluted = Reference(reference.recordings + [bad.fingerprint])
    checks = dict((n, lvl) for n, lvl, _ in polluted.self_check())
    assert checks["badref"] >= Severity.WARNING
    assert all(checks[f"ref{i}"] <= Severity.WATCH for i in range(4))


def test_reference_roundtrip(tmp_path, reference):
    path = tmp_path / "ref.json"
    reference.save(path)
    loaded = Reference.load(path)
    assert len(loaded) == len(reference)
    assert loaded.channel == reference.channel
    assert set(loaded.stats) == set(reference.stats)
    k = next(iter(reference.stats))
    key = "Z1.fm4"
    assert loaded.stats[k][key].center == pytest.approx(reference.stats[k][key].center)
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "vibrodiag-reference"
    with pytest.raises(ValueError):
        (tmp_path / "x.json").write_text("{}", encoding="utf-8")
        Reference.load(tmp_path / "x.json")


def test_channel_mismatch_is_rejected(reference):
    fp = reference.recordings[0]
    other = Fingerprint.from_dict({**fp.to_dict(), "channel": "Z"})
    with pytest.raises(ValueError):
        compare(other, reference)
    with pytest.raises(ValueError):
        Reference([fp]).add(other)


def test_empty_reference_raises(reference):
    with pytest.raises(ValueError):
        compare(reference.recordings[0], Reference())


def test_nearest_speed_bin_fallback(engine_unit, reference):
    """Referansta olmayan devirde en yakın aralık kullanılır ve not düşülür."""
    _, cmp_ = _analyse(engine_unit, reference, "fast", 80, rpm=1500.0)
    assert any("EN YAKIN" in n for n in cmp_.report.notes)


def test_small_reference_warns(reference):
    small = Reference(reference.recordings[:2])
    cmp_ = compare(reference.recordings[3], small)
    assert any("3'ten az" in n for n in cmp_.report.notes)


def test_settings_levels():
    st = ComparisonSettings()
    assert st.level(2.0, 2.0, True) == Severity.OK
    assert st.level(4.0, 2.0, True) == Severity.WATCH
    assert st.level(6.0, 2.0, False) == Severity.WARNING
    assert st.level(9.0, 2.0, False) == Severity.ALARM
    # genlikte küçük oran: z yüksek olsa bile anlamsız
    assert st.level(9.0, 1.1, True) == Severity.OK


def test_feature_spec_lookup():
    assert feature_spec("Z1.fm4").label == "FM4"
    assert feature_spec("S2.amp_1x").scope == "shaft"
    assert feature_spec("overall.rms").scope == "overall"
    assert feature_spec("Z1.unknown") is None


def test_absolute_summary_requires_persistence():
    from vibrodiag.diagnosis.rules import DiagnosticReport, Finding
    s = AbsoluteSummary()
    alarm = Finding("R4", "Çatlak", "Z1", Severity.ALARM, ["x"], confidence=1.0)
    for i in range(10):
        s.add(DiagnosticReport(findings=[alarm] if i < 3 else []))
    rep = s.report()
    assert rep.findings[0].severity == Severity.WATCH        # %30 -> izle
    s2 = AbsoluteSummary()
    s2.add(DiagnosticReport(findings=[alarm]))
    for _ in range(9):
        s2.add(DiagnosticReport())
    assert s2.report().findings == []                         # %10 -> yok


def test_analyze_recording_can_stop(engine_unit):
    src, prof = engine_unit("stop", 90)
    calls = []
    ra = analyze_recording(src, prof, on_progress=lambda d, t: calls.append(d),
                           should_stop=lambda: len(calls) >= 3)
    assert not ra.completed and ra.n_blocks == 3


def test_cli_reference_and_compare(engine_unit, tmp_path, capsys):
    from vibrodiag.cli import main
    ref = tmp_path / "ref.json"
    for i in range(3):
        src, _ = engine_unit(f"ref{i}", 10 + i)
        assert main(["reference", "add", "--ref", str(ref), "--data", str(src.path),
                     "--constant-rpm", "1200", "--name", f"s{i}"]) == 0
    assert main(["reference", "show", "--ref", str(ref)]) == 0
    assert "3 kayıt" in capsys.readouterr().out

    healthy, _ = engine_unit("healthy", 99, gain=0.97, mesh=1.04)
    assert main(["compare", "--ref", str(ref), "--data", str(healthy.path),
                 "--constant-rpm", "1200"]) == 0
    assert "GENEL DURUM: NORMAL" in capsys.readouterr().out

    faulty, _ = engine_unit("local_crackZ2", 50, faults=[FaultSpec("local_crack", "Z2", 0.6)])
    assert main(["compare", "--ref", str(ref), "--data", str(faulty.path),
                 "--constant-rpm", "1200"]) == 1
    assert "Ara Mil Dişlisi" in capsys.readouterr().out

    assert main(["reference", "remove", "--ref", str(ref), "--name", "s1"]) == 0
    assert len(Reference.load(ref)) == 2
