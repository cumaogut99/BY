"""Kural motoru testleri: doğru arıza, doğru dişli, yanlış alarm yok."""


from vibrodiag.config import GearboxConfig
from vibrodiag.diagnosis.rules import (
    DiagnosticInput,
    FindingStabilizer,
    GearEvidence,
    RuleEngine,
    ShaftEvidence,
)
from vibrodiag.diagnosis.thresholds import Severity, Thresholds
from vibrodiag.indicators import GearIndicators, Trend
from vibrodiag.kinematics import compute_state

GB = GearboxConfig()


def _kin(rpm=1200.0):
    return compute_state(GB, rpm)


def _gear(key="Z1", **kw):
    gear = GB.gear(key)
    ci = GearIndicators(
        gear_key=key, gear_name=gear.name, shaft_key=gear.shaft, teeth=gear.teeth,
        fm0=kw.get("fm0", 2.0), fm4=kw.get("fm4", 3.0), m6a=kw.get("m6a", 15.0),
        m8a=kw.get("m8a", 105.0), na4_star=kw.get("na4_star", 3.0),
        slf=kw.get("slf", 0.05), crest_factor=kw.get("crest", 2.0),
        gmf_amplitude=kw.get("gmf", 1.0), rms=kw.get("rms", 1.0),
    )
    return GearEvidence(
        gear_key=key, gear_name=gear.name, shaft_key=gear.shaft,
        shaft_name=GB.shaft(gear.shaft).name, teeth=gear.teeth,
        mesh_key=kw.get("mesh", "GMF1"), indicators=ci,
        trends=kw.get("trends", {}),
        envelope_peak_ratio=kw.get("env_ratio", 0.2),
    )


def _shaft(key="S1", amp1x=0.1, amp2x=0.02, rms=1.0, axial1x=0.0):
    sh = GB.shaft(key)
    return ShaftEvidence(
        shaft_key=key, shaft_name=sh.name, order=sh.ratio,
        amp_1x_radial=amp1x, amp_2x_radial=amp2x, radial_rms=rms,
        amp_1x_axial=axial1x,
    )


def _input(gears=(), shafts=(), **kw):
    return DiagnosticInput(
        kinematics=_kin(), gears=list(gears), shafts=list(shafts),
        overall_rms=kw.get("rms", 1.0), overall_crest=kw.get("crest", 3.0),
        overall_kurtosis=kw.get("kurt", 3.0),
        spectral_kurtosis_max=kw.get("sk", 0.5),
        envelope_band=(1000.0, 1500.0),
        gmf_degenerate=GB.gmf_degenerate,
        n_blocks_seen=kw.get("n_blocks", 10),
    )


def _trend(key, baseline, current, pct, slope=1.0, n=10):
    return Trend(key=key, n=n, baseline=baseline, current=current,
                 slope=slope, pct_change=pct, rising=pct > 25 and slope > 0)


# ------------------------------------------------------------------ sağlıklı
def test_healthy_machine_produces_no_findings():
    rep = RuleEngine().evaluate(_input(gears=[_gear("Z1"), _gear("Z2"), _gear("Z3")],
                                       shafts=[_shaft("S1"), _shaft("S2"), _shaft("S3")]))
    assert rep.findings == []
    assert rep.overall_severity == Severity.OK
    assert rep.health_score == 100.0


# ---------------------------------------------------------------- R1 / R2
def test_unbalance_detected_on_correct_shaft():
    rep = RuleEngine().evaluate(_input(
        shafts=[_shaft("S1", amp1x=0.1, rms=1.0),
                _shaft("S3", amp1x=0.8, amp2x=0.05, rms=1.0)]))
    codes = {(f.code, f.component) for f in rep.findings}
    assert ("R1_UNBALANCE", "Pervane Şaftı") in codes
    assert not any(c == "R1_UNBALANCE" and comp == "Krank Mili" for c, comp in codes)


def test_dominant_2x_reports_misalignment_not_unbalance():
    rep = RuleEngine().evaluate(_input(
        shafts=[_shaft("S2", amp1x=0.8, amp2x=0.9, rms=1.0)]))
    codes = {f.code for f in rep.findings}
    assert "R2_MISALIGNMENT" in codes
    assert "R1_UNBALANCE" not in codes           # aynı olay iki kez raporlanmaz


def test_axial_component_alone_triggers_misalignment():
    rep = RuleEngine().evaluate(_input(
        shafts=[_shaft("S1", amp1x=0.3, amp2x=0.05, rms=1.0, axial1x=0.25)]))
    assert any(f.code == "R2_MISALIGNMENT" for f in rep.findings)


# --------------------------------------------------------------------- R3
def test_distributed_wear_needs_rising_gmf_and_flat_fm4():
    trends = {"gmf_amplitude": _trend("gmf_amplitude", 1.0, 1.8, 80.0),
              "rms": _trend("rms", 1.0, 1.5, 50.0)}
    rep = RuleEngine().evaluate(_input(gears=[_gear("Z1", fm4=3.0, trends=trends)]))
    wear = [f for f in rep.findings if f.code == "R3_DISTRIBUTED_WEAR"]
    assert len(wear) == 1                        # kavrama başına tek bulgu
    assert "FM4" in " ".join(wear[0].evidence)


def test_wear_rule_silent_when_fm4_is_high():
    trends = {"gmf_amplitude": _trend("gmf_amplitude", 1.0, 1.8, 80.0)}
    rep = RuleEngine().evaluate(_input(gears=[_gear("Z1", fm4=9.0, trends=trends)]))
    assert not any(f.code == "R3_DISTRIBUTED_WEAR" for f in rep.findings)


# --------------------------------------------------------------------- R4
def test_local_crack_attributed_to_the_right_gear():
    rep = RuleEngine().evaluate(_input(gears=[
        _gear("Z1", fm4=3.0),
        _gear("Z3", fm4=7.5, m6a=300.0, slf=0.4),
    ]))
    cracks = [f for f in rep.findings if f.code == "R4_LOCAL_TOOTH_CRACK"]
    assert len(cracks) == 1
    assert "Pervane Şaftı Dişlisi" in cracks[0].component
    assert "Z=49" in cracks[0].component


def test_high_order_moments_alone_do_not_trigger_crack_rule():
    # M6A/M8A tek başına tetiklememeli (istatistiksel saçılım yüksek)
    rep = RuleEngine().evaluate(_input(gears=[
        _gear("Z2", fm4=3.2, na4_star=3.0, m6a=200.0, m8a=3000.0)]))
    assert not any(f.code == "R4_LOCAL_TOOTH_CRACK" for f in rep.findings)


def test_na4_star_can_trigger_crack_rule():
    rep = RuleEngine().evaluate(_input(gears=[_gear("Z2", fm4=3.0, na4_star=12.0)]))
    findings = [f for f in rep.findings if f.code == "R4_LOCAL_TOOTH_CRACK"]
    assert findings and findings[0].severity == Severity.ALARM


# --------------------------------------------------------------------- R5
def test_tooth_breakage_requires_two_of_three_criteria():
    only_one = RuleEngine().evaluate(_input(gears=[_gear("Z1", fm0=9.0)]))
    assert not any(f.code == "R5_TOOTH_BREAKAGE" for f in only_one.findings)

    two = RuleEngine().evaluate(_input(gears=[
        _gear("Z1", fm0=9.0, slf=0.7, env_ratio=0.2)]))
    breakage = [f for f in two.findings if f.code == "R5_TOOTH_BREAKAGE"]
    assert breakage and breakage[0].severity == Severity.ALARM
    assert "Krank Dişlisi" in breakage[0].component


def test_tooth_breakage_uses_envelope_dominance():
    rep = RuleEngine().evaluate(_input(gears=[
        _gear("Z3", fm0=6.0, slf=0.2, env_ratio=0.8)]))
    assert any(f.code == "R5_TOOTH_BREAKAGE" for f in rep.findings)


# --------------------------------------------------------------- kalıcılık
def test_stabilizer_downgrades_single_block_findings():
    engine = RuleEngine()
    stab = FindingStabilizer(window=5, min_hits=3)
    data = _input(gears=[_gear("Z1", fm4=7.0)])

    first = stab.apply(engine.evaluate(data))
    # FM4=7.0 tek başına ALARM seviyesinde; doğrulanmadığı için bir kademe düşer
    assert first.findings[0].severity == Severity.WARNING
    assert "kalıcılık" in first.findings[0].evidence[-1]
    for _ in range(2):
        rep = stab.apply(engine.evaluate(_input(gears=[_gear("Z1", fm4=7.0)])))
    assert rep.findings[0].severity == Severity.ALARM        # kalıcı -> tam şiddet


def test_stabilizer_forgets_old_findings():
    engine = RuleEngine()
    stab = FindingStabilizer(window=3, min_hits=3)
    for _ in range(4):
        stab.apply(engine.evaluate(_input(gears=[_gear("Z1", fm4=7.0)])))
    for _ in range(3):
        rep = stab.apply(engine.evaluate(_input(gears=[_gear("Z1")])))
    assert rep.findings == []


# ------------------------------------------------------------------ genel
def test_report_notes_mention_degenerate_mesh():
    rep = RuleEngine().evaluate(_input(gears=[_gear("Z1")]))
    assert any("çakışıyor" in n for n in rep.notes)


def test_custom_thresholds_are_respected():
    strict = RuleEngine(Thresholds(fm4_warn=2.0, fm4_alarm=2.5))
    rep = strict.evaluate(_input(gears=[_gear("Z1", fm4=3.0)]))
    assert any(f.code == "R4_LOCAL_TOOTH_CRACK" for f in rep.findings)


def test_health_score_decreases_with_severity():
    ok = RuleEngine().evaluate(_input(gears=[_gear("Z1")]))
    bad = RuleEngine().evaluate(_input(gears=[
        _gear("Z1", fm4=9.0, na4_star=15.0, fm0=10.0, slf=0.8, env_ratio=0.9)]))
    assert bad.health_score < ok.health_score
    assert bad.overall_severity == Severity.ALARM


# ------------------------------------------------- TSA sızıntısı ayıklaması
def test_crosstalk_finding_is_downgraded_and_explained():
    # Z1'de güçlü hasar, Z3'te zayıf iz (TSA sızıntısı) -> tek dişli işaret edilmeli
    rep = RuleEngine().evaluate(_input(gears=[
        _gear("Z1", fm4=20.0, na4_star=25.0, m6a=500.0),
        _gear("Z3", fm4=5.0, na4_star=5.5),
    ]))
    by_gear = {f.component.split(" (")[0]: f for f in rep.findings
               if f.code == "R4_LOCAL_TOOTH_CRACK"}
    assert by_gear["Krank Dişlisi"].severity == Severity.ALARM
    weak = by_gear["Pervane Şaftı Dişlisi"]
    assert weak.severity < Severity.ALARM
    assert any("sızıntı" in e for e in weak.evidence)
    assert any("Krank Dişlisi" in e for e in weak.evidence)


def test_comparable_damage_on_two_gears_is_not_suppressed():
    # aynı kavramanın iki dişlisi benzer seviyede hasarlıysa ikisi de raporlanır
    rep = RuleEngine().evaluate(_input(gears=[
        _gear("Z1", fm4=9.0, na4_star=9.0),
        _gear("Z2", fm4=8.5, na4_star=8.5),
    ]))
    cracks = [f for f in rep.findings if f.code == "R4_LOCAL_TOOTH_CRACK"]
    assert len(cracks) == 2
    assert all(f.severity == Severity.ALARM for f in cracks)
    assert not any("sızıntı" in e for f in cracks for e in f.evidence)


def test_speed_bin_note_when_operating_point_is_new():
    data = _input(gears=[_gear("Z1")])
    data.speed_bin_label = "1200-1320 d/dk"
    data.blocks_in_speed_bin = 1
    rep = RuleEngine().evaluate(data)
    assert any("çalışma noktasında" in n for n in rep.notes)
