"""Bağımsız TDMS -> CSV dönüştürücü testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("nptdms", reason="nptdms kurulu değil")

from nptdms import ChannelObject, GroupObject, RootObject, TdmsWriter  # noqa: E402

from tdms2csv.core import (                                            # noqa: E402
    ConversionOptions,
    convert_file,
    inspect_tdms,
    safe_inspect,
    time_format,
)


# --------------------------------------------------------------------- yardımcı
def write_tdms(path: Path, groups: dict, root_props: dict | None = None) -> Path:
    """groups: {grup: [(kanal, veri, özellikler), ...]}"""
    with TdmsWriter(path) as writer:
        objects = [RootObject(properties=root_props or {})]
        for group, channels in groups.items():
            objects.append(GroupObject(group))
            for name, data, props in channels:
                objects.append(ChannelObject(group, name, data, properties=props))
        writer.write_segment(objects)
    return path


@pytest.fixture
def sample_tdms(tmp_path) -> Path:
    n, fs = 1000, 10_000.0
    t = np.arange(n) / fs
    return write_tdms(
        tmp_path / "olcum.tdms",
        {
            "Titresim": [
                ("AccX", np.sin(2 * np.pi * 50 * t),
                 {"wf_increment": 1 / fs, "wf_start_offset": 0.0, "unit_string": "g"}),
                ("AccY", np.cos(2 * np.pi * 50 * t),
                 {"wf_increment": 1 / fs, "unit_string": "g"}),
            ],
            "Devir": [
                ("RPM", np.full(20, 1200.0),
                 {"wf_increment": 0.05, "unit_string": "rpm"}),
            ],
        },
        root_props={"name": "Test"},
    )


def read_csv(path: Path, delimiter: str = ",", decimal: str = "."):
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(delimiter)
    body = lines[1:]
    if decimal != ".":
        body = [line.replace(decimal, ".") for line in body]
    data = np.array([[float(v) for v in line.split(delimiter)] for line in body])
    return header, data


# ------------------------------------------------------------------- inceleme
def test_inspect_reads_structure_without_loading_data(sample_tdms):
    info = inspect_tdms(sample_tdms)
    assert info.ok
    assert info.groups == ["Titresim", "Devir"]
    assert [c.name for c in info.channels_in("Titresim")] == ["AccX", "AccY"]
    accx = info.channels_in("Titresim")[0]
    assert accx.length == 1000
    assert accx.sample_rate == pytest.approx(10_000.0)
    assert accx.duration == pytest.approx(0.1)
    assert accx.unit == "g"
    assert accx.numeric
    assert info.properties.get("name") == "Test"


def test_describe_is_human_readable(sample_tdms):
    text = inspect_tdms(sample_tdms).describe()
    assert "Titresim" in text and "AccX" in text and "10000.0" in text


def test_safe_inspect_reports_broken_file(tmp_path):
    bad = tmp_path / "bozuk.tdms"
    bad.write_bytes(b"bu bir TDMS dosyasi degil")
    info = safe_inspect(bad)
    assert not info.ok and info.error


# ------------------------------------------------------------------- dönüşüm
def test_conversion_roundtrip_preserves_values(sample_tdms, tmp_path):
    results = convert_file(sample_tdms, tmp_path / "out", groups=["Titresim"])
    assert len(results) == 1
    header, data = read_csv(results[0].target)
    assert header == ["Time [s]", "AccX [g]", "AccY [g]"]
    assert data.shape == (1000, 3)

    t = np.arange(1000) / 10_000.0
    np.testing.assert_allclose(data[:, 0], t, atol=1e-9)
    np.testing.assert_allclose(data[:, 1], np.sin(2 * np.pi * 50 * t), atol=1e-5)
    np.testing.assert_allclose(data[:, 2], np.cos(2 * np.pi * 50 * t), atol=1e-5)


def test_each_group_becomes_its_own_file(sample_tdms, tmp_path):
    results = convert_file(sample_tdms, tmp_path / "out")
    names = sorted(r.target.name for r in results)
    assert names == ["olcum_Devir.csv", "olcum_Titresim.csv"]
    assert {r.rows for r in results} == {1000, 20}


def test_single_group_can_target_a_file_path(sample_tdms, tmp_path):
    target = tmp_path / "tek.csv"
    results = convert_file(sample_tdms, target, groups=["Titresim"])
    assert results[0].target == target
    assert target.exists()


def test_channel_selection(sample_tdms, tmp_path):
    results = convert_file(sample_tdms, tmp_path / "out",
                           groups=["Titresim"], channels=["AccY"])
    header, data = read_csv(results[0].target)
    assert header == ["Time [s]", "AccY [g]"]
    assert data.shape[1] == 2


def test_time_column_can_be_disabled(sample_tdms, tmp_path):
    opts = ConversionOptions(include_time=False)
    results = convert_file(sample_tdms, tmp_path / "out", opts, groups=["Titresim"])
    header, data = read_csv(results[0].target)
    assert header == ["AccX [g]", "AccY [g]"]
    assert data.shape[1] == 2


def test_turkish_excel_format(sample_tdms, tmp_path):
    opts = ConversionOptions(delimiter=";", decimal=",")
    results = convert_file(sample_tdms, tmp_path / "out", opts, groups=["Titresim"])
    raw = results[0].target.read_text(encoding="utf-8").splitlines()
    assert raw[0].count(";") == 2
    assert "," in raw[1] and raw[1].count(";") == 2
    header, data = read_csv(results[0].target, delimiter=";", decimal=",")
    assert data.shape == (1000, 3)


def test_decimation_and_max_rows(sample_tdms, tmp_path):
    opts = ConversionOptions(decimate=10)
    results = convert_file(sample_tdms, tmp_path / "d", opts, groups=["Titresim"])
    _, data = read_csv(results[0].target)
    assert data.shape[0] == 100
    np.testing.assert_allclose(data[:, 0], np.arange(100) * 10 / 10_000.0, atol=1e-9)

    opts = ConversionOptions(max_rows=25)
    results = convert_file(sample_tdms, tmp_path / "m", opts, groups=["Titresim"])
    _, data = read_csv(results[0].target)
    assert data.shape[0] == 25


def test_chunking_does_not_change_output(sample_tdms, tmp_path):
    big = convert_file(sample_tdms, tmp_path / "a",
                       ConversionOptions(chunk=1 << 18), groups=["Titresim"])
    small = convert_file(sample_tdms, tmp_path / "b",
                         ConversionOptions(chunk=1024), groups=["Titresim"])
    assert (big[0].target.read_text(encoding="utf-8")
            == small[0].target.read_text(encoding="utf-8"))


def test_unequal_channel_lengths_are_truncated(tmp_path):
    src = write_tdms(tmp_path / "farkli.tdms", {"G": [
        ("A", np.arange(100.0), {"wf_increment": 1e-3}),
        ("B", np.arange(60.0), {"wf_increment": 1e-3}),
    ]})
    warnings = []
    results = convert_file(src, tmp_path / "out",
                           progress=lambda f, m: warnings.append(m))
    _, data = read_csv(results[0].target)
    assert data.shape[0] == 60
    assert any("uzunlukları farklı" in w for w in warnings)


def test_missing_increment_disables_time_column(tmp_path):
    src = write_tdms(tmp_path / "zamansiz.tdms",
                     {"G": [("A", np.arange(50.0), {})]})
    warnings = []
    results = convert_file(src, tmp_path / "out",
                           progress=lambda f, m: warnings.append(m))
    header, data = read_csv(results[0].target)
    assert header == ["A"]
    assert data.shape[1] == 1
    assert any("wf_increment yok" in w for w in warnings)


def test_non_numeric_channels_are_skipped(tmp_path):
    src = write_tdms(tmp_path / "karisik.tdms", {"G": [
        ("Sayisal", np.arange(20.0), {"wf_increment": 1e-3}),
        ("Metin", np.array(["a"] * 20, dtype=object), {}),
    ]})
    info = inspect_tdms(src)
    assert not [c for c in info.channels if c.name == "Metin"][0].numeric
    results = convert_file(src, tmp_path / "out")
    header, _ = read_csv(results[0].target)
    assert "Metin" not in " ".join(header)


def test_unknown_selection_raises(sample_tdms, tmp_path):
    with pytest.raises(ValueError, match="kanal bulunamadı"):
        convert_file(sample_tdms, tmp_path / "out", channels=["OlmayanKanal"])


# ------------------------------------------------------- zaman biçimi (kritik)
def test_time_format_stays_monotonic_for_long_recordings():
    """%g biçimi uzun kayıtlarda zaman damgalarını aynı değere yuvarlar."""
    for inc in (1e-5, 1e-4, 0.05, 1.0):
        fmt = time_format(inc)
        t = 100_000.0 + np.arange(5) * inc          # ~28 saatlik kayıt
        values = [float(fmt % v) for v in t]
        assert np.all(np.diff(values) > 0), f"inc={inc} biçim={fmt}"

    # karşılaştırma: naif %g bu testte çakardı
    naive = [float("%.9g" % v) for v in 100_000.0 + np.arange(5) * 1e-4]
    assert not np.all(np.diff(naive) > 0)


def test_time_format_handles_missing_increment():
    assert time_format(None) == "%.9g"
    assert time_format(0.0) == "%.9g"


# ------------------------------------------------------------------- ayarlar
@pytest.mark.parametrize("kwargs,match", [
    ({"decimate": 0}, "Seyreltme"),
    ({"delimiter": ""}, "Ayırıcı"),
    ({"decimal": "x"}, "Ondalık"),
    ({"delimiter": ",", "decimal": ","}, "aynı olamaz"),
    ({"chunk": 10}, "Parça"),
])
def test_option_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ConversionOptions(**kwargs).validate()


# ----------------------------------------------------------------------- CLI
def test_cli_list(sample_tdms, capsys):
    from tdms2csv.cli import main
    assert main([str(sample_tdms), "--list"]) == 0
    out = capsys.readouterr().out
    assert "Titresim" in out and "AccX" in out


def test_cli_converts_batch(sample_tdms, tmp_path, capsys):
    from tdms2csv.cli import main
    second = write_tdms(tmp_path / "ikinci.tdms",
                        {"G": [("A", np.arange(30.0), {"wf_increment": 1e-3})]})
    out = tmp_path / "cikti"
    code = main([str(sample_tdms), str(second), "-o", str(out), "-q"])
    assert code == 0
    produced = sorted(p.name for p in out.glob("*.csv"))
    assert produced == ["ikinci_G.csv", "olcum_Devir.csv", "olcum_Titresim.csv"]
    assert "Tamamlandı" in capsys.readouterr().out


def test_cli_excel_tr_switch(sample_tdms, tmp_path):
    from tdms2csv.cli import main
    out = tmp_path / "tr.csv"
    assert main([str(sample_tdms), "--group", "Titresim", "--excel-tr",
                 "-o", str(out), "-q"]) == 0
    first_row = out.read_text(encoding="utf-8").splitlines()[1]
    assert ";" in first_row and "," in first_row


def test_cli_reports_missing_file(tmp_path, capsys):
    from tdms2csv.cli import main
    assert main([str(tmp_path / "yok.tdms"), "-q"]) == 2
    assert "bulunamadı" in capsys.readouterr().err


def test_cli_rejects_file_output_for_multiple_sources(sample_tdms, tmp_path, capsys):
    from tdms2csv.cli import main
    second = write_tdms(tmp_path / "b.tdms",
                        {"G": [("A", np.arange(10.0), {"wf_increment": 1e-3})]})
    code = main([str(sample_tdms), str(second), "-o", str(tmp_path / "x.csv"), "-q"])
    assert code == 2
    assert "DİZİN olmalı" in capsys.readouterr().err


def test_package_does_not_depend_on_vibrodiag():
    """Araç bağımsız olmalı: vibrodiag'a hiçbir referans içermemeli."""
    root = Path(__file__).resolve().parents[1] / "tdms2csv"
    for path in list(root.glob("*.py")) + [root.parent / "tdms2csv.py"]:
        assert "vibrodiag" not in path.read_text(encoding="utf-8"), path


# ----------------------------------------------------------------- arayüz
def _qt_available() -> bool:
    try:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets            # noqa: F401
        return True
    except ImportError:
        return False


gui = pytest.mark.skipif(not _qt_available(), reason="Qt kullanılamıyor")


@pytest.fixture(scope="module")
def qapp():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@gui
def test_gui_lists_files_and_channels(qapp, sample_tdms):
    from tdms2csv.gui import ConverterWindow
    win = ConverterWindow()
    win._add_paths([sample_tdms])
    assert win.file_list.topLevelItemCount() == 1
    assert win.file_list.topLevelItem(0).text(2) == "2"      # grup sayısı
    win.file_list.setCurrentItem(win.file_list.topLevelItem(0))
    win.on_file_selected()
    groups = [win.tree.topLevelItem(i).text(0)
              for i in range(win.tree.topLevelItemCount())]
    assert groups == ["Titresim", "Devir"]
    assert win.tree.topLevelItem(0).childCount() == 2
    win.close()


@gui
def test_gui_converts_in_background(qapp, sample_tdms, tmp_path):
    from PySide6 import QtCore
    from tdms2csv.gui import ConverterWindow
    win = ConverterWindow()
    win._add_paths([sample_tdms])
    win.edit_out.setText(str(tmp_path / "cikti"))
    win.on_convert()
    assert win._jobs, "dönüşüm iş parçacığı başlamadı"

    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._jobs and timer.elapsed() < 20_000:
        qapp.processEvents()
    assert not win._jobs, "iş tamamlanmadı"
    produced = sorted(p.name for p in (tmp_path / "cikti").glob("*.csv"))
    assert produced == ["olcum_Devir.csv", "olcum_Titresim.csv"]
    assert "Tamamlandı" in win.log.toPlainText()
    win.close()


@gui
def test_gui_unchecking_excludes_channel_everywhere(qapp, sample_tdms, tmp_path):
    from PySide6 import QtCore
    from tdms2csv.gui import ConverterWindow
    win = ConverterWindow()
    win._add_paths([sample_tdms])
    win.file_list.setCurrentItem(win.file_list.topLevelItem(0))
    win.on_file_selected()

    titresim = win.tree.topLevelItem(0)
    accx = titresim.child(0)
    assert accx.text(0) == "AccX"
    accx.setCheckState(0, QtCore.Qt.Unchecked)          # sinyal tetiklenir
    assert "AccX" in win._excluded_channels()

    win.edit_out.setText(str(tmp_path / "c"))
    win.on_convert()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._jobs and timer.elapsed() < 20_000:
        qapp.processEvents()
    header = (tmp_path / "c" / "olcum_Titresim.csv").read_text(
        encoding="utf-8").splitlines()[0]
    assert "AccX" not in header and "AccY" in header
    win.close()


@gui
def test_gui_preset_sets_delimiter_and_decimal(qapp):
    from tdms2csv.gui import ConverterWindow
    win = ConverterWindow()
    win.cmb_preset.setCurrentIndex(1)                   # Türkçe Excel
    opts = win._options()
    assert opts.delimiter == ";" and opts.decimal == ","
    win.cmb_preset.setCurrentIndex(2)                   # sekme
    assert win._options().delimiter == "\t"
    win.close()


@gui
def test_gui_rejects_conflicting_separators(qapp, sample_tdms, monkeypatch):
    from PySide6 import QtWidgets
    from tdms2csv.gui import ConverterWindow
    win = ConverterWindow()
    win._add_paths([sample_tdms])
    win.edit_delim.setText(",")
    win.cmb_decimal.setCurrentText(",")
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: shown.append(a[-1])))
    win.on_convert()
    assert shown and "aynı olamaz" in shown[0]
    assert not win._jobs
    win.close()


@gui
def test_gui_worker_survives_garbage_collection(qapp, sample_tdms, tmp_path):
    """İşçiye kalıcı referans tutulmazsa süreç çöker - regresyon koruması."""
    import gc
    from PySide6 import QtCore
    from tdms2csv.core import ConversionOptions
    from tdms2csv.gui import ConversionWorker, ConverterWindow

    win = ConverterWindow()
    done = []
    worker = ConversionWorker([(sample_tdms, tmp_path / "gc")],
                              ConversionOptions(), set(), set())
    worker.finished.connect(lambda d, f: done.append((d, f)))
    win._start_job(worker)
    del worker
    gc.collect()

    timer = QtCore.QElapsedTimer()
    timer.start()
    while not done and timer.elapsed() < 20_000:
        qapp.processEvents()
    assert done == [(1, 0)]
    win.close()
