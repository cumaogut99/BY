"""Arayüz duman (smoke) testleri.

Qt kurulu değilse (ör. başsız sunucu) tüm modül atlanır; çekirdek analiz
katmanının Qt bağımlılığı yoktur.
"""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# importorskip yalnızca ModuleNotFoundError'ı yakalar; Qt kurulu olsa bile
# sistem kütüphaneleri (libEGL vb.) eksikse ImportError gelir -> ikisi de atlanır.
try:
    from PySide6 import QtWidgets
    import pyqtgraph  # noqa: F401
except ImportError as exc:                                         # pragma: no cover
    pytest.skip(f"Qt kullanılamıyor: {exc}", allow_module_level=True)


from vibrodiag.config import AppConfig                             # noqa: E402
from vibrodiag.pipeline import DiagnosticPipeline                  # noqa: E402
from vibrodiag.simulate import FaultSpec                           # noqa: E402
from vibrodiag.ui.main_window import MainWindow                    # noqa: E402
from vibrodiag.ui.panels import DiagnosisTextBox, HealthPanel, IndicatorTable  # noqa: E402
from vibrodiag.ui.plots import (                                   # noqa: E402
    EnvelopePlot, KurtogramPlot, OrderSpectrumPlot, TimeWaveformPlot, TrendPlot,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="module")
def analysed(sim_factory):
    source, profile = sim_factory("ui", [FaultSpec("local_crack", "Z2", 1.4)], 16.0)
    pipe = DiagnosticPipeline(source, profile, AppConfig())
    results = list(pipe.iter_results())
    return pipe, results


def test_plots_accept_real_results(qapp, analysed):
    pipe, results = analysed
    res = results[-1]

    wave = TimeWaveformPlot()
    wave.update_data(res.time_x, res.time_y)
    wave.set_mode("angle")
    wave.update_data(res.angle_x, res.angle_y)
    assert wave.curve.xData.size == res.angle_x.size

    order = OrderSpectrumPlot()
    sp = res.order_spectra[pipe.primary_channel]
    order.update_data(sp.orders, sp.amplitude, res.markers, max_order=100.0)
    assert order.curve.xData.size > 0
    assert len(order._lines) > 0                    # işaretçiler çizildi

    kurt = KurtogramPlot()
    kurt.update_data(res.kurtogram)
    assert kurt.image.image is not None

    env = EnvelopePlot()
    shafts = {s.key: (s.ratio, s.name) for s in pipe.gearbox.shafts}
    env.update_data(res.envelope, shafts)
    assert env.curve.xData.size > 0

    trend = TrendPlot()
    trend.update_series("FM4", [r.indicators["Z2"].fm4 for r in results], "#ff6b81")
    assert "FM4" in trend._curves


def test_plots_survive_empty_payloads(qapp):
    TimeWaveformPlot().update_data(np.zeros(0), np.zeros(0))
    OrderSpectrumPlot().update_data(np.zeros(0), np.zeros(0), ())
    KurtogramPlot().update_data(None)
    EnvelopePlot().update_data(None, {})


def test_panels_render_report(qapp, analysed):
    _, results = analysed
    res = results[-1]

    health = HealthPanel()
    health.update_report(res.report, "test")
    assert "DURUM" in health.status.text()

    table = IndicatorTable()
    table.update_indicators(res.indicators)
    assert table.rowCount() == len(res.indicators)
    assert table.item(0, 0).text()

    box = DiagnosisTextBox()
    box.update_report(res.report)
    html = box.toHtml()
    assert "GENEL DURUM" in html
    assert "Ara Mil" in html                        # hatalı dişli metinde


def test_main_window_shows_result(qapp, analysed):
    pipe, results = analysed
    win = MainWindow()
    win.source, win.profile, win.pipeline = pipe.source, pipe.profile, pipe
    win.cmb_channel.addItems(list(pipe.source.channel_names))
    win.slider.setRange(0, pipe.n_blocks - 1)
    for res in results:
        win.on_result(res)
    win.show()
    qapp.processEvents()

    assert win.table.rowCount() == 3
    assert "ALARM" in win.health.status.text()
    assert win.plot_order.curve.xData.size > 0
    assert win.lbl_block.text().startswith("Blok")

    # kanal ve dalga formu değiştirme çökmemeli
    win.cmb_wave.setCurrentIndex(1)
    win.cmb_channel.setCurrentIndex(1)
    win.chk_sidebands.setChecked(False)
    qapp.processEvents()
    win.close()


def test_ring_buffer_caps_memory(qapp):
    win = MainWindow()
    assert win.results.maxlen == MainWindow.MAX_CACHED_RESULTS
    win.close()


def test_export_writes_csv(qapp, analysed, tmp_path, monkeypatch):
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
    for res in results:
        win.results.append(res)
    out = tmp_path / "trend.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(out), "CSV (*.csv)")),
    )
    win.on_export()
    assert out.exists()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(results) + 1
    win.close()
