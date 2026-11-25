"""Arayüz testleri.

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
    from PySide6 import QtCore, QtWidgets
    import pyqtgraph  # noqa: F401
except ImportError as exc:                                         # pragma: no cover
    pytest.skip(f"Qt kullanılamıyor: {exc}", allow_module_level=True)


from vibrodiag.config import AppConfig                             # noqa: E402
from vibrodiag.diagnosis.thresholds import Severity                # noqa: E402
from vibrodiag.pipeline import DiagnosticPipeline                  # noqa: E402
from vibrodiag.reference import Reference, analyze_recording, compare  # noqa: E402
from vibrodiag.simulate import FaultSpec                           # noqa: E402
from vibrodiag.ui.main_window import MainWindow                    # noqa: E402
from vibrodiag.ui.panels import (                                  # noqa: E402
    ComponentGrid, DeviationTable, FindingsView, IndicatorTable, VerdictBanner,
)
from vibrodiag.ui.plots import (                                   # noqa: E402
    EnvelopePlot, KurtogramPlot, OrderSpectrumPlot, ReferenceSpectrumPlot,
    TimeWaveformPlot, TrendPlot,
)
from vibrodiag.ui.workers import RecordingRequest, RecordingWorker  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def make_win(tmp_path):
    """Kullanıcının ev dizinine dokunmayan pencere fabrikası."""
    made = []

    def _make(**kw):
        kw.setdefault("reference_path", tmp_path / "referans.json")
        w = MainWindow(**kw)
        made.append(w)
        return w

    yield _make
    for w in made:
        w.close()


@pytest.fixture(scope="module")
def analysed(sim_factory):
    source, profile = sim_factory("ui", [FaultSpec("local_crack", "Z2", 1.4)], 16.0)
    pipe = DiagnosticPipeline(source, profile, AppConfig())
    results = list(pipe.iter_results())
    return pipe, results


@pytest.fixture(scope="module")
def ui_reference(sim_factory):
    """Üç sağlam kayıttan referans (aynı kanal)."""
    fps, ch = [], None
    for seed in (21, 22, 23):
        src, prof = sim_factory(f"uiref{seed}", (), 16.0, seed=seed)
        ra = analyze_recording(src, prof, name=f"sağlam {seed}", channel=ch)
        ch = ra.channel
        fps.append(ra.fingerprint)
    return Reference(fps)


def _wait(qapp, cond, ms=120_000):
    timer = QtCore.QElapsedTimer()
    timer.start()
    while not cond() and timer.elapsed() < ms:
        qapp.processEvents()
    return cond()


# --------------------------------------------------------------- grafikler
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

    ref = ReferenceSpectrumPlot()
    ref.set_reference(sp.orders, sp.amplitude, sp.amplitude * 0.8, sp.amplitude * 1.2)
    ref.set_test(sp.orders, sp.amplitude)
    assert ref.ref_curve.xData.size == ref.test_curve.xData.size > 0


def test_plots_survive_empty_payloads(qapp):
    TimeWaveformPlot().update_data(np.zeros(0), np.zeros(0))
    OrderSpectrumPlot().update_data(np.zeros(0), np.zeros(0), ())
    KurtogramPlot().update_data(None)
    EnvelopePlot().update_data(None, {})
    p = ReferenceSpectrumPlot()
    p.set_reference([], [], [], [])
    p.set_test([], [])


# ----------------------------------------------------------------- paneller
def test_panels_render_report(qapp, analysed):
    pipe, results = analysed
    res = results[-1]
    gb = pipe.gearbox

    banner = VerdictBanner()
    banner.set_report(res.report, "kaynak")
    assert banner.verdict() == "ARIZALI"            # ALARM -> sade dil
    banner.set_idle()
    assert banner.verdict() == "Henüz test yok"

    grid = ComponentGrid(gb)
    grid.update_report(res.report)
    assert grid.tiles["Z2"].status.text() in ("UYARI", "ALARM")
    assert grid.tiles["S3"].status.text() == "NORMAL"

    table = IndicatorTable()
    table.update_indicators(res.indicators)
    assert table.columnCount() == len(res.indicators)
    assert table.rowCount() == len(IndicatorTable.ROWS)
    assert table.item(1, 1).text()                  # Z2 FM4

    view = FindingsView()
    view.update_report(res.report, header="Blok")
    assert "Ara Mil" in view.plain()


def test_deviation_table_lists_largest_first(qapp, analysed, ui_reference):
    pipe, _ = analysed
    ra = analyze_recording(pipe.source, pipe.profile, channel=ui_reference.channel)
    cmp_ = compare(ra.fingerprint, ui_reference, pipe.gearbox)
    t = DeviationTable(pipe.gearbox)
    t.update_deviations(cmp_.deviations, limit=8)
    assert t.rowCount() == 8
    assert t.item(0, 0).text() == "Z2"              # en büyük sapma arızalı dişlide
    assert float(t.item(0, 5).text()) >= float(t.item(1, 5).text())


# ------------------------------------------------------------ ana pencere
def test_details_page_shows_results(qapp, analysed, make_win):
    pipe, results = analysed
    win = make_win()
    for res in results:
        win.on_result(res)
    win._populate_details()
    win.show()
    win.go_to(2)
    qapp.processEvents()

    assert win.table.columnCount() == 3
    assert win.plot_order.curve.xData.size > 0
    assert win.lbl_block.text().startswith(f"Blok {results[-1].index + 1}")
    assert win.cmb_channel.count() == len(pipe.channels)

    win.slider.setValue(results[1].index)
    assert win.lbl_block.text().startswith(f"Blok {results[1].index + 1}")
    # kanal / dalga formu / işaretçi değişimleri çökmemeli
    win.cmb_wave.setCurrentIndex(1)
    win.cmb_channel.setCurrentIndex(1)
    win.chk_sidebands.setChecked(False)
    win.chk_log.setChecked(True)
    qapp.processEvents()


def test_ring_buffer_caps_memory(qapp, make_win):
    win = make_win()
    assert win.results.maxlen == MainWindow.MAX_CACHED_RESULTS


def test_export_writes_csv(qapp, analysed, make_win, tmp_path, monkeypatch):
    _, results = analysed
    win = make_win()
    for res in results:
        win.results.append(res)
    out = tmp_path / "trend.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(out), "CSV (*.csv)")),
    )
    win.on_export()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(results) + 1


def test_test_flow_without_reference(qapp, sim_factory, make_win):
    """Kayıt aç -> analiz -> mutlak eşiklerle karar + grafik sayfası dolu."""
    source, _ = sim_factory("flow", [FaultSpec("local_crack", "Z1", 1.4)], 16.0)
    win = make_win()
    win.start_test(RecordingRequest(str(source.path), constant_rpm=1200.0, name="ünite"))
    assert win.btn_cancel.isVisibleTo(win)
    assert _wait(qapp, lambda: win._worker is None)

    assert win.test is not None and win.test.analysis.completed
    assert win.comparison is None                    # referans yok
    assert win.banner.verdict() in ("ŞÜPHELİ", "ARIZALI")
    assert "Referans yok" in win.banner.source.text()
    assert win.components.tiles["Z1"].status.text() in ("UYARI", "ALARM")
    assert len(win.results) == win.test.analysis.n_blocks
    assert win.slider.isEnabled()
    assert not win.btn_add_to_ref.isHidden()
    assert win.source is not None                    # grafik sayfası için açık


def test_reference_decides_verdict(qapp, sim_factory, make_win, ui_reference, tmp_path):
    """Referans varken karar kıyastan gelir; sağlam ünite SAĞLAM çıkar."""
    ui_reference.save(tmp_path / "referans.json")
    win = make_win()
    assert len(win.reference) == 3                   # dosyadan yüklendi
    assert win.ref_table.rowCount() == 3
    assert "3 kayıt" in win.ref_pill.text()

    healthy, _ = sim_factory("uihealthy", (), 16.0, seed=31)
    win.start_test(RecordingRequest(str(healthy.path), constant_rpm=1200.0))
    assert _wait(qapp, lambda: win._worker is None)
    assert win.comparison is not None
    assert win.test.analysis.channel == ui_reference.channel   # kanal kilitli
    assert win.banner.verdict() == "SAĞLAM"
    assert win.deviations.isVisibleTo(win)

    faulty, _ = sim_factory("uifaulty", [FaultSpec("local_crack", "Z3", 1.0)], 16.0, seed=32)
    win.start_test(RecordingRequest(str(faulty.path), constant_rpm=1200.0))
    assert _wait(qapp, lambda: win._worker is None)
    assert win.banner.verdict() in ("ŞÜPHELİ", "ARIZALI")
    assert win.components.tiles["Z3"].status.text() in ("UYARI", "ALARM")
    assert win.components.tiles["Z1"].status.text() in ("NORMAL", "İZLE")


def test_reference_add_remove_persists(qapp, analysed, make_win, ui_reference, tmp_path):
    path = tmp_path / "referans.json"
    win = make_win(reference_path=path)
    assert len(win.reference) == 0 and "yok" in win.ref_pill.text()
    for fp in ui_reference.recordings[:2]:
        win._add_fingerprint(fp)
    assert path.exists() and win.ref_table.rowCount() == 2

    win.ref_table.selectRow(0)
    win.on_ref_remove()
    assert len(win.reference) == 1
    assert len(Reference.load(path)) == 1            # diske yazıldı


def test_reference_worker_adds_recording(qapp, sim_factory, make_win):
    source, _ = sim_factory("uirefadd", (), 16.0, seed=41)
    win = make_win()
    worker = RecordingWorker(RecordingRequest(str(source.path), constant_rpm=1200.0,
                                              name="eklenen"), win.config)
    worker.done.connect(win.on_ref_done)
    worker.finished.connect(win.on_ref_finished)
    win._ref_worker = worker
    win._start_job(worker)
    assert _wait(qapp, lambda: win._ref_worker is None and not win._jobs)
    assert [fp.name for fp in win.reference.recordings] == ["eklenen"]


def test_cancel_stops_analysis(qapp, sim_factory, make_win):
    source, _ = sim_factory("uicancel", (), 40.0)
    win = make_win()
    win.start_test(RecordingRequest(str(source.path), constant_rpm=1200.0))
    assert _wait(qapp, lambda: len(win.results) >= 2)
    win.on_cancel()
    assert _wait(qapp, lambda: win._worker is None)
    assert win.test is not None and not win.test.analysis.completed
    assert "YARIM" in win.lbl_rec_meta.text()


# ------------------------------------------- kararlılık / çökme korumaları
def test_worker_survives_garbage_collection(qapp, sim_factory, make_win):
    """İşçi nesnesi iş parçacığı çalışırken çöp toplanmamalı.

    moveToThread() sahiplik oluşturmaz. Python referansı tutulmazsa işçi
    silinir, iş parçacığı serbest bırakılmış belleğe erişir ve uygulama iz
    bırakmadan kapanır.
    """
    import gc
    source, _ = sim_factory("gc", (), 16.0)
    win = make_win()
    probe = _ThreadProbe()
    worker = RecordingWorker(RecordingRequest(str(source.path), constant_rpm=1200.0),
                             win.config)
    worker.done.connect(probe.record)
    win._start_job(worker)
    del worker            # yerel referans bırakılır
    gc.collect()          # çöp toplayıcı zorlanır
    assert _wait(qapp, lambda: not win._jobs)
    assert probe.threads, "işçi çalışmadı (nesne erken silinmiş olabilir)"
    assert win._jobs == [], "biten işin referansları bırakılmadı"


def test_worker_reports_bad_input(qapp, tmp_path, make_win):
    win = make_win()
    errors = []

    class _Sink(QtCore.QObject):
        @QtCore.Slot(str)
        def got(self, msg):
            errors.append(msg)

    sink = _Sink()
    worker = RecordingWorker(RecordingRequest(str(tmp_path / "yok.f32"),
                                              constant_rpm=1200.0), win.config)
    worker.failed.connect(sink.got)
    win._start_job(worker)
    assert _wait(qapp, lambda: not win._jobs, 10_000)
    assert errors


def test_display_errors_do_not_kill_the_window(qapp, analysed, make_win):
    """Çizim sırasındaki bir hata uygulamayı düşürmemeli."""
    _, results = analysed
    win = make_win()
    res = results[-1]

    def _boom(*args, **kwargs):
        raise RuntimeError("çizim hatası simülasyonu")

    original = win.plot_wave.update_data
    win.plot_wave.update_data = _boom            # type: ignore[assignment]
    try:
        win._show_result(res)                    # istisna yutulmalı, çökme yok
        assert "çizilemedi" in win.statusBar().currentMessage()
    finally:
        win.plot_wave.update_data = original     # type: ignore[assignment]
    win._show_result(res)
    assert win.table.columnCount() == 3


def test_file_dialogs_avoid_native_shell_on_windows(qapp, monkeypatch, make_win):
    """Windows'ta yerel diyalog kapalı olmalı (shell uzantısı yüklenmesin)."""
    win = make_win()
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delenv("VIBRODIAG_NATIVE_DIALOGS", raising=False)
    assert win._file_dialog_options() & QtWidgets.QFileDialog.Option.DontUseNativeDialog

    monkeypatch.setenv("VIBRODIAG_NATIVE_DIALOGS", "1")
    assert not (win._file_dialog_options()
                & QtWidgets.QFileDialog.Option.DontUseNativeDialog)

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.delenv("VIBRODIAG_NATIVE_DIALOGS", raising=False)
    assert not (win._file_dialog_options()
                & QtWidgets.QFileDialog.Option.DontUseNativeDialog)


def test_close_keeps_source_open_if_thread_will_not_stop(qapp, analysed, tmp_path):
    """İş parçacığı durmazsa memmap kapatılmamalı (erişim ihlali riski)."""
    pipe, _ = analysed
    win = MainWindow(reference_path=tmp_path / "r.json")
    win.source = pipe.source
    closed = []
    win.source.close = lambda: closed.append(True)      # type: ignore[assignment]

    class _StuckThread(QtCore.QThread):
        def wait(self, msecs=None):                     # noqa: D102
            return False

    stuck = _StuckThread()
    win._jobs.append((stuck, QtCore.QObject()))
    win.close()
    del win.source.close
    assert not closed, "durmayan iş parçacığı varken kaynak kapatıldı"


def test_close_releases_source_when_idle(qapp, analysed, tmp_path):
    pipe, _ = analysed
    win = MainWindow(reference_path=tmp_path / "r.json")
    win.source = pipe.source
    closed = []
    win.source.close = lambda: closed.append(True)      # type: ignore[assignment]
    win.close()
    del win.source.close
    assert closed == [True]


def test_recording_dialog_builds_request(qapp, sim_factory, tmp_path):
    from vibrodiag.ui.dialogs import RecordingDialog
    source, _ = sim_factory("dlg", (), 16.0)
    rpm = tmp_path / "devir.csv"
    rpm.write_text("time_s,rpm\n0,1200\n16,1200\n", encoding="utf-8")
    dlg = RecordingDialog("Test", ("X", "Y", "Z"), 10_000.0, locked_channel="Y",
                          ask_name=True)
    assert not dlg.btn_ok.isEnabled()
    dlg.set_data_path(str(source.path))
    assert not dlg.btn_ok.isEnabled()              # devir dosyası eksik
    dlg.ed_rpm.setText(str(rpm))
    assert dlg.btn_ok.isEnabled()
    req = dlg.request()
    assert req.rpm_path == str(rpm) and req.constant_rpm is None
    assert req.channel == "Y" and not dlg.cmb_channel.isEnabled()
    assert req.name == source.path.stem
    dlg.rb_const.setChecked(True)
    assert dlg.request().constant_rpm == 1200.0


# ------------------------- iş parçacığı güvenliği (çökme regresyonu)
def test_worker_signals_never_connect_to_lambdas():
    """İşçi sinyalleri lambda/closure'a bağlanmamalı.

    PySide6'da bir sinyal QObject OLMAYAN bir çağrılabilire bağlanırsa alıcının
    iş parçacığı bilinmediği için bağlantı DOĞRUDAN kurulur: slot işçi iş
    parçacığında çalışır. Slot arayüz nesnelerine dokunuyorsa (ilerleme çubuğu,
    eksen, renk skalası...) süreç rastgele çöker. Ölçülen: bu hata varken
    stres testi 4 koşunun 2'sinde segfault veriyordu, düzeltmeden sonra 5/5
    temiz geçti.
    """
    import re
    from pathlib import Path
    for name in ("vibrodiag/ui/main_window.py", "vibrodiag/ui/dialogs.py", "tdms2csv/gui.py"):
        path = Path(__file__).resolve().parents[1] / name
        source = path.read_text(encoding="utf-8")
        bad = re.findall(r"\b(?:worker|thread)\.\w+\.connect\(\s*(?:lambda|_)", source)
        assert not bad, f"{name}: iş parçacığı sinyali lambda'ya bağlanmış: {bad}"


class _ThreadProbe(QtCore.QObject):
    """Sinyalin hangi iş parçacığında teslim edildiğini kaydeden QObject."""

    def __init__(self) -> None:
        super().__init__()
        self.threads: list = []

    @QtCore.Slot(object)
    @QtCore.Slot(int, int)
    def record(self, *_args) -> None:
        self.threads.append(QtCore.QThread.currentThread())


def test_worker_signals_arrive_on_the_gui_thread(qapp, sim_factory, make_win):
    """İşçi sinyalleri ANA iş parçacığında teslim edilmeli.

    Uygulamanın kullandığı bağlantı biçimi (QObject metodu) korunur; ölçüm
    ayrı bir QObject sonda ile yapılır. Sinyali düz bir fonksiyona bağlamak
    ölçmek istediğimiz hatayı testin kendisinde üretirdi.
    """
    gui_thread = QtCore.QThread.currentThread()
    source, _ = sim_factory("threadsafe", (), 16.0)
    win = make_win()
    probe_result, probe_progress = _ThreadProbe(), _ThreadProbe()
    worker = RecordingWorker(RecordingRequest(str(source.path), constant_rpm=1200.0),
                             win.config, emit_blocks=True)
    worker.result.connect(win.on_result)                  # uygulamadaki biçim
    worker.progress.connect(win._on_progress)             # uygulamadaki biçim
    worker.result.connect(probe_result.record)
    worker.progress.connect(probe_progress.record)
    win._start_job(worker)
    assert _wait(qapp, lambda: not win._jobs)

    assert probe_result.threads, "hiç sonuç sinyali gelmedi"
    assert all(t is gui_thread for t in probe_result.threads), \
        "sonuç sinyali işçi iş parçacığında teslim edildi"
    assert all(t is gui_thread for t in probe_progress.threads), \
        "ilerleme sinyali işçi iş parçacığında teslim edildi"
    assert len(win.results) == len(probe_result.threads)


def test_plain_function_connection_is_direct_and_must_be_avoided(qapp):
    """Neden lambda kullanmıyoruz: düz çağrılabilir DOĞRUDAN bağlanır.

    Bu davranış PySide6'nın kuralıdır ve uygulamanın kaçınması gereken
    hatanın kökenidir; burada belgelenir ki ileride yanlışlıkla geri gelmesin.
    """
    class Emitter(QtCore.QObject):
        sig = QtCore.Signal(object)
        done = QtCore.Signal()

        def run(self):
            self.sig.emit(1)
            self.done.emit()

    gui_thread = QtCore.QThread.currentThread()
    obj_probe = _ThreadProbe()
    plain_threads: list = []

    emitter = Emitter()
    thread = QtCore.QThread()
    emitter.moveToThread(thread)
    thread.started.connect(emitter.run)
    emitter.sig.connect(obj_probe.record)                       # güvenli
    emitter.sig.connect(lambda _v: plain_threads.append(        # güvensiz
        QtCore.QThread.currentThread()))
    finished: list = []
    emitter.done.connect(obj_probe.record)
    thread.finished.connect(lambda: finished.append(True))
    thread.start()

    timer = QtCore.QElapsedTimer()
    timer.start()
    while not plain_threads and timer.elapsed() < 10_000:
        qapp.processEvents()
    thread.quit()
    thread.wait(5000)
    while not obj_probe.threads and timer.elapsed() < 10_000:
        qapp.processEvents()

    assert all(t is gui_thread for t in obj_probe.threads), \
        "QObject metodu kuyruklanmalıydı"
    assert plain_threads and plain_threads[0] is not gui_thread, \
        "lambda beklenenin aksine kuyruklandı - kural değişmiş olabilir"
