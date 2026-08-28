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
    from PySide6 import QtCore, QtWidgets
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
    win._draw_interval_ms = 0.0        # bu test içeriği ölçüyor, kısıtlamayı değil
    for res in results:
        win.on_result(res)
    win.show()
    qapp.processEvents()

    assert win.table.rowCount() == 3
    assert "ALARM" in win.health.status.text()
    assert win.plot_order.curve.xData.size > 0
    assert "Blok" in win.lbl_block.text()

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


# ------------------------------------------- kararlılık / çökme korumaları
def test_worker_survives_garbage_collection(qapp, tmp_path):
    """İşçi nesnesi iş parçacığı çalışırken çöp toplanmamalı.

    moveToThread() sahiplik oluşturmaz. Python referansı tutulmazsa işçi
    silinir, iş parçacığı serbest bırakılmış belleğe erişir ve uygulama iz
    bırakmadan kapanır - kullanıcının bildirdiği çökme buydu.
    """
    import gc
    import numpy as np
    from vibrodiag.io.ingest import array_to_binary
    from vibrodiag.ui.workers import LoaderWorker

    data = np.random.randn(2000, 3).astype(np.float32)
    path = tmp_path / "d.f32"
    array_to_binary(data, path, 10_000.0, ("X", "Y", "Z"))

    win = MainWindow()
    loaded = []
    worker = LoaderWorker(str(path), win.config)
    worker.loaded.connect(loaded.append)
    win._start_job(worker)

    del worker            # yerel referans bırakılır
    gc.collect()          # çöp toplayıcı zorlanır

    deadline = QtCore.QElapsedTimer()
    deadline.start()
    while not loaded and deadline.elapsed() < 5000:
        qapp.processEvents()
    assert loaded, "işçi çalışmadı (nesne erken silinmiş olabilir)"
    assert loaded[0].n_samples == 2000
    assert len(win._jobs) <= 1
    win.close()


def test_jobs_are_released_after_completion(qapp, tmp_path):
    import numpy as np
    from vibrodiag.io.ingest import array_to_binary
    from vibrodiag.ui.workers import LoaderWorker

    array_to_binary(np.zeros((500, 3), np.float32), tmp_path / "z.f32",
                    10_000.0, ("X", "Y", "Z"))
    win = MainWindow()
    done = []
    worker = LoaderWorker(str(tmp_path / "z.f32"), win.config)
    worker.finished.connect(lambda: done.append(True))
    win._start_job(worker)
    timer = QtCore.QElapsedTimer()
    timer.start()
    while (done == [] or win._jobs) and timer.elapsed() < 5000:
        qapp.processEvents()
    assert done, "iş tamamlanmadı"
    assert win._jobs == [], "biten işin referansları bırakılmadı"
    win.close()


def test_display_errors_do_not_kill_the_window(qapp, analysed):
    """Çizim sırasındaki bir hata uygulamayı düşürmemeli."""
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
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

    # pencere hâlâ çalışır durumda olmalı
    win._show_result(res)
    assert win.table.rowCount() == 3
    win.close()


def test_file_dialogs_avoid_native_shell_on_windows(qapp, monkeypatch):
    """Windows'ta yerel diyalog kapalı olmalı (shell uzantısı yüklenmesin)."""
    win = MainWindow()
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delenv("VIBRODIAG_NATIVE_DIALOGS", raising=False)
    opts = win._file_dialog_options()
    assert opts & QtWidgets.QFileDialog.Option.DontUseNativeDialog

    monkeypatch.setenv("VIBRODIAG_NATIVE_DIALOGS", "1")
    assert not (win._file_dialog_options()
                & QtWidgets.QFileDialog.Option.DontUseNativeDialog)

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.delenv("VIBRODIAG_NATIVE_DIALOGS", raising=False)
    assert not (win._file_dialog_options()
                & QtWidgets.QFileDialog.Option.DontUseNativeDialog)
    win.close()


def test_close_keeps_source_open_if_thread_will_not_stop(qapp, analysed):
    """İş parçacığı durmazsa memmap kapatılmamalı (erişim ihlali riski)."""
    pipe, _ = analysed
    win = MainWindow()
    win.source = pipe.source
    closed = []
    win.source.close = lambda: closed.append(True)      # type: ignore[assignment]

    class _StuckThread(QtCore.QThread):
        def wait(self, msecs=None):                     # noqa: D102
            return False

    stuck = _StuckThread()
    win._jobs.append((stuck, QtCore.QObject()))
    win.close()
    assert not closed, "durmayan iş parçacığı varken kaynak kapatıldı"


def test_close_releases_source_when_idle(qapp, analysed):
    pipe, _ = analysed
    win = MainWindow()
    win.source = pipe.source
    closed = []
    win.source.close = lambda: closed.append(True)      # type: ignore[assignment]
    win.close()
    assert closed == [True]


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
    for name in ("vibrodiag/ui/main_window.py", "tdms2csv/gui.py"):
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


def test_analysis_signals_arrive_on_the_gui_thread(qapp, sim_factory):
    """İşçi sinyalleri ANA iş parçacığında teslim edilmeli.

    Uygulamanın kullandığı bağlantı biçimi (QObject metodu) korunur; ölçüm
    ayrı bir QObject sonda ile yapılır. Sinyali düz bir fonksiyona bağlamak
    ölçmek istediğimiz hatayı testin kendisinde üretirdi: alıcı QObject
    değilse bağlantı doğrudan kurulur ve slot işçi iş parçacığında çalışır -
    Qt::QueuedConnection verilse bile.
    """
    from vibrodiag.config import AppConfig
    from vibrodiag.pipeline import DiagnosticPipeline
    from vibrodiag.ui.workers import AnalysisWorker

    gui_thread = QtCore.QThread.currentThread()
    source, profile = sim_factory("threadsafe", (), 16.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win.cmb_channel.addItems(list(source.channel_names))
    win.pipeline = DiagnosticPipeline(source, profile, AppConfig())
    win.slider.setRange(0, win.pipeline.n_blocks - 1)

    probe_result, probe_progress = _ThreadProbe(), _ThreadProbe()
    worker = AnalysisWorker(win.pipeline, max_blocks=4)
    worker.result.connect(win.on_result)                  # uygulamadaki biçim
    worker.progress.connect(win._on_analysis_progress)    # uygulamadaki biçim
    worker.result.connect(probe_result.record)
    worker.progress.connect(probe_progress.record)
    win._start_job(worker)

    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._jobs and timer.elapsed() < 60_000:
        qapp.processEvents()

    assert probe_result.threads, "hiç sonuç sinyali gelmedi"
    assert all(t is gui_thread for t in probe_result.threads), \
        "sonuç sinyali işçi iş parçacığında teslim edildi"
    assert all(t is gui_thread for t in probe_progress.threads), \
        "ilerleme sinyali işçi iş parçacığında teslim edildi"
    assert len(win.results) == 4
    win.close()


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


# --------------------------------------------- duraklat / devam et
def test_pause_and_resume_covers_every_block(qapp, sim_factory):
    """Duraklat -> Devam Et: bloklar tekrarlanmadan ve atlanmadan tamamlanmalı."""
    from PySide6 import QtCore
    source, profile = sim_factory("resume", (), 30.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win.cmb_channel.addItems(list(source.channel_names))

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while len(win.results) < 3 and timer.elapsed() < 60_000:
        qapp.processEvents()
    win.on_stop()
    while win._worker is not None and timer.elapsed() < 90_000:
        qapp.processEvents()

    paused_count = len(win.results)
    total = win.pipeline.n_blocks
    assert 0 < paused_count < total, "duraklatma çalışmadı"
    assert win._paused_at == win.results[-1].index + 1
    assert "Devam Et" in win.btn_run.text()
    assert not win.btn_restart.isHidden()

    win.on_run()                                    # devam
    timer.restart()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()

    indices = [r.index for r in win.results]
    assert indices == sorted(indices), "bloklar sırasız"
    assert len(indices) == len(set(indices)), "blok tekrarlandı"
    assert set(indices) == set(range(total)), "blok atlandı"
    assert win._paused_at is None
    assert win.btn_run.text() == "Analizi Başlat"
    win.close()


def test_new_data_clears_pause_state(qapp, sim_factory, tmp_path):
    from vibrodiag.io.ingest import array_to_binary
    import numpy as np
    source, profile = sim_factory("clearpause", (), 16.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win._paused_at = 5
    win.pipeline = object()                          # sahte
    array_to_binary(np.zeros((1000, 3), np.float32), tmp_path / "n.f32",
                    10_000.0, ("X", "Y", "Z"))
    from vibrodiag.io.sources import open_source
    win.on_data_loaded(open_source(tmp_path / "n.f32"))
    assert win._paused_at is None and win.pipeline is None
    win.close()


# --------------------------------------------- ekran tazeleme kısıtlaması
def test_display_is_throttled_but_no_result_is_lost(qapp, sim_factory):
    """Her blok çizilmez ama her blok BİRİKTİRİLİR."""
    from PySide6 import QtCore
    source, profile = sim_factory("throttle", (), 30.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win._draw_interval_ms = 10_000.0                 # çizimi fiilen kapat

    drawn = []
    original = win._show_result
    win._show_result = lambda res: (drawn.append(res.index), original(res))

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()

    total = win.pipeline.n_blocks
    assert len(win.results) == total, "sonuç kaybı var"
    assert len(drawn) < total, "kısıtlama çalışmadı"
    # son blok her hâlükârda çizilmeli
    assert drawn[-1] == total - 1
    win.close()


def test_frozen_label_states(qapp, sim_factory):
    """Canlı takip kapalıyken etiket hangi bloğun görüldüğünü söylemeli."""
    source, profile = sim_factory("frozen", (), 16.0)
    from vibrodiag.config import AppConfig
    from vibrodiag.pipeline import DiagnosticPipeline
    win = MainWindow()
    win.source, win.profile = source, profile
    win.pipeline = DiagnosticPipeline(source, profile, AppConfig())
    res = win.pipeline.analyze(2)
    win.results.append(res)
    win._show_result(res)

    text = win.lbl_block.text()
    assert "Blok 3/" in text                          # 1 tabanlı gösterim
    assert f"{res.block.t0:.2f}" in text and f"{res.block.t1:.2f}" in text
    assert "DONDURULDU" not in text                   # analiz çalışmıyor

    win._worker = object()                            # analiz sürüyormuş gibi
    win.chk_follow.setChecked(False)
    win._update_block_label(res)
    assert "DONDURULDU" in win.lbl_block.text()
    win._worker = None
    win.close()


def test_slider_navigation_turns_off_live_follow(qapp, sim_factory):
    from vibrodiag.config import AppConfig
    from vibrodiag.pipeline import DiagnosticPipeline
    source, profile = sim_factory("slider", (), 16.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win.pipeline = DiagnosticPipeline(source, profile, AppConfig())
    for i in range(3):
        win.results.append(win.pipeline.analyze(i))
    win.slider.setRange(0, win.pipeline.n_blocks - 1)
    win.chk_follow.setChecked(True)

    win.slider.setValue(1)
    qapp.processEvents()
    assert not win.chk_follow.isChecked(), "gezinme canlı takibi kapatmadı"
    assert "Blok 2/" in win.lbl_block.text()
    win.close()


# ------------------------------------------------- analiz aralığı seçimi
def _prepare(win, source, profile):
    win.on_data_loaded(source)
    win.profile = profile
    win._refresh_plan()
    win._update_actions()


def test_narrowing_the_range_limits_which_blocks_are_analysed(qapp, sim_factory):
    """Aralık daraltılınca YALNIZCA seçilen bloklar analiz edilmeli."""
    from PySide6 import QtCore
    source, profile = sim_factory("range", (), 30.0)
    win = MainWindow()
    _prepare(win, source, profile)
    total = len(win._plan)
    assert total > 6, "test için yeterli blok yok"

    win.spin_start.setValue(3)
    win.spin_end.setValue(6)
    assert win._range == (2, 5)

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()

    analysed = sorted(r.index for r in win.results)
    assert analysed == [2, 3, 4, 5], f"aralık dışı blok işlendi: {analysed}"
    assert len(analysed) < total
    win.close()


def test_cursor_cannot_leave_the_selected_range(qapp, sim_factory):
    source, profile = sim_factory("clamp", (), 30.0)
    win = MainWindow()
    _prepare(win, source, profile)
    win.spin_start.setValue(4)
    win.spin_end.setValue(8)

    assert win.slider.minimum() == 3 and win.slider.maximum() == 7
    win.slider.setValue(0)                     # aralığın altına
    assert win.slider.value() == 3
    win.slider.setValue(99)                    # aralığın üstüne
    assert win.slider.value() == 7
    win.close()


def test_range_all_button_restores_full_record(qapp, sim_factory):
    source, profile = sim_factory("rangeall", (), 30.0)
    win = MainWindow()
    _prepare(win, source, profile)
    total = len(win._plan)
    win.spin_start.setValue(2)
    win.spin_end.setValue(3)
    assert win._effective_range() == (1, 2)
    win.on_range_all()
    assert win._range is None
    assert win._effective_range() == (0, total - 1)
    assert win.slider.maximum() == total - 1
    win.close()


def test_range_handles_inverted_input(qapp, sim_factory):
    source, profile = sim_factory("inverted", (), 30.0)
    win = MainWindow()
    _prepare(win, source, profile)
    win.spin_start.setValue(8)
    win.spin_end.setValue(3)                   # bitiş < başlangıç
    lo, hi = win._effective_range()
    assert lo <= hi, "geçersiz aralık kabul edildi"
    win.close()


def test_range_is_clamped_when_plan_shrinks(qapp, sim_factory):
    """Daha kısa bir kayda geçilirse eski aralık taşmamalı."""
    long_source, long_profile = sim_factory("long", (), 40.0)
    short_source, short_profile = sim_factory("short", (), 12.0)
    win = MainWindow()
    _prepare(win, long_source, long_profile)
    win.spin_start.setValue(len(win._plan) - 2)
    win.spin_end.setValue(len(win._plan))

    _prepare(win, short_source, short_profile)
    lo, hi = win._effective_range()
    assert 0 <= lo <= hi < len(win._plan)
    win.close()


def test_range_label_reports_time_window(qapp, sim_factory):
    source, profile = sim_factory("rangelabel", (), 30.0)
    win = MainWindow()
    _prepare(win, source, profile)
    assert "blok" in win.lbl_range.text() and "daraltıldı" not in win.lbl_range.text()
    win.spin_end.setValue(3)
    text = win.lbl_range.text()
    assert "daraltıldı" in text and "s" in text
    win.close()


# ------------------------------------------------------ sekmeler ve FFT
def test_tabs_and_fft_plot(qapp, analysed):
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
    win.cmb_view_channel.addItems(list(pipe.source.channel_names))
    assert win.tabs.count() == 2
    assert win.tabs.tabText(0) == "Genel Bakış"
    assert "FFT" in win.tabs.tabText(1)

    res = results[-1]
    win.results.append(res)
    win._show_result(res)
    assert win.plot_fft.curve.xData is not None and win.plot_fft.curve.xData.size > 0
    # FFT ekseni Hz: en yüksek frekans Nyquist'e yakın olmalı
    assert win.plot_fft.curve.xData[-1] == pytest.approx(
        pipe.source.sample_rate / 2, rel=0.01)
    assert len(win.plot_fft._lines) > 0
    win.close()


def test_display_channel_does_not_change_diagnosis(qapp, analysed):
    """Gösterim kanalı yalnızca çizimi etkiler; teşhis analiz kanalına aittir."""
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
    win.cmb_view_channel.addItems(list(pipe.source.channel_names))
    res = results[-1]
    win.results.append(res)

    win.cmb_view_channel.setCurrentIndex(0)
    win._show_result(res)
    table_first = [win.table.item(0, c).text() for c in range(win.table.columnCount())]
    fft_first = win.plot_fft.curve.yData.copy()

    win.cmb_view_channel.setCurrentIndex(2)
    win._show_result(res)
    table_second = [win.table.item(0, c).text() for c in range(win.table.columnCount())]
    fft_second = win.plot_fft.curve.yData

    assert table_first == table_second, "gösterim kanalı indeksleri değiştirdi"
    assert not np.array_equal(fft_first, fft_second), "FFT kanala göre değişmedi"
    win.close()
