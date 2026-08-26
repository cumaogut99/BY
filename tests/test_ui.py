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
    win._draw_interval_ms = 0.0        # bu test içeriği ölçüyor, kısıtlamayı değil
    for res in results:
        win.on_result(res)             # tarama: yalnızca skaler özet biriktirir
    win.on_preview_ready(results[-1])  # imleç bloğu: paneller bunu gösterir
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


def test_summary_store_keeps_every_block_without_arrays(qapp, analysed):
    """Tüm bloklar özet deposunda kalır; ağır diziler yalnızca TEK blok için.

    Eski davranışta son N sonuç bir halka tamponda tutulur, geriye gidilince
    "blok artık bellekte değil" denirdi. Artık her bloğun skalerleri saklanır
    ve ağır diziler gerektiğinde yeniden hesaplanır.
    """
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
    for res in results:
        win.on_result(res)

    assert len(win.summaries) == len(results), "blok özeti kayboldu"
    blocks = win.summaries.column("block").astype(int).tolist()
    assert blocks == [r.index for r in results]
    # depo blok başına yalnızca birkaç yüz bayt büyür (dizi tutulmaz)
    assert win.summaries.bytes_per_block < 2048
    assert win.summaries.nbytes() <= win.summaries.bytes_per_block * win.summaries.capacity
    win.close()


def test_export_writes_csv(qapp, analysed, tmp_path, monkeypatch):
    pipe, results = analysed
    win = MainWindow()
    win.pipeline = pipe
    for res in results:
        win.summaries.append(res)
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
    assert len(win.summaries) == 4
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
    while len(win.summaries) < 3 and timer.elapsed() < 60_000:
        qapp.processEvents()
    win.on_stop()
    while win._worker is not None and timer.elapsed() < 90_000:
        qapp.processEvents()

    paused_count = len(win.summaries)
    total = win.pipeline.n_blocks
    assert 0 < paused_count < total, "duraklatma çalışmadı"
    assert win._paused_at == int(win.summaries.last("block")) + 1
    assert "Devam Et" in win.btn_run.text()
    assert not win.btn_restart.isHidden()

    win.on_run()                                    # devam
    timer.restart()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()

    indices = win.summaries.column("block").astype(int).tolist()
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
    new_source = open_source(tmp_path / "n.f32")
    win.on_data_loaded(new_source)
    # duraklatma durumu düşer; hat yeni kaynak için baştan kurulur
    assert win._paused_at is None
    assert win.pipeline is None or win.pipeline.source is new_source
    assert win.summaries.capacity and len(win.summaries) == 0
    win.close()


# --------------------------------------------- ekran tazeleme kısıtlaması
def test_display_is_throttled_but_no_result_is_lost(qapp, sim_factory):
    """Trend/etiket her blokta tazelenmez ama her blok BİRİKTİRİLİR."""
    from PySide6 import QtCore
    source, profile = sim_factory("throttle", (), 30.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win._draw_interval_ms = 10_000.0                 # tazelemeyi fiilen kapat

    drawn = []
    original = win._update_trend_plot
    win._update_trend_plot = lambda: drawn.append(len(win.summaries))  # type: ignore

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()
    win._update_trend_plot = original                # type: ignore[assignment]

    total = win.pipeline.n_blocks
    assert len(win.summaries) == total, "sonuç kaybı var"
    assert len(drawn) < total, "kısıtlama çalışmadı"
    win.close()


# --------------------------------------------- gezinti grafiği (navigator)
def test_navigator_range_limits_the_analysis(qapp, sim_factory):
    """Seçilen aralık dışındaki bloklar hiç planlanmamalı."""
    source, profile = sim_factory("navrange", (), 40.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)
    qapp.processEvents()

    full = win._ensure_pipeline().n_blocks
    win.navigator.set_range(10.0, 25.0)
    qapp.processEvents()

    pipe = win._ensure_pipeline()
    assert pipe.n_blocks < full, "aralık seçimi blok sayısını daraltmadı"
    assert pipe.blocks[0].t0 >= 10.0 - 1e-6
    assert pipe.blocks[-1].t1 <= 25.0 + 1e-6
    assert "10.00 – 25.00 s" in win.lbl_range.text()
    win.close()


def test_cursor_selects_the_block_shown_in_the_spectra(qapp, sim_factory):
    """İmleç hangi bloktaysa paneller o bloğu göstermeli."""
    from PySide6 import QtCore
    source, profile = sim_factory("navcursor", (), 30.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)
    qapp.processEvents()

    win.navigator.set_cursor(18.0)
    qapp.processEvents()
    expected = win.pipeline.block_at_time(18.0)

    # imleç bloğu arka planda hesaplanır (tüm sonuçlar bellekte tutulmaz)
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._current is None and timer.elapsed() < 60_000:
        qapp.processEvents()

    assert win._current is not None, "imleç bloğu hesaplanmadı"
    assert win._current.index == expected
    assert win.plot_order.curve.xData.size > 0
    band = win.navigator.block_band.getRegion()
    assert band[0] <= 18.0 <= band[1], "blok bandı imleci kapsamıyor"
    assert f"Blok {expected + 1}/" in win.lbl_block.text()
    win.close()


def test_no_block_is_ever_out_of_memory(qapp, sim_factory):
    """Tarama bittikten sonra İLK bloğa dönmek de bir sonuç üretmeli.

    Eski halka tamponda geriye gidince "blok artık bellekte değil" denirdi;
    artık blok yeniden hesaplanır.
    """
    from PySide6 import QtCore
    source, profile = sim_factory("noevict", (), 30.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)
    qapp.processEvents()

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()
    assert len(win.summaries) == win.pipeline.n_blocks

    first = win.pipeline.blocks[0]
    win.navigator.set_cursor(0.5 * (first.t0 + first.t1))
    timer.restart()
    while (win._current is None or win._current.index != 0) and timer.elapsed() < 60_000:
        qapp.processEvents()

    assert win._current is not None and win._current.index == 0
    assert "bellekte değil" not in win.statusBar().currentMessage()
    win.close()


def test_step_buttons_walk_block_by_block(qapp, sim_factory):
    source, profile = sim_factory("navstep", (), 30.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)
    qapp.processEvents()

    win.navigator.set_cursor(win.pipeline.blocks[2].t0 + 0.01)
    start = win.pipeline.block_at_time(win.navigator.cursor_time())
    win.step_block(+1)
    assert win.pipeline.block_at_time(win.navigator.cursor_time()) == start + 1
    win.step_block(-1)
    assert win.pipeline.block_at_time(win.navigator.cursor_time()) == start
    win.close()


def test_block_label_reports_the_cursor_block(qapp, sim_factory):
    """Etiket imlecin bulunduğu bloğu ve zaman aralığını söylemeli."""
    from vibrodiag.config import AppConfig
    from vibrodiag.pipeline import DiagnosticPipeline
    source, profile = sim_factory("label", (), 16.0)
    win = MainWindow()
    win.source, win.profile = source, profile
    win.pipeline = DiagnosticPipeline(source, profile, AppConfig())
    res = win.pipeline.analyze(2)
    win.on_preview_ready(res)

    text = win.lbl_block.text()
    assert "Blok 3/" in text                          # 1 tabanlı gösterim
    assert f"{res.block.t0:.2f}" in text and f"{res.block.t1:.2f}" in text
    assert "⧗" not in text                            # gösterilen blok güncel

    win._update_block_label(0)                        # imleç başka bloğa gitti
    assert "⧗" in win.lbl_block.text()                # hesap bekleniyor
    win.close()


def test_first_block_is_shown_without_running_the_sweep(qapp, sim_factory):
    """Canlı takip yok: veri+devir gelince ilk blok kendiliğinden gösterilir."""
    from PySide6 import QtCore
    source, profile = sim_factory("initial", (), 20.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)               # profil zaten hazır -> ilk blok
    timer = QtCore.QElapsedTimer()
    timer.start()
    while win._current is None and timer.elapsed() < 60_000:
        qapp.processEvents()

    assert win._current is not None, "ilk blok gösterilmedi"
    assert len(win.summaries) == 0, "tarama çalışmadan özet birikti"
    assert win.plot_wave.curve.xData.size > 0
    win.close()


def test_cursor_request_during_sweep_is_served_by_the_same_thread(qapp, sim_factory):
    """Tarama sürerken imleç isteği aynı iş parçacığında karşılanmalı.

    Tek `DiagnosticPipeline` iki iş parçacığından kullanılırsa iç tamponlar
    bozulur; istek tarama işçisine bırakılır ve blok sınırında yanıtlanır.
    """
    from PySide6 import QtCore
    source, profile = sim_factory("sweeppreview", (), 30.0)
    win = MainWindow()
    win.profile = profile
    win.on_data_loaded(source)
    qapp.processEvents()

    win.on_run()
    timer = QtCore.QElapsedTimer()
    timer.start()
    while len(win.summaries) < 2 and timer.elapsed() < 90_000:
        qapp.processEvents()

    target = win.pipeline.n_blocks - 1
    block = win.pipeline.blocks[target]
    win._pending_preview = target
    win._fire_preview()
    assert win._preview_worker is None, "tarama sürerken ayrı önizleme işçisi açıldı"

    previews = []
    win._worker.preview.connect(previews.append)
    while not previews and win._worker is not None and timer.elapsed() < 180_000:
        qapp.processEvents()
    while win._worker is not None and timer.elapsed() < 240_000:
        qapp.processEvents()

    assert previews, "imleç isteği karşılanmadı"
    assert previews[-1].index == target
    assert previews[-1].block.t0 == pytest.approx(block.t0)
    # tarama yine de eksiksiz tamamlanmalı (önizleme durumu bozmadı)
    assert len(win.summaries) == win.pipeline.n_blocks
    win.close()
