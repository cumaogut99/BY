"""Ana pencere: zaman ekseni gezintisi + 4 grafik paneli + teşhis panosu.

Yerleşim:
    +-------------------------------------------------------------------+
    | Zaman Alanı - TÜM KAYIT  [analiz aralığı]  [imleç]                 |
    | Aralık: 12.4 - 88.2 s (1.240 blok)   ◀ Blok 37/1240 ▶              |
    +--------------------------+------------------------+---------------+
    | 1. Zaman/Açı dalga formu | 2. Order spektrumu     | Sağlık skoru  |
    |--------------------------|------------------------| İndeks tablosu|
    | 3. Fast Kurtogram        | 4. Zarf spektrumu      | Çıkarım metni |
    +--------------------------+------------------------+---------------+

Çalışma modeli (önceden toplanmış veri):
  * Üstteki gezinti grafiği kaydın TAMAMINI gösterir. Veri RAM'e alınmaz;
    `.tlod` piramidinden yalnızca ekrana düşecek min/max kovaları okunur.
  * Kullanıcı taralı bölgeyle ANALİZ ARALIĞINI seçer; bloklar yalnızca bu
    aralık için planlanır.
  * İMLEÇ hangi bloğun üzerindeyse, alttaki dört panel o bloğun verisini
    gösterir. İlgili blok gerektiğinde YENİDEN hesaplanır; bu yüzden hiçbir
    blok "bellekte değil" durumuna düşmez.
  * Sıralı taramadan yalnızca SKALER indeksler biriktirilir (trend + CSV).
    Ağır diziler tek bir blok için, o an ekranda olan blok için tutulur.

Tüm ağır iş arka planda (QThread) yapılır; UI hiçbir zaman bloklanmaz.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..config import AppConfig
from ..io.lod import EnvelopeProvider, LodPyramid
from ..io.sources import SignalSource
from ..io.tacho import RpmProfile, constant_rpm_profile, load_rpm_csv
from ..pipeline import BlockResult, DiagnosticPipeline
from ..summary import BlockSummaryStore
from .diagnostics import installed_log_path, log
from .navigator import TimeNavigator
from .panels import DiagnosisTextBox, HealthPanel, IndicatorTable, KinematicsPanel
from .plots import EnvelopePlot, KurtogramPlot, OrderSpectrumPlot, TimeWaveformPlot, TrendPlot
from .workers import AnalysisWorker, LoaderWorker, PreviewWorker

__all__ = ["MainWindow", "run_app"]

DARK_QSS = """
QMainWindow, QWidget { background-color:#0e1116; color:#c8d0dc; }
QGroupBox { border:1px solid #2a3140; border-radius:4px; margin-top:8px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; color:#8fa0b8; }
QToolBar { background:#151a22; border-bottom:1px solid #2a3140; spacing:6px; }
QPushButton { background:#1c2430; border:1px solid #2f3a4a; padding:5px 12px;
              border-radius:3px; color:#dfe6f0; }
QPushButton:hover { background:#25303f; }
QPushButton:disabled { color:#5b6675; border-color:#232a34; }
QTableWidget { background:#12151c; gridline-color:#2a3140; }
QHeaderView::section { background:#1b2029; color:#9aa6b8; border:0; padding:4px; }
QStatusBar { background:#151a22; color:#8fa0b8; }
QComboBox, QSpinBox { background:#1c2430; border:1px solid #2f3a4a; padding:3px;
                      color:#dfe6f0; }
QSlider::groove:horizontal { height:4px; background:#2a3140; }
QSlider::handle:horizontal { background:#4aa3ff; width:12px; margin:-5px 0;
                             border-radius:6px; }
"""


class MainWindow(QtWidgets.QMainWindow):
    """Titreşim analizi ve dişli kutusu arıza teşhis uygulaması."""

    # İmleç sürüklenirken her piksel için blok hesaplanmaz; sürükleme
    # durduktan bu kadar sonra tek bir hesap yapılır.
    PREVIEW_DEBOUNCE_MS = 180

    def __init__(self, config: Optional[AppConfig] = None):
        super().__init__()
        self.config = config or AppConfig()
        self.source: Optional[SignalSource] = None
        self.profile: Optional[RpmProfile] = None
        self.pipeline: Optional[DiagnosticPipeline] = None
        self.lod: Optional[LodPyramid] = None
        self.envelope: Optional[EnvelopeProvider] = None

        # Bloklardan yalnızca SKALER indeksler biriktirilir (bkz. summary.py).
        self.summaries = BlockSummaryStore()
        # Ekranda gösterilen TEK ağır sonuç; imleç taşınınca yenisiyle değişir.
        self._current: Optional[BlockResult] = None

        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[QtCore.QObject] = None
        self._preview_worker: Optional[PreviewWorker] = None
        self._pending_preview: Optional[int] = None
        # Çalışan iş parçacıkları ve işçileri: PYTHON REFERANSI BURADA TUTULUR.
        # moveToThread() sahiplik oluşturmaz; referans tutulmazsa çöp toplayıcı
        # işçiyi thread çalışırken silebilir -> serbest bırakılmış belleğe
        # erişim -> uygulama iz bırakmadan kapanır.
        self._jobs: List[Tuple[QtCore.QThread, QtCore.QObject]] = []
        # Duraklatma durumu: durdurulduğunda sıradaki blok indeksi burada
        # tutulur; "Devam Et" analizi baştan başlatmak yerine buradan sürdürür.
        self._paused_at: Optional[int] = None
        # Trend/durum tazelemesi kısıtlaması: her blokta yeniden çizmek analiz
        # maliyetini aşar. Sonuçların HEPSİ biriktirilir, yalnızca EKRAN
        # tazelemesi sınırlanır.
        self._last_draw_ms = 0.0
        self._draw_interval_ms = 200.0
        self._trend_keys = ("fm4", "fm0", "slf", "na4_star")
        self._range: Tuple[float, float] = (0.0, 0.0)

        self.setWindowTitle("VibroDiag - Dişli Kutusu Titreşim Teşhisi")
        self.resize(1680, 1020)
        self.setStyleSheet(DARK_QSS)
        self._build_ui()
        self._update_actions()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        tb = QtWidgets.QToolBar("Araçlar")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.btn_data = QtWidgets.QPushButton("Veri Yükle")
        self.btn_data.clicked.connect(self.on_load_data)
        self.btn_rpm = QtWidgets.QPushButton("Devir Yükle")
        self.btn_rpm.clicked.connect(self.on_load_rpm)
        self.btn_const_rpm = QtWidgets.QPushButton("Sabit Devir")
        self.btn_const_rpm.clicked.connect(self.on_constant_rpm)
        self.btn_run = QtWidgets.QPushButton("Analizi Başlat")
        self.btn_run.clicked.connect(self.on_run)
        self.btn_restart = QtWidgets.QPushButton("Baştan Başlat")
        self.btn_restart.setToolTip("Trend ve NA4* temel çizgilerini sıfırlayıp "
                                    "aralığın ilk bloğundan yeniden başlar")
        self.btn_restart.clicked.connect(self.on_restart)
        self.btn_stop = QtWidgets.QPushButton("Duraklat")
        self.btn_stop.setToolTip("Analizi duraklatır; 'Devam Et' ile kaldığı "
                                 "yerden sürdürülür")
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_export = QtWidgets.QPushButton("CSV Dışa Aktar")
        self.btn_export.clicked.connect(self.on_export)

        self.cmb_channel = QtWidgets.QComboBox()
        self.cmb_channel.currentTextChanged.connect(self.on_channel_changed)
        self.cmb_wave = QtWidgets.QComboBox()
        self.cmb_wave.addItems(["Ham zaman sinyali", "TSA (açı serisi)"])
        self.cmb_wave.currentIndexChanged.connect(lambda _: self._refresh_view())
        self.chk_sidebands = QtWidgets.QCheckBox("Yan bant işaretçileri")
        self.chk_sidebands.setChecked(True)
        self.chk_sidebands.toggled.connect(self.on_sidebands_toggled)
        self.chk_log = QtWidgets.QCheckBox("Log ölçek")
        self.chk_log.setToolTip("Spektrum genliklerini logaritmik göster "
                                "(küçük yan bantlar belirginleşir)")
        self.chk_log.toggled.connect(self.on_log_toggled)

        for w in (self.btn_data, self.btn_rpm, self.btn_const_rpm):
            tb.addWidget(w)
        tb.addSeparator()
        tb.addWidget(self.btn_run)
        tb.addWidget(self.btn_stop)
        tb.addWidget(self.btn_restart)
        tb.addWidget(self.btn_export)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Kanal: "))
        tb.addWidget(self.cmb_channel)
        tb.addWidget(QtWidgets.QLabel("  Dalga formu: "))
        tb.addWidget(self.cmb_wave)
        tb.addWidget(self.chk_sidebands)
        tb.addWidget(self.chk_log)

        # --- üst: tüm kaydın zaman alanı + aralık seçimi + imleç ---
        self.navigator = TimeNavigator()
        self.navigator.rangeChanged.connect(self.on_range_changed)
        self.navigator.rangeDragged.connect(self.on_range_dragged)
        self.navigator.cursorMoved.connect(self.on_cursor_moved)

        self.btn_range_all = QtWidgets.QPushButton("Tüm Kayıt")
        self.btn_range_all.setToolTip("Analiz aralığını kaydın tamamı yapar")
        self.btn_range_all.clicked.connect(self.on_select_all)
        self.btn_range_view = QtWidgets.QPushButton("Görüneni Seç")
        self.btn_range_view.setToolTip("Gezinti grafiğinde görünen pencereyi "
                                       "analiz aralığı yapar")
        self.btn_range_view.clicked.connect(self.on_select_visible)
        self.btn_prev = QtWidgets.QPushButton("◀")
        self.btn_prev.setToolTip("İmleci bir önceki bloğa taşır")
        self.btn_prev.setFixedWidth(38)
        self.btn_prev.clicked.connect(lambda: self.step_block(-1))
        self.btn_next = QtWidgets.QPushButton("▶")
        self.btn_next.setToolTip("İmleci bir sonraki bloğa taşır")
        self.btn_next.setFixedWidth(38)
        self.btn_next.clicked.connect(lambda: self.step_block(+1))

        self.lbl_range = QtWidgets.QLabel("Analiz aralığı: —")
        self.lbl_range.setMinimumWidth(300)
        self.lbl_block = QtWidgets.QLabel("Blok: —")
        self.lbl_block.setMinimumWidth(340)

        bar = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(8, 2, 8, 2)
        bl.addWidget(self.btn_range_all)
        bl.addWidget(self.btn_range_view)
        bl.addWidget(self.lbl_range)
        bl.addStretch(1)
        bl.addWidget(self.btn_prev)
        bl.addWidget(self.btn_next)
        bl.addWidget(self.lbl_block)

        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(2)
        tl.addWidget(self.navigator)
        tl.addWidget(bar)

        # --- grafikler ---
        self.plot_wave = TimeWaveformPlot()
        self.plot_order = OrderSpectrumPlot()
        self.plot_kurt = KurtogramPlot()
        self.plot_env = EnvelopePlot()
        self.plot_trend = TrendPlot()

        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setSpacing(6)
        grid.addWidget(self.plot_wave, 0, 0)
        grid.addWidget(self.plot_order, 0, 1)
        grid.addWidget(self.plot_kurt, 1, 0)
        grid.addWidget(self.plot_env, 1, 1)
        plots = QtWidgets.QWidget()
        plots.setLayout(grid)

        # --- sağ pano ---
        self.health = HealthPanel()
        self.table = IndicatorTable(self.pipeline_thresholds())
        self.text = DiagnosisTextBox()
        self.kinematics = KinematicsPanel()

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(4, 4, 4, 4)
        rl.addWidget(self.health)
        box_ci = QtWidgets.QGroupBox("Sağlık İndeksleri (dişli bazında)")
        bl2 = QtWidgets.QVBoxLayout(box_ci)
        bl2.addWidget(self.table)
        rl.addWidget(box_ci)
        box_dx = QtWidgets.QGroupBox("Teşhis / Çıkarım")
        dl = QtWidgets.QVBoxLayout(box_dx)
        dl.addWidget(self.text)
        rl.addWidget(box_dx, 1)
        rl.addWidget(self.kinematics)
        rl.addWidget(self.plot_trend, 1)
        right.setMinimumWidth(520)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(plots)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(top)
        cl.addWidget(splitter, 1)
        self.setCentralWidget(central)

        # imleç sürüklenirken tek bir hesap yapılması için geciktirme
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(self.PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._fire_preview)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Veri ve devir dosyası yükleyin.")

    def pipeline_thresholds(self):
        from ..diagnosis.thresholds import Thresholds
        return Thresholds()

    # --------------------------------------------------- iş parçacığı yönetimi
    def _start_job(self, worker: QtCore.QObject) -> QtCore.QThread:
        """İşçiyi kendi iş parçacığında başlatır ve yaşam süresini garantiler."""
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        self._jobs.append((thread, worker))
        # DİKKAT: closure/lambda yerine gerçek slot. PySide6'da bir sinyal
        # QObject olmayan bir çağrılabilire bağlanırsa alıcının iş parçacığı
        # bilinmediği için bağlantı DOĞRUDAN olur ve slot işçi iş parçacığında
        # çalışır. Bağlı slot bir QObject metodu olduğunda ise otomatik
        # kuyruklanır ve ana iş parçacığında çalışır (bkz. _on_job_finished).
        thread.finished.connect(self._on_job_finished)
        thread.start()
        return thread

    @QtCore.Slot()
    def _on_job_finished(self) -> None:
        """Biten iş parçacığının referanslarını bırakır (ana iş parçacığında)."""
        thread = self.sender()
        self._jobs = [(t, w) for (t, w) in self._jobs if t is not thread]

    def _file_dialog_options(self) -> "QtWidgets.QFileDialog.Option":
        """Dosya diyaloğu seçenekleri.

        Windows'ta YEREL diyalog, kurulu shell uzantılarını (DLP/sınıflandırma
        araçları, antivirüs, bulut senkronizasyonu) doğrudan bu sürece yükler.
        Bu uzantılar Qt'nin boyama döngüsüne müdahale edip uygulamayı iz
        bırakmadan kapatabilir. Qt'nin kendi diyaloğu bu riski tamamen ortadan
        kaldırır. Yerel diyalog gerekiyorsa VIBRODIAG_NATIVE_DIALOGS=1 ile
        geri açılabilir.
        """
        opts = QtWidgets.QFileDialog.Option(0)
        if os.name == "nt" and os.environ.get("VIBRODIAG_NATIVE_DIALOGS") != "1":
            opts |= QtWidgets.QFileDialog.Option.DontUseNativeDialog
        return opts

    # ------------------------------------------------------- veri yükleme
    @QtCore.Slot()
    def on_load_data(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "İvmeölçer verisi seç", "",
            "Titreşim verisi (*.f32 *.bin *.raw *.npy *.csv *.txt);;Tüm dosyalar (*)",
            options=self._file_dialog_options(),
        )
        if not path:
            return
        usecols = None
        sample_rate = None
        if Path(path).suffix.lower() in (".csv", ".txt", ".tsv"):
            from .import_dialog import ImportDialog
            try:
                dlg = ImportDialog(Path(path), self.config.acquisition.channels,
                                   self.config.acquisition.sample_rate, self)
            except Exception as exc:                    # noqa: BLE001
                self.on_error(f"Dosya tanınamadı: {exc}")
                return
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            settings = dlg.settings()
            usecols, sample_rate = settings.usecols, settings.sample_rate

        self.statusBar().showMessage(f"Yükleniyor: {path}")
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)

        log.info("Veri yükleniyor: %s (usecols=%s, fs=%s)", path, usecols, sample_rate)
        worker = LoaderWorker(path, self.config, usecols=usecols,
                              sample_rate=sample_rate)
        worker.progress.connect(self._on_load_progress)
        worker.lod_ready.connect(self.on_lod_ready)
        worker.loaded.connect(self.on_data_loaded)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self._on_loader_finished)
        self._start_job(worker)

    @QtCore.Slot()
    def _on_loader_finished(self) -> None:
        self.progress.setVisible(False)

    @QtCore.Slot(float, str)
    def _on_load_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        self.statusBar().showMessage(message)

    @QtCore.Slot(object)
    def on_lod_ready(self, lod: Optional[LodPyramid]) -> None:
        """Zaman ekseni piramidi hazır (`loaded` sinyalinden hemen önce gelir)."""
        if self.lod is not None and self.lod is not lod:
            self.lod.close()
        self.lod = lod

    @QtCore.Slot(object)
    def on_data_loaded(self, source: SignalSource) -> None:
        old = self.source
        self.source = source
        self._paused_at = None          # yeni veri -> sürdürülecek analiz yok
        self.pipeline = None
        self._current = None
        self.summaries.clear()
        self.plot_trend.clear_series()
        # Eski memmap yalnızca onu okuyabilecek bir iş kalmadıysa kapatılır;
        # aksi halde serbest bırakılmış belleğe okuma yapılır.
        if (old is not None and old is not source
                and self._worker is None and self._preview_worker is None):
            old.close()

        self.cmb_channel.blockSignals(True)
        self.cmb_channel.clear()
        self.cmb_channel.addItems(list(source.channel_names))
        self.cmb_channel.blockSignals(False)

        # gezinti grafiği: piramit varsa ondan, yoksa ham veriden okur
        self.envelope = EnvelopeProvider(source, self.lod)
        self.navigator.set_provider(self.envelope, self.cmb_channel.currentText() or 0)
        self._range = (0.0, float(source.duration))

        size_gb = source.n_samples * source.n_channels * 4 / 1e9
        pyramid = "piramit hazır" if self.lod is not None else "piramit yok (ham okuma)"
        self.statusBar().showMessage(
            f"Yüklendi: {source.n_samples:,} örnek/kanal, {source.duration:.1f} s, "
            f"{source.sample_rate:.0f} Hz, ~{size_gb:.2f} GB (bellek eşlemeli, {pyramid})"
        )
        self._update_range_label()
        self._update_actions()
        self._show_initial_block()

    def _show_initial_block(self) -> None:
        """Veri ve devir profili hazırsa imlecin durduğu bloğu hemen gösterir.

        Canlı takip kaldırıldığı için paneller "akan" bir görüntüyle dolmaz;
        ilk bloğun ekrana gelmesi bu çağrıya bağlıdır.
        """
        if self.source is None or self.profile is None or self._current is not None:
            return
        self.on_cursor_moved(self.navigator.cursor_time())

    @QtCore.Slot()
    def on_load_rpm(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Devir (RPM) dosyası seç", "", "CSV (*.csv *.txt);;Tüm dosyalar (*)",
            options=self._file_dialog_options(),
        )
        if not path:
            return
        try:
            self.profile = load_rpm_csv(path)
        except Exception as exc:                       # noqa: BLE001
            self.on_error(str(exc))
            return
        self.pipeline = None
        self.statusBar().showMessage(
            f"Devir profili: {self.profile.mean_rpm:.0f} d/dk ortalama "
            f"({self.profile.rpm.min():.0f}-{self.profile.rpm.max():.0f}), "
            f"{self.profile.total_revs:.0f} tur"
        )
        self._update_range_label()
        self._update_actions()
        self._show_initial_block()

    @QtCore.Slot()
    def on_constant_rpm(self) -> None:
        if self.source is None:
            self.on_error("Önce veri yükleyin.")
            return
        rpm, ok = QtWidgets.QInputDialog.getDouble(
            self, "Sabit Devir", "Krank devri [d/dk]:", 1200.0, 1.0, 100000.0, 1
        )
        if not ok:
            return
        self.profile = constant_rpm_profile(rpm, self.source.duration)
        self.pipeline = None
        self.statusBar().showMessage(f"Sabit devir profili: {rpm:.0f} d/dk")
        self._update_range_label()
        self._update_actions()
        self._show_initial_block()

    # --------------------------------------------------------- analiz aralığı
    @QtCore.Slot(float, float)
    def on_range_dragged(self, t0: float, t1: float) -> None:
        """Sürükleme sırasında yalnızca etiket güncellenir (hesap yapılmaz)."""
        self.lbl_range.setText(f"Analiz aralığı: {t0:.2f} – {t1:.2f} s  (…)")

    @QtCore.Slot(float, float)
    def on_range_changed(self, t0: float, t1: float) -> None:
        """Aralık kesinleşti: blok planı yeniden kurulur, birikim sıfırlanır."""
        if abs(t0 - self._range[0]) < 1e-9 and abs(t1 - self._range[1]) < 1e-9:
            return
        self._range = (float(t0), float(t1))
        if self._worker is not None:
            self._worker.stop()
            self.statusBar().showMessage("Aralık değişti: tarama durduruluyor.")
        self.pipeline = None
        self._paused_at = None
        self.summaries.clear()
        self.plot_trend.clear_series()
        self._update_range_label()
        self._update_actions()
        # imleç aralığın dışında kaldıysa içeri çekilir
        t = self.navigator.cursor_time()
        if not (t0 <= t <= t1):
            self.navigator.set_cursor(t0)
        else:
            self.on_cursor_moved(t)

    @QtCore.Slot()
    def on_select_all(self) -> None:
        self.navigator.select_all()

    @QtCore.Slot()
    def on_select_visible(self) -> None:
        self.navigator.select_visible()

    def _ensure_pipeline(self) -> Optional[DiagnosticPipeline]:
        """Seçili aralık için hattı (gerekiyorsa) kurar."""
        if self.pipeline is not None:
            return self.pipeline
        if self.source is None or self.profile is None:
            return None
        t0, t1 = self._range
        if t1 <= t0:
            t0, t1 = 0.0, float(self.source.duration)
        try:
            self.pipeline = DiagnosticPipeline(
                self.source, self.profile, self.config,
                primary_channel=self.cmb_channel.currentText() or None,
                t_start=t0, t_end=t1,
            )
        except Exception as exc:                       # noqa: BLE001
            self.on_error(str(exc))
            return None
        return self.pipeline

    def _update_range_label(self) -> None:
        t0, t1 = self._range
        if self.source is None:
            self.lbl_range.setText("Analiz aralığı: —")
            return
        pipe = self._ensure_pipeline()
        if pipe is None:
            self.lbl_range.setText(
                f"Analiz aralığı: {t0:.2f} – {t1:.2f} s  (devir profili bekleniyor)")
            return
        done = len(self.summaries)
        suffix = f", {done} analiz edildi" if done else ""
        self.lbl_range.setText(
            f"Analiz aralığı: {t0:.2f} – {t1:.2f} s  "
            f"({pipe.n_blocks} blok{suffix})"
        )

    # ---------------------------------------------------------------- imleç
    @QtCore.Slot(float)
    def on_cursor_moved(self, t: float) -> None:
        """İmleç taşındı: ilgili blok belirlenir, hesabı geciktirmeli yapılır."""
        pipe = self._ensure_pipeline()
        if pipe is None or not pipe.blocks:
            self.navigator.set_block_band(None, None)
            return
        index = pipe.block_at_time(t)
        if index is None:
            return
        block = pipe.blocks[index]
        self.navigator.set_block_band(block.t0, block.t1)
        self._update_block_label(index)
        self._pending_preview = index
        self._preview_timer.start()

    def step_block(self, delta: int) -> None:
        """İmleci komşu bloğun ortasına taşır."""
        pipe = self._ensure_pipeline()
        if pipe is None or not pipe.blocks:
            return
        current = pipe.block_at_time(self.navigator.cursor_time()) or 0
        index = int(min(max(current + int(delta), 0), pipe.n_blocks - 1))
        block = pipe.blocks[index]
        self.navigator.set_cursor(0.5 * (block.t0 + block.t1))

    @QtCore.Slot()
    def _fire_preview(self) -> None:
        """Bekleyen imleç isteğini uygun iş parçacığına yönlendirir."""
        index = self._pending_preview
        if index is None:
            return
        pipe = self.pipeline
        if pipe is None or not (0 <= index < pipe.n_blocks):
            return
        if self._worker is not None:
            # Tarama sürüyor: istek AYNI iş parçacığında karşılanır, böylece
            # tek hat iki yerden birden kullanılmaz.
            self._worker.request_preview(index)
            self._pending_preview = None
            return
        if self._preview_worker is not None:
            self._preview_timer.start()          # önceki hesap bitince tekrar dene
            return
        self._pending_preview = None
        worker = PreviewWorker(pipe, index)
        worker.result.connect(self.on_preview_ready)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self._on_preview_finished)
        self._preview_worker = worker
        self._start_job(worker)

    @QtCore.Slot()
    def _on_preview_finished(self) -> None:
        self._preview_worker = None
        if self._pending_preview is not None:
            self._preview_timer.start()

    @QtCore.Slot(object)
    def on_preview_ready(self, res: BlockResult) -> None:
        """İmlecin bulunduğu blok hesaplandı: paneller bu bloğu gösterir."""
        self._current = res
        self._show_result(res)

    # ------------------------------------------------------------- analiz
    @QtCore.Slot()
    def on_run(self) -> None:
        """Seçili aralığı taramaya başlar; duraklatılmışsa kaldığı yerden sürer."""
        if self.source is None or self.profile is None:
            self.on_error("Veri ve devir profili gerekli.")
            return
        pipe = self._ensure_pipeline()
        if pipe is None:
            return
        if pipe.n_blocks == 0:
            self.on_error("Analiz edilecek blok yok: seçilen aralık çok kısa "
                          "veya devir çok düşük.")
            return

        resuming = self._paused_at is not None and 0 < self._paused_at < pipe.n_blocks
        if resuming:
            start = int(self._paused_at)
        else:
            self.summaries.clear()
            self._paused_at = None
            self.plot_trend.clear_series()
            pipe.reset_state()
            start = 0

        self.progress.setVisible(True)
        self.progress.setRange(0, max(1, pipe.n_blocks - start))
        self.progress.setValue(0)
        self._last_draw_ms = 0.0

        worker = AnalysisWorker(pipe, start_index=start)
        worker.result.connect(self.on_result)
        worker.preview.connect(self.on_preview_ready)
        worker.progress.connect(self._on_analysis_progress)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self.on_analysis_finished)
        self._worker = worker
        self._thread = self._start_job(worker)
        self._update_actions(running=True)
        log.info("Analiz %s: blok %d/%d, kanal %s, aralık %.2f-%.2f s",
                 "sürdürülüyor" if resuming else "başladı",
                 start, pipe.n_blocks, pipe.primary_channel, *self._range)
        self.statusBar().showMessage(
            (f"Kaldığı yerden sürdürülüyor: blok {start}/{pipe.n_blocks}"
             if resuming else
             f"Analiz başladı: {pipe.n_blocks} blok "
             f"({self._range[0]:.2f}–{self._range[1]:.2f} s), "
             f"birincil kanal {pipe.primary_channel}")
        )

    @QtCore.Slot(int, int)
    def _on_analysis_progress(self, done: int, total: int) -> None:
        self.progress.setValue(done)

    @QtCore.Slot()
    def on_restart(self) -> None:
        """Duraklatma durumunu atıp aralığın ilk bloğundan başlatır."""
        self._paused_at = None
        self.summaries.clear()
        if self.pipeline is not None:
            self.pipeline.reset_state()
        self.on_run()

    @QtCore.Slot()
    def on_stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
        self.statusBar().showMessage("Duraklatılıyor (işlenen blok tamamlanıyor)...")

    @QtCore.Slot()
    def on_analysis_finished(self) -> None:
        self.progress.setVisible(False)
        self._thread = None
        self._worker = None
        self._update_trend_plot()

        last = int(self.summaries.last("block")) if self.summaries else -1
        total = self.pipeline.n_blocks if self.pipeline else 0
        if 0 <= last + 1 < total:
            self._paused_at = last + 1
            msg = (f"Duraklatıldı: {last + 1}/{total} blok işlendi. "
                   f"'Devam Et' ile kaldığı yerden sürdürebilirsiniz.")
        else:
            self._paused_at = None
            msg = (f"Analiz tamamlandı: {total} blok "
                   f"({self._range[0]:.2f}–{self._range[1]:.2f} s). "
                   f"İmleci taşıyarak herhangi bir bloğu inceleyebilirsiniz.")
        self._update_range_label()
        self._update_actions(running=False)
        log.info(msg)
        self.statusBar().showMessage(msg)
        # tarama bitti: imlecin bulunduğu blok yoksa ilkini göster
        if self._current is None and self.pipeline is not None and self.pipeline.blocks:
            self.on_cursor_moved(self.navigator.cursor_time())

    @QtCore.Slot(object)
    def on_result(self, res: BlockResult) -> None:
        """Tarama sonucu: yalnızca SKALER özet saklanır, ağır diziler bırakılır.

        Ekrandaki paneller buradan güncellenmez; onlar imlecin bulunduğu bloğu
        gösterir. Bu sayede uzun kayıtlarda bellek blok sayısıyla değil, tek
        bir blok sonucuyla sınırlı kalır.
        """
        self.summaries.append(res)
        now = time.monotonic() * 1000.0
        if now - self._last_draw_ms < self._draw_interval_ms:
            return                       # yalnızca EKRAN tazelemesi kısıtlanır
        self._last_draw_ms = now
        self._update_trend_plot()
        self._update_range_label()

    # ---------------------------------------------------------- görünüm ayarı
    @QtCore.Slot(str)
    def on_channel_changed(self, name: str) -> None:
        # birincil kanal analizi baştan gerektirir; duraklatma geçersizleşir
        if self._paused_at is not None and self._worker is None:
            self._paused_at = None
            self.pipeline = None
            self._update_actions()
            self.statusBar().showMessage(
                "Kanal değişti: analiz baştan başlatılmalı.")
        if name:
            self.navigator.set_channel(name)
        self._refresh_view()

    @QtCore.Slot(bool)
    def on_sidebands_toggled(self, checked: bool) -> None:
        self.plot_order.set_show_sidebands(checked)
        self._refresh_view()

    @QtCore.Slot(bool)
    def on_log_toggled(self, checked: bool) -> None:
        self.plot_order.set_log_mode(checked)
        self.plot_env.set_log_mode(checked)
        self._refresh_view()

    def _refresh_view(self) -> None:
        """Ekrandaki bloğu yeniden çizer (yeni hesap yapmaz)."""
        if self._current is not None:
            self._show_result(self._current)

    # ------------------------------------------------------------ gösterim
    def _show_result(self, res: BlockResult) -> None:
        """Sonucu panellere basar.

        Buradaki her çağrı Qt'nin boyama döngüsünü tetikler. PySide6, C++
        tarafından çağrılan Python kodunda yakalanmayan bir istisna olursa
        süreci sonlandırır; bu yüzden gösterim hataları yutulur, log'a yazılır
        ve kullanıcıya durum çubuğundan bildirilir - uygulama ayakta kalır.
        """
        try:
            self._show_result_unsafe(res)
        except Exception:                                   # noqa: BLE001
            log.exception("Blok %s gösterilemedi", res.index)
            self.statusBar().showMessage(
                f"Blok {res.index} çizilemedi (ayrıntı log dosyasında)."
            )

    def _show_result_unsafe(self, res: BlockResult) -> None:
        ch = self.cmb_channel.currentText() or res.primary_channel

        # 1) dalga formu
        if self.cmb_wave.currentIndex() == 0:
            self.plot_wave.set_mode("time")
            self.plot_wave.update_data(res.time_x, res.time_y)
        else:
            self.plot_wave.set_mode("angle")
            self.plot_wave.update_data(res.angle_x, res.angle_y)

        # 2) order spektrumu
        sp = res.order_spectra.get(ch) or next(iter(res.order_spectra.values()), None)
        if sp is not None:
            gb = self.config.gearbox
            focus = gb.max_order * self.config.analysis.mesh_harmonics * 1.15
            self.plot_order.update_data(sp.orders, sp.amplitude, res.markers,
                                        focus_order=focus)

        # 3) kurtogram
        self.plot_kurt.update_data(res.kurtogram)

        # 4) zarf spektrumu
        gb = self.config.gearbox
        shaft_orders = {sh.key: (sh.ratio, sh.name) for sh in gb.shafts}
        self.plot_env.update_data(res.envelope, shaft_orders)

        # 5) teşhis panosu
        total = self.pipeline.n_blocks if self.pipeline else 0
        if res.report is not None:
            extra = (f"Blok {res.index + 1}/{total}"
                     f" | t = {res.block.t0:.2f}-{res.block.t1:.2f} s"
                     f" | {res.mean_rpm:.0f} d/dk"
                     f" | {res.elapsed_ms:.0f} ms")
            self.health.update_report(res.report, extra)
            self.text.update_report(
                res.report,
                header=f"Blok {res.index} | kanal {res.primary_channel} | "
                       f"{res.block.t0:.2f}-{res.block.t1:.2f} s",
            )
        self.table.update_indicators(res.indicators)
        self.kinematics.update_state(res.kinematics)
        self._update_block_label(res.index)
        self._update_trend_plot()

    def _update_block_label(self, index: Optional[int]) -> None:
        """İmlecin üzerinde olduğu bloğu yazar.

        Renk, stil sayfası (setStyleSheet) yerine metnin içine gömülür:
        setStyleSheet her çağrıldığında widget'ı yeniden "polish" ettiği için,
        her blokta çağrılması ÖZYİNELEMELİ YENİDEN ÇİZİM (recursive repaint)
        üretip arayüzü kilitliyordu.
        """
        pipe = self.pipeline
        if index is None or pipe is None or not (0 <= index < pipe.n_blocks):
            self.lbl_block.setText("Blok: —")
            return
        block = pipe.blocks[index]
        body = (f"Blok {index + 1}/{pipe.n_blocks} &nbsp;|&nbsp; "
                f"t = {block.t0:.2f} – {block.t1:.2f} s &nbsp;|&nbsp; "
                f"{block.mean_rpm:.0f} d/dk &nbsp;|&nbsp; "
                f"{'kararlı' if block.steady else 'değişken devir'}")
        pending = self._current is None or self._current.index != index
        color = "#f1c40f" if pending else "#c8d0dc"
        prefix = "⧗ " if pending else ""
        self.lbl_block.setText(f"<span style='color:{color};'>{prefix}{body}</span>")

    def _update_trend_plot(self) -> None:
        """Trend eğrisini SKALER özet deposundan çizer (sonuç nesnesi tutulmaz)."""
        store = self.summaries
        if not store:
            return
        gear_keys = store.gear_keys()
        if not gear_keys:
            return
        # trend grafiğinde FM4'ü en yüksek olan (en şüpheli) dişli gösterilir
        best_key, best_val = gear_keys[0], -float("inf")
        for gk in gear_keys:
            col = store.column(f"{gk}.fm4")
            if col is None or col.size == 0:
                continue
            val = float(np.nanmax(col)) if np.any(np.isfinite(col)) else -float("inf")
            if val > best_val:
                best_key, best_val = gk, val

        name = self._gear_name(best_key)
        self.plot_trend.setTitle(f"İndeks Trendi - {name}", color="#dfe6f0", size="10pt")
        x = store.column("block")
        colors = ["#ff6b81", "#4aa3ff", "#5dd6a0", "#ffd166"]
        max_points = self.config.analysis.max_plot_points
        for i, metric in enumerate(self._trend_keys):
            col = store.column(f"{best_key}.{metric}")
            if col is None:
                continue
            xs, ys = _thin(x, col, max_points)
            self.plot_trend.update_series(metric.upper(), ys, colors[i % len(colors)], x=xs)

    def _gear_name(self, key: str) -> str:
        for gear in self.config.gearbox.gears:
            if gear.key == key:
                return gear.name
        return key

    # ------------------------------------------------------------- dışa aktar
    @QtCore.Slot()
    def on_export(self) -> None:
        if not self.summaries:
            self.on_error("Dışa aktarılacak sonuç yok.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Trend CSV kaydet", "trend.csv", "CSV (*.csv)",
            options=self._file_dialog_options(),
        )
        if not path:
            return
        import csv
        keys = self.summaries.columns
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(self.summaries.rows(keys))
        self.statusBar().showMessage(
            f"CSV yazıldı: {path} ({len(self.summaries)} blok)")

    # ------------------------------------------------------------- yardımcı
    @QtCore.Slot(str)
    def on_error(self, message: str) -> None:
        log.error("Arayüz hatası: %s", message)
        self.statusBar().showMessage(f"HATA: {message}")
        detail = ""
        path = installed_log_path()
        if path is not None:
            detail = f"\n\nAyrıntılı kayıt: {path}"
        QtWidgets.QMessageBox.warning(self, "Hata", f"{message}{detail}")

    def _update_actions(self, running: bool = False) -> None:
        has_data = self.source is not None
        ready = has_data and self.profile is not None
        paused = self._paused_at is not None and self.pipeline is not None
        self.btn_run.setEnabled(ready and not running)
        self.btn_run.setText(
            f"Devam Et  (blok {self._paused_at + 1}/{self.pipeline.n_blocks})"
            if paused else "Analizi Başlat"
        )
        self.btn_restart.setEnabled(ready and not running and paused)
        self.btn_restart.setVisible(paused)
        self.btn_stop.setEnabled(running)
        self.btn_data.setEnabled(not running)
        self.btn_rpm.setEnabled(not running)
        self.btn_const_rpm.setEnabled(has_data and not running)
        self.btn_export.setEnabled(bool(self.summaries) and not running)
        for btn in (self.btn_range_all, self.btn_range_view,
                    self.btn_prev, self.btn_next):
            btn.setEnabled(ready)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Kapanışta çalışan iş parçacıklarını düzgünce durdurur.

        Kaynak (memmap) ve piramit YALNIZCA tüm iş parçacıkları gerçekten
        bittikten sonra kapatılır: analiz sürerken eşleme kaldırılırsa okuma
        serbest bırakılmış belleğe düşer ve uygulama erişim ihlaliyle çöker.
        """
        log.info("Kapatma isteği: %d aktif iş", len(self._jobs))
        self._preview_timer.stop()
        for _thread, worker in list(self._jobs):
            stop = getattr(worker, "stop", None)
            if callable(stop):
                stop()
        all_stopped = True
        for thread, _worker in list(self._jobs):
            thread.quit()
            if not thread.wait(5000):
                all_stopped = False
                log.warning("İş parçacığı süresinde durmadı; kaynak açık bırakılıyor")
        if all_stopped:
            if self.envelope is not None:
                self.envelope.close()          # piramit memmap'ini kapatır
                self.envelope = None
                self.lod = None
            if self.source is not None:
                self.source.close()
        super().closeEvent(event)


def _thin(x, y, max_points: int):
    """Trend eğrisini çizim için seyreltir (uzun taramalarda nokta patlaması)."""
    n = int(y.size)
    if n <= max_points or max_points < 2:
        return x[:n], y
    step = int(np.ceil(n / max_points))
    return x[:n:step], y[::step]


def run_app(
    data: Optional[str] = None,
    rpm: Optional[str] = None,
    constant_rpm: Optional[float] = None,
    config: Optional[AppConfig] = None,
    debug: bool = False,
) -> int:
    """Uygulamayı başlatır. Dosyalar verilmişse otomatik yükler."""
    from .diagnostics import install as install_diagnostics

    log_path = install_diagnostics(debug=debug)
    print(f"VibroDiag kayıt dosyası: {log_path}")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("VibroDiag")
    win = MainWindow(config)
    win.statusBar().showMessage(
        f"Hazır. Veri ve devir dosyası yükleyin.  |  Kayıt: {log_path}"
    )

    cfg = win.config
    if data:
        from ..io.ingest import ensure_binary
        from ..io.lod import ensure_lod
        from ..io.sources import open_source
        p = Path(data)
        if p.suffix.lower() in (".csv", ".txt", ".tsv"):
            src = ensure_binary(p, cfg.cache_dir, cfg.acquisition.sample_rate,
                                channel_names=cfg.acquisition.channels)
        else:
            src = open_source(p, cfg.acquisition.sample_rate, cfg.acquisition.channels)
        win.on_lod_ready(ensure_lod(src, cfg.cache_dir))
        win.on_data_loaded(src)
    if rpm:
        win.profile = load_rpm_csv(rpm)
        log.info("Devir dosyası yüklendi: %s", rpm)
    elif constant_rpm and win.source is not None:
        win.profile = constant_rpm_profile(constant_rpm, win.source.duration)
        log.info("Sabit devir: %s d/dk", constant_rpm)
    win._update_range_label()
    win._update_actions()
    win._show_initial_block()

    win.show()
    try:
        code = int(app.exec())
    except Exception:                                       # noqa: BLE001
        log.exception("Uygulama beklenmedik şekilde sonlandı")
        raise
    log.info("Uygulama kapandı (çıkış kodu %s)", code)
    return code
