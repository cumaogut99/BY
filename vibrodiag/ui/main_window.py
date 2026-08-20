"""Ana pencere: 4 grafik paneli + teşhis panosu.

Yerleşim:
    +-------------------------------------------------+------------------+
    | 1. Zaman/Açı dalga formu | 2. Order spektrumu    | Sağlık skoru     |
    |--------------------------|-----------------------| İndeks tablosu   |
    | 3. Fast Kurtogram        | 4. Zarf spektrumu     | Çıkarım metni    |
    +-------------------------------------------------+------------------+

Tüm ağır iş arka planda (QThread) yapılır; UI hiçbir zaman bloklanmaz.
Sonuçlar sınırlı bir halka tamponda (ring buffer) tutulur -> uzun kayıtlarda
bellek tüketimi sabit kalır.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import AppConfig
from ..io.sources import SignalSource
from ..io.tacho import RpmProfile, constant_rpm_profile, load_rpm_csv
from ..pipeline import BlockResult, DiagnosticPipeline
from .diagnostics import installed_log_path, log
from .panels import DiagnosisTextBox, HealthPanel, IndicatorTable, KinematicsPanel
from .plots import EnvelopePlot, KurtogramPlot, OrderSpectrumPlot, TimeWaveformPlot, TrendPlot
from .workers import AnalysisWorker, LoaderWorker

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

    MAX_CACHED_RESULTS = 240        # halka tampon: bellek sabit kalır

    def __init__(self, config: Optional[AppConfig] = None):
        super().__init__()
        self.config = config or AppConfig()
        self.source: Optional[SignalSource] = None
        self.profile: Optional[RpmProfile] = None
        self.pipeline: Optional[DiagnosticPipeline] = None
        self.results: Deque[BlockResult] = deque(maxlen=self.MAX_CACHED_RESULTS)
        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[QtCore.QObject] = None
        # Çalışan iş parçacıkları ve işçileri: PYTHON REFERANSI BURADA TUTULUR.
        # moveToThread() sahiplik oluşturmaz; referans tutulmazsa çöp toplayıcı
        # işçiyi thread çalışırken silebilir -> serbest bırakılmış belleğe
        # erişim -> uygulama iz bırakmadan kapanır.
        self._jobs: List[Tuple[QtCore.QThread, QtCore.QObject]] = []
        # Duraklatma durumu: durdurulduğunda sıradaki blok indeksi burada
        # tutulur; "Devam Et" analizi baştan başlatmak yerine buradan sürdürür.
        self._paused_at: Optional[int] = None
        # Çizim kısıtlaması: her blok yeniden çizilirse çizim maliyeti analiz
        # maliyetini aşar (ölçüm: 155 ms çizim / 139 ms analiz). Sonuçların
        # HEPSİ biriktirilir, yalnızca EKRAN tazelemesi sınırlanır.
        self._last_draw_ms = 0.0
        self._draw_interval_ms = 200.0
        self._pending_result: Optional[BlockResult] = None
        self._trend_keys = ("fm4", "fm0", "slf", "na4_star")

        self.setWindowTitle("VibroDiag - Dişli Kutusu Titreşim Teşhisi")
        self.resize(1680, 960)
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
                                    "ilk bloktan yeniden başlar")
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
        bl = QtWidgets.QVBoxLayout(box_ci)
        bl.addWidget(self.table)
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

        # --- blok gezinme ---
        nav = QtWidgets.QWidget()
        nl = QtWidgets.QHBoxLayout(nav)
        nl.setContentsMargins(8, 2, 8, 2)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.on_slider)
        self.lbl_block = QtWidgets.QLabel("Blok: —")
        self.lbl_block.setMinimumWidth(320)
        self.chk_follow = QtWidgets.QCheckBox("Canlı takip")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip(
            "Açık: ekran son analiz edilen bloğu gösterir (saniyede en çok 5 kez "
            "tazelenir; sonuçların tamamı yine de biriktirilir).\n"
            "Kapalı: ekran o anki blokta DONDURULUR, analiz arka planda sürer. "
            "Kaydırıcı ile geçmiş bloklara bakabilirsiniz."
        )
        self.chk_follow.toggled.connect(self.on_follow_toggled)
        nl.addWidget(QtWidgets.QLabel("Blok:"))
        nl.addWidget(self.slider, 1)
        nl.addWidget(self.lbl_block)
        nl.addWidget(self.chk_follow)

        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(splitter, 1)
        cl.addWidget(nav)
        self.setCentralWidget(central)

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
    def on_data_loaded(self, source: SignalSource) -> None:
        self.source = source
        self._paused_at = None          # yeni veri -> sürdürülecek analiz yok
        self.pipeline = None
        self.cmb_channel.blockSignals(True)
        self.cmb_channel.clear()
        self.cmb_channel.addItems(list(source.channel_names))
        self.cmb_channel.blockSignals(False)
        size_gb = source.n_samples * source.n_channels * 4 / 1e9
        self.statusBar().showMessage(
            f"Yüklendi: {source.n_samples:,} örnek/kanal, {source.duration:.1f} s, "
            f"{source.sample_rate:.0f} Hz, ~{size_gb:.2f} GB (bellek eşlemeli)"
        )
        self._update_actions()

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
        self.statusBar().showMessage(
            f"Devir profili: {self.profile.mean_rpm:.0f} d/dk ortalama "
            f"({self.profile.rpm.min():.0f}-{self.profile.rpm.max():.0f}), "
            f"{self.profile.total_revs:.0f} tur"
        )
        self._update_actions()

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
        self.statusBar().showMessage(f"Sabit devir profili: {rpm:.0f} d/dk")
        self._update_actions()

    # ------------------------------------------------------------- analiz
    @QtCore.Slot()
    def on_run(self) -> None:
        """Analizi başlatır; duraklatılmışsa kaldığı yerden sürdürür."""
        if self.source is None or self.profile is None:
            self.on_error("Veri ve devir profili gerekli.")
            return

        resuming = (self.pipeline is not None
                    and self._paused_at is not None
                    and 0 < self._paused_at < self.pipeline.n_blocks)

        if not resuming:
            try:
                self.pipeline = DiagnosticPipeline(
                    self.source, self.profile, self.config,
                    primary_channel=self.cmb_channel.currentText() or None,
                )
            except Exception as exc:                   # noqa: BLE001
                self.on_error(str(exc))
                return
            if self.pipeline.n_blocks == 0:
                self.on_error("Analiz edilecek blok yok: kayıt çok kısa veya "
                              "devir çok düşük.")
                return
            self.results.clear()
            self._paused_at = None
            self.plot_trend.clear_series()
            start = 0
        else:
            start = int(self._paused_at)

        self.slider.setRange(0, max(0, self.pipeline.n_blocks - 1))
        self.progress.setVisible(True)
        self.progress.setRange(0, self.pipeline.n_blocks - start)
        self.progress.setValue(0)
        self._last_draw_ms = 0.0

        worker = AnalysisWorker(self.pipeline, start_index=start)
        worker.result.connect(self.on_result)
        worker.progress.connect(self._on_analysis_progress)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self.on_analysis_finished)
        self._worker = worker
        self._thread = self._start_job(worker)
        self._update_actions(running=True)
        log.info("Analiz %s: blok %d/%d, kanal %s",
                 "sürdürülüyor" if resuming else "başladı",
                 start, self.pipeline.n_blocks, self.pipeline.primary_channel)
        self.statusBar().showMessage(
            (f"Kaldığı yerden sürdürülüyor: blok {start}/{self.pipeline.n_blocks}"
             if resuming else
             f"Analiz başladı: {self.pipeline.n_blocks} blok, "
             f"birincil kanal {self.pipeline.primary_channel}")
        )

    @QtCore.Slot(int, int)
    def _on_analysis_progress(self, done: int, total: int) -> None:
        self.progress.setValue(done)

    @QtCore.Slot()
    def on_restart(self) -> None:
        """Duraklatma durumunu atıp analizi ilk bloktan başlatır."""
        self._paused_at = None
        self.pipeline = None
        self.results.clear()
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
        self.slider.setEnabled(bool(self.results))

        # kısıtlama yüzünden çizilmemiş son bloğu mutlaka göster
        if self._pending_result is not None:
            self._show_result(self._pending_result)
            self._pending_result = None

        last = self.results[-1].index if self.results else -1
        total = self.pipeline.n_blocks if self.pipeline else 0
        if 0 <= last + 1 < total:
            self._paused_at = last + 1
            msg = (f"Duraklatıldı: {last + 1}/{total} blok işlendi. "
                   f"'Devam Et' ile kaldığı yerden sürdürebilirsiniz.")
        else:
            self._paused_at = None
            msg = (f"Analiz tamamlandı: {total} blok. Gösterimde son "
                   f"{len(self.results)} blok tutuluyor.")
        self._update_actions(running=False)
        log.info(msg)
        self.statusBar().showMessage(msg)

    @QtCore.Slot(object)
    def on_result(self, res: BlockResult) -> None:
        """Yeni blok sonucu: her zaman biriktirilir, ekran kısıtlı tazelenir."""
        self.results.append(res)
        if not self.slider.isEnabled():
            self.slider.setEnabled(True)
        if not self.chk_follow.isChecked():
            # ekran donduruldu: sonuç yine de bellekte, kaydırıcıyla görülebilir
            self.statusBar().showMessage(
                f"Analiz sürüyor: blok {res.index + 1}/"
                f"{self.pipeline.n_blocks if self.pipeline else '?'} "
                f"(ekran dondurulmuş durumda)"
            )
            return

        self._pending_result = res
        now = time.monotonic() * 1000.0
        if now - self._last_draw_ms < self._draw_interval_ms:
            return                       # çizimi atla; sonuç kaybolmuyor
        self._last_draw_ms = now
        self.slider.blockSignals(True)
        self.slider.setValue(res.index)
        self.slider.blockSignals(False)
        self._show_result(res)
        self._pending_result = None

    @QtCore.Slot(int)
    def on_slider(self, value: int) -> None:
        """Kullanıcı bloklar arasında gezindi: canlı takip kendiliğinden kapanır."""
        if self.chk_follow.isChecked():
            self.chk_follow.setChecked(False)      # gezinme = donduruldu
        for res in self.results:
            if res.index == value:
                self._show_result(res)
                return
        cached = [r.index for r in self.results]
        if cached:
            self.statusBar().showMessage(
                f"Blok {value} artık bellekte değil (gösterimde {min(cached)}–"
                f"{max(cached)} arası son {self.MAX_CACHED_RESULTS} blok tutulur)."
            )

    @QtCore.Slot(bool)
    def on_follow_toggled(self, checked: bool) -> None:
        if checked and self.results:
            self._last_draw_ms = 0.0
            self._show_result(self.results[-1])
        elif self.results:
            self._update_block_label(self.results[-1] if not self.results
                                     else self._displayed_result())

    @QtCore.Slot(str)
    def on_channel_changed(self, name: str) -> None:
        # birincil kanal analizi baştan gerektirir; duraklatma geçersizleşir
        if self._paused_at is not None and self._worker is None:
            self._paused_at = None
            self.pipeline = None
            self._update_actions()
            self.statusBar().showMessage(
                "Kanal değişti: analiz baştan başlatılmalı.")
        if self.results:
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
        if not self.results:
            return
        idx = self.slider.value()
        for res in self.results:
            if res.index == idx:
                self._show_result(res)
                return
        self._show_result(self.results[-1])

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
                f"Blok {res.index} çizilemedi (ayrıntı log dosyasında). "
                f"Analiz sürüyor."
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
        if res.report is not None:
            extra = (f"Blok {res.index + 1}/{self.pipeline.n_blocks if self.pipeline else '?'}"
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
        self._displayed_index = res.index
        self._update_block_label(res)
        self._update_trend_plot()

    def _displayed_result(self) -> Optional[BlockResult]:
        """Ekranda hâlen gösterilen blok sonucu."""
        idx = getattr(self, "_displayed_index", None)
        if idx is None:
            return self.results[-1] if self.results else None
        for res in self.results:
            if res.index == idx:
                return res
        return self.results[-1] if self.results else None

    def _update_block_label(self, res: Optional[BlockResult]) -> None:
        """Gösterilen bloğun HANGİ ANA ait olduğunu açıkça yazar.

        Renk, stil sayfası (setStyleSheet) yerine metnin içine gömülür:
        setStyleSheet her çağrıldığında widget'ı yeniden "polish" ettiği için,
        her blokta çağrılması ÖZYİNELEMELİ YENİDEN ÇİZİM (recursive repaint)
        üretip arayüzü kilitliyordu.
        """
        if res is None:
            self.lbl_block.setText("Blok: —")
            return
        frozen = self._worker is not None and not self.chk_follow.isChecked()
        total = self.pipeline.n_blocks if self.pipeline else 0
        body = (f"Blok {res.index + 1}/{total} &nbsp;|&nbsp; "
                f"t = {res.block.t0:.2f} – {res.block.t1:.2f} s &nbsp;|&nbsp; "
                f"{res.mean_rpm:.0f} d/dk &nbsp;|&nbsp; "
                f"{'kararlı' if res.block.steady else 'değişken devir'}")
        if frozen:
            self.lbl_block.setText(
                f"<span style='color:#f1c40f;'><b>DONDURULDU</b> ▸ {body}</span>")
        else:
            self.lbl_block.setText(f"<span style='color:#c8d0dc;'>{body}</span>")

    def _update_trend_plot(self) -> None:
        if not self.results:
            return
        colors = ["#ff6b81", "#4aa3ff", "#5dd6a0", "#ffd166"]
        gear_keys = list(self.results[-1].indicators.keys())
        if not gear_keys:
            return
        # trend grafiğinde FM4'ü en yüksek olan (en şüpheli) dişli gösterilir
        key = gear_keys[0]
        for gk in gear_keys:
            vals = [r.indicators[gk].fm4 for r in self.results if gk in r.indicators]
            if vals and max(vals) > max(
                    [r.indicators[key].fm4 for r in self.results if key in r.indicators] or [0]):
                key = gk
        self.plot_trend.setTitle(
            f"İndeks Trendi - {self.results[-1].indicators[key].gear_name}",
            color="#dfe6f0", size="10pt",
        )
        for i, metric in enumerate(self._trend_keys):
            vals = [getattr(r.indicators[key], metric)
                    for r in self.results if key in r.indicators]
            self.plot_trend.update_series(metric.upper(), vals, colors[i % len(colors)])

    # ------------------------------------------------------------- dışa aktar
    @QtCore.Slot()
    def on_export(self) -> None:
        if not self.results:
            self.on_error("Dışa aktarılacak sonuç yok.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Trend CSV kaydet", "trend.csv", "CSV (*.csv)",
            options=self._file_dialog_options(),
        )
        if not path:
            return
        import csv
        rows = [r.indicator_row() for r in self.results]
        keys = sorted({k for r in rows for k in r})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        self.statusBar().showMessage(f"CSV yazıldı: {path} ({len(rows)} blok)")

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
        self.btn_export.setEnabled(bool(self.results) and not running)
        self._update_block_label(self._displayed_result())

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Kapanışta çalışan iş parçacıklarını düzgünce durdurur.

        Kaynak (memmap) YALNIZCA tüm iş parçacıkları gerçekten bittikten sonra
        kapatılır: analiz sürerken eşleme kaldırılırsa okuma serbest bırakılmış
        belleğe düşer ve uygulama erişim ihlaliyle çöker.
        """
        log.info("Kapatma isteği: %d aktif iş", len(self._jobs))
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
        if self.source is not None and all_stopped:
            self.source.close()
        super().closeEvent(event)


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
        from ..io.sources import open_source
        p = Path(data)
        if p.suffix.lower() in (".csv", ".txt", ".tsv"):
            src = ensure_binary(p, cfg.cache_dir, cfg.acquisition.sample_rate,
                                channel_names=cfg.acquisition.channels)
        else:
            src = open_source(p, cfg.acquisition.sample_rate, cfg.acquisition.channels)
        win.on_data_loaded(src)
    if rpm:
        win.profile = load_rpm_csv(rpm)
        log.info("Devir dosyası yüklendi: %s", rpm)
    elif constant_rpm and win.source is not None:
        win.profile = constant_rpm_profile(constant_rpm, win.source.duration)
        log.info("Sabit devir: %s d/dk", constant_rpm)
    win._update_actions()

    win.show()
    try:
        code = int(app.exec())
    except Exception:                                       # noqa: BLE001
        log.exception("Uygulama beklenmedik şekilde sonlandı")
        raise
    log.info("Uygulama kapandı (çıkış kodu %s)", code)
    return code
