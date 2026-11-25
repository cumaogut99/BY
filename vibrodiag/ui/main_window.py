"""Ana pencere: üç sayfa, tek iş akışı.

    ┌────────────┬─────────────────────────────────────────────────────┐
    │ VibroDiag  │  Ünite Testi                                        │
    │            │  [Kayıt Aç ve Analiz Et]                            │
    │ ▸ Test     │  ┌ SAĞLAM / İZLENMELİ / ŞÜPHELİ / ARIZALI ───────┐  │
    │ ▸ Referans │  └───────────────────────────────────────────────┘  │
    │ ▸ Grafikler│  [Z1] [Z2] [Z3]   [S1] [S2] [S3]   bileşen durumu   │
    │            │  Bulgular · Referansa göre en büyük sapmalar        │
    └────────────┴─────────────────────────────────────────────────────┘

* Test      : kaydı aç -> tüm kayıt arka planda analiz edilir -> tek karar.
              Referans varsa karar REFERANSLA KIYASTAN gelir; yoksa mutlak
              eşiklerin kayıt boyu özetinden.
* Referans  : sağlam olduğu bilinen ünitelerin kayıtları. Motor kaynaklı
              titreşim referansta da bulunduğu için kıyasta sadeleşir.
* Grafikler : uzman görünümü (dalga formu, order/zarf spektrumu, kurtogram,
              indeks tablosu) - son test kaydının blokları arasında gezinilir.

Tüm ağır iş QThread'dedir; UI hiçbir zaman bloklanmaz.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import AppConfig
from ..diagnosis.thresholds import Severity, Thresholds
from ..pipeline import BlockResult
from ..reference import ComparisonResult, Reference, compare
from .diagnostics import installed_log_path, log
from .dialogs import RecordingDialog, file_dialog_options
from .panels import (
    Card, ComponentGrid, DeviationTable, FindingsView, IndicatorTable,
    KinematicsPanel, VerdictBanner, page_header, style_table,
)
from .plots import (
    EnvelopePlot, KurtogramPlot, OrderSpectrumPlot, ReferenceSpectrumPlot,
    TimeWaveformPlot, TrendPlot,
)
from .theme import QSS, C, severity_color
from .workers import RecordingOutcome, RecordingRequest, RecordingWorker

__all__ = ["MainWindow", "run_app", "default_reference_path"]


def default_reference_path() -> Path:
    env = os.environ.get("VIBRODIAG_REFERENCE")
    return Path(env) if env else Path.home() / ".vibrodiag" / "referans.json"


def _scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setWidget(widget)
    return area


def _page() -> Tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
    w = QtWidgets.QWidget()
    w.setObjectName("Page")
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(32, 28, 32, 28)
    lay.setSpacing(16)
    return w, lay


class MainWindow(QtWidgets.QMainWindow):
    """Dişli kutusu test uygulaması."""

    MAX_CACHED_RESULTS = 240            # grafik sayfası için halka tampon
    PAGES = ("Test", "Referans", "Grafikler")

    def __init__(self, config: Optional[AppConfig] = None,
                 reference_path: Optional[Path | str] = None):
        super().__init__()
        self.config = config or AppConfig()
        self.reference_path = Path(reference_path) if reference_path else default_reference_path()
        self.reference = self._load_reference()

        self.source = None                       # test kaydının açık kaynağı
        self.test: Optional[RecordingOutcome] = None
        self.comparison: Optional[ComparisonResult] = None
        self.results: Deque[BlockResult] = deque(maxlen=self.MAX_CACHED_RESULTS)
        self._worker: Optional[RecordingWorker] = None        # test analizi
        self._ref_worker: Optional[RecordingWorker] = None    # referans kaydı
        # Çalışan iş parçacıkları ve işçileri: PYTHON REFERANSI BURADA TUTULUR.
        # moveToThread() sahiplik oluşturmaz; referans tutulmazsa çöp toplayıcı
        # işçiyi thread çalışırken silebilir -> uygulama iz bırakmadan kapanır.
        self._jobs: List[Tuple[QtCore.QThread, QtCore.QObject]] = []
        self._displayed_index: Optional[int] = None

        self.setWindowTitle("VibroDiag — Dişli Kutusu Testi")
        self.resize(1440, 900)
        self.setStyleSheet(QSS)
        self._build_ui()
        self._refresh_reference()
        self._update_actions()

    # ================================================================== UI
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self._build_test_page())
        self.stack.addWidget(self._build_reference_page())
        self.stack.addWidget(self._build_details_page())
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Hazır.")
        QtGui.QShortcut(QtGui.QKeySequence.Open, self, activated=self.on_open_test)
        self.go_to(0)

    def _build_sidebar(self) -> QtWidgets.QWidget:
        side = QtWidgets.QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(220)
        lay = QtWidgets.QVBoxLayout(side)
        lay.setContentsMargins(16, 22, 16, 16)
        lay.setSpacing(4)
        title = QtWidgets.QLabel("VibroDiag")
        title.setObjectName("AppTitle")
        sub = QtWidgets.QLabel("Dişli kutusu titreşim testi")
        sub.setObjectName("AppSubtitle")
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addSpacing(22)

        self.nav = QtWidgets.QButtonGroup(self)
        self.nav.setExclusive(True)
        self.nav_buttons: List[QtWidgets.QPushButton] = []
        for i, (name, tip) in enumerate((
                ("Test", "Bir üniteyi test et"),
                ("Referans", "Sağlam ünite kayıtları"),
                ("Grafikler", "Ayrıntılı sinyal grafikleri"))):
            b = QtWidgets.QPushButton(name)
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setCursor(QtCore.Qt.PointingHandCursor)
            self.nav.addButton(b, i)
            self.nav_buttons.append(b)
            lay.addWidget(b)
        self.nav.idClicked.connect(self.go_to)
        lay.addStretch(1)

        self.ref_pill = QtWidgets.QLabel("")
        self.ref_pill.setObjectName("Chip")
        self.ref_pill.setWordWrap(True)
        lay.addWidget(self.ref_pill)
        foot = QtWidgets.QLabel(f"Kayıt: {installed_log_path() or '—'}")
        foot.setObjectName("SidebarFoot")
        foot.setWordWrap(True)
        lay.addSpacing(8)
        lay.addWidget(foot)
        return side

    # --- Test sayfası --------------------------------------------------------
    def _build_test_page(self) -> QtWidgets.QWidget:
        page, lay = _page()
        lay.addWidget(page_header(
            "Ünite Testi",
            "Kaydı açın; tüm kayıt analiz edilir ve sonuç sağlam ünitelerden "
            "oluşturulan referansla karşılaştırılır."))

        # kayıt kartı
        rec = Card()
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(12)
        info = QtWidgets.QVBoxLayout()
        info.setSpacing(2)
        self.lbl_rec_name = QtWidgets.QLabel("Kayıt seçilmedi")
        self.lbl_rec_name.setStyleSheet("font-size:15px; font-weight:600;")
        self.lbl_rec_meta = QtWidgets.QLabel("Ctrl+O ile de açabilirsiniz.")
        self.lbl_rec_meta.setObjectName("Hint")
        info.addWidget(self.lbl_rec_name)
        info.addWidget(self.lbl_rec_meta)
        row.addLayout(info, 1)
        self.btn_add_to_ref = QtWidgets.QPushButton("Referansa Ekle")
        self.btn_add_to_ref.setToolTip("Bu kaydı sağlam ünite olarak referansa ekler")
        self.btn_add_to_ref.clicked.connect(self.on_add_test_to_reference)
        self.btn_cancel = QtWidgets.QPushButton("İptal")
        self.btn_cancel.setObjectName("Ghost")
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.btn_open = QtWidgets.QPushButton("Kayıt Aç ve Analiz Et")
        self.btn_open.setObjectName("Primary")
        self.btn_open.clicked.connect(self.on_open_test)
        row.addWidget(self.btn_add_to_ref)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_open)
        rec.body.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setVisible(False)
        rec.body.addWidget(self.progress)
        lay.addWidget(rec)

        self.banner = VerdictBanner()
        lay.addWidget(self.banner)

        self.components = ComponentGrid(self.config.gearbox)
        lay.addWidget(self.components)

        two = QtWidgets.QHBoxLayout()
        two.setSpacing(16)
        fcard = Card("Bulgular")
        self.findings = FindingsView()
        fcard.body.addWidget(self.findings)
        dcard = Card("Referansa göre en büyük sapmalar")
        self.deviation_hint = QtWidgets.QLabel(
            "Referans tanımlandığında test kaydının hangi özniteliklerde sağlam "
            "ünitelerden ayrıştığı burada listelenir.")
        self.deviation_hint.setObjectName("Hint")
        self.deviation_hint.setWordWrap(True)
        self.deviations = DeviationTable(self.config.gearbox)
        self.deviation_hint.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.deviation_hint.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                                          QtWidgets.QSizePolicy.Expanding)
        dcard.body.addWidget(self.deviation_hint, 1)
        dcard.body.addWidget(self.deviations, 1)
        two.addWidget(fcard, 1)
        two.addWidget(dcard, 1)
        lay.addLayout(two, 1)
        return _scroll(page)

    # --- Referans sayfası ----------------------------------------------------
    def _build_reference_page(self) -> QtWidgets.QWidget:
        page, lay = _page()
        lay.addWidget(page_header(
            "Referans",
            "Sağlam olduğu bilinen ünitelerin aynı düzenekte (aynı motor, sensör "
            "konumu, devir ve yük) alınmış kayıtları. 3-5 kayıt önerilir. Motor "
            "kaynaklı titreşim bu kayıtlarda da bulunduğu için kıyasta sadeleşir."))

        card = Card()
        row = QtWidgets.QHBoxLayout()
        self.lbl_ref_summary = QtWidgets.QLabel("")
        self.lbl_ref_summary.setWordWrap(True)
        row.addWidget(self.lbl_ref_summary, 1)
        self.btn_ref_import = QtWidgets.QPushButton("İçe Aktar…")
        self.btn_ref_import.clicked.connect(self.on_ref_import)
        self.btn_ref_export = QtWidgets.QPushButton("Dışa Aktar…")
        self.btn_ref_export.clicked.connect(self.on_ref_export)
        self.btn_ref_add = QtWidgets.QPushButton("Sağlam Kayıt Ekle…")
        self.btn_ref_add.setObjectName("Primary")
        self.btn_ref_add.clicked.connect(self.on_ref_add)
        row.addWidget(self.btn_ref_import)
        row.addWidget(self.btn_ref_export)
        row.addWidget(self.btn_ref_add)
        card.body.addLayout(row)
        self.ref_progress = QtWidgets.QProgressBar()
        self.ref_progress.setFixedHeight(6)
        self.ref_progress.setVisible(False)
        card.body.addWidget(self.ref_progress)

        cols = ("Kayıt", "Devir", "Blok", "Kanal", "Tutarlılık", "Eklendi")
        self.ref_table = QtWidgets.QTableWidget(0, len(cols))
        style_table(self.ref_table, cols)
        self.ref_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.ref_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.ref_table.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.ref_table.itemSelectionChanged.connect(self._update_actions)
        hdr = self.ref_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch)
        for i in (1, 2, 3, 5):
            hdr.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        self.ref_table.setMinimumHeight(200)
        card.body.addWidget(self.ref_table)

        low = QtWidgets.QHBoxLayout()
        hint = QtWidgets.QLabel(
            "Tutarlılık: her kayıt diğerlerinden kurulan referansla kıyaslanır. "
            "Öne çıkan bir kayıt arızalı ya da farklı koşulda alınmış olabilir.")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        low.addWidget(hint, 1)
        self.btn_ref_remove = QtWidgets.QPushButton("Seçileni Kaldır")
        self.btn_ref_remove.setObjectName("Ghost")
        self.btn_ref_remove.clicked.connect(self.on_ref_remove)
        low.addWidget(self.btn_ref_remove)
        card.body.addLayout(low)
        lay.addWidget(card)

        pcard = Card()
        self.plot_ref = ReferenceSpectrumPlot()
        self.plot_ref.setMinimumHeight(300)
        pcard.body.addWidget(self.plot_ref)
        lay.addWidget(pcard, 1)
        return _scroll(page)

    # --- Grafikler sayfası ---------------------------------------------------
    def _build_details_page(self) -> QtWidgets.QWidget:
        page, lay = _page()
        lay.setSpacing(12)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(page_header(
            "Grafikler", "Son test kaydının blokları. Kaydırıcıyla bloklar arasında gezinin."), 1)
        self.btn_export = QtWidgets.QPushButton("İndeksleri CSV'ye Aktar")
        self.btn_export.clicked.connect(self.on_export)
        head.addWidget(self.btn_export, 0, QtCore.Qt.AlignBottom)
        lay.addLayout(head)

        ctl = QtWidgets.QHBoxLayout()
        ctl.setSpacing(10)
        self.cmb_channel = QtWidgets.QComboBox()
        self.cmb_channel.setToolTip("Order spektrumunun gösterileceği eksen")
        self.cmb_channel.currentTextChanged.connect(self.on_view_changed)
        self.cmb_wave = QtWidgets.QComboBox()
        self.cmb_wave.addItems(["Ham zaman sinyali", "TSA (açı serisi)"])
        self.cmb_wave.currentIndexChanged.connect(self.on_view_changed)
        self.chk_sidebands = QtWidgets.QCheckBox("Yan bant işaretçileri")
        self.chk_sidebands.setChecked(True)
        self.chk_sidebands.toggled.connect(self.on_sidebands_toggled)
        self.chk_log = QtWidgets.QCheckBox("Log ölçek")
        self.chk_log.toggled.connect(self.on_log_toggled)
        for lbl, w in (("Kanal", self.cmb_channel), ("Dalga formu", self.cmb_wave)):
            t = QtWidgets.QLabel(lbl)
            t.setObjectName("Muted")
            ctl.addWidget(t)
            ctl.addWidget(w)
        ctl.addSpacing(8)
        ctl.addWidget(self.chk_sidebands)
        ctl.addWidget(self.chk_log)
        ctl.addStretch(1)
        lay.addLayout(ctl)

        self.plot_wave = TimeWaveformPlot()
        self.plot_order = OrderSpectrumPlot()
        self.plot_kurt = KurtogramPlot()
        self.plot_env = EnvelopePlot()
        self.plot_trend = TrendPlot()
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)
        for i, p in enumerate((self.plot_wave, self.plot_order, self.plot_kurt, self.plot_env)):
            p.setMinimumHeight(240)
            grid.addWidget(p, i // 2, i % 2)
        plots = QtWidgets.QWidget()
        plots.setLayout(grid)

        side = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(10)
        tcard = Card("Dişli indeksleri (gösterilen blok)", margins=12)
        self.table = IndicatorTable(Thresholds())
        self.kinematics = KinematicsPanel()
        tcard.body.addWidget(self.table)
        tcard.body.addWidget(self.kinematics)
        sl.addWidget(tcard)
        self.plot_trend.setMinimumHeight(220)
        sl.addWidget(self.plot_trend, 1)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(plots)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)

        nav = QtWidgets.QHBoxLayout()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.on_slider)
        self.lbl_block = QtWidgets.QLabel("Blok: —")
        self.lbl_block.setObjectName("Muted")
        self.lbl_block.setMinimumWidth(360)
        nav.addWidget(self.slider, 1)
        nav.addWidget(self.lbl_block)
        lay.addLayout(nav)
        return page

    # ============================================================ gezinme
    @QtCore.Slot(int)
    def go_to(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)

    # ===================================================== iş parçacıkları
    def _start_job(self, worker: QtCore.QObject) -> QtCore.QThread:
        """İşçiyi kendi iş parçacığında başlatır ve yaşam süresini garantiler."""
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        self._jobs.append((thread, worker))
        # DİKKAT: closure/lambda yerine gerçek slot. PySide6'da bir sinyal
        # QObject olmayan bir çağrılabilire bağlanırsa bağlantı DOĞRUDAN olur
        # ve slot işçi iş parçacığında çalışır; QObject metodu ise otomatik
        # kuyruklanıp ana iş parçacığında çalışır.
        thread.finished.connect(self._on_job_finished)
        thread.start()
        return thread

    @QtCore.Slot()
    def _on_job_finished(self) -> None:
        thread = self.sender()
        self._jobs = [(t, w) for (t, w) in self._jobs if t is not thread]

    def _file_dialog_options(self) -> "QtWidgets.QFileDialog.Option":
        return file_dialog_options()

    # ============================================================== test
    @QtCore.Slot()
    def on_open_test(self) -> None:
        if self._worker is not None:
            return
        dlg = RecordingDialog(
            "Test kaydı", self.config.acquisition.channels,
            self.config.acquisition.sample_rate,
            locked_channel=self.reference.channel if len(self.reference) else None,
            parent=self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self.start_test(dlg.request())

    def start_test(self, request: RecordingRequest) -> None:
        """Test kaydını arka planda analiz etmeye başlar."""
        if self._worker is not None:
            return
        if len(self.reference) and request.channel is None:
            request.channel = self.reference.channel
        self._release_source()
        self.results.clear()
        self.test = None
        self.comparison = None
        self.plot_trend.clear_series()
        self.banner.set_idle("Analiz ediliyor…", request.display_name)
        self.components.clear()
        self.lbl_rec_name.setText(request.display_name)
        self.lbl_rec_meta.setText(f"{Path(request.data_path).name}  ·  devir: {request.rpm_text}")
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)

        log.info("Test analizi: %s", request)
        worker = RecordingWorker(request, self.config, emit_blocks=True, keep_source=True)
        worker.status.connect(self._on_status)
        worker.progress.connect(self._on_progress)
        worker.result.connect(self.on_result)
        worker.done.connect(self.on_test_done)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self.on_test_finished)
        self._worker = worker
        self._start_job(worker)
        self._update_actions()

    @QtCore.Slot(str)
    def _on_status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    @QtCore.Slot(int, int)
    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    @QtCore.Slot(int, int)
    def _on_ref_progress(self, done: int, total: int) -> None:
        self.ref_progress.setRange(0, total)
        self.ref_progress.setValue(done)

    @QtCore.Slot(object)
    def on_result(self, res: BlockResult) -> None:
        """Blok sonucu: yalnızca biriktirilir (çizim analiz bitince yapılır)."""
        self.results.append(res)

    @QtCore.Slot(object)
    def on_test_done(self, outcome: RecordingOutcome) -> None:
        self.test = outcome
        self.source = outcome.source
        a = outcome.analysis
        fp = a.fingerprint
        meta = (f"{Path(outcome.request.data_path).name}  ·  {outcome.duration:.1f} s  ·  "
                f"{fp.rpm_text}  ·  {a.n_blocks} blok  ·  kanal {a.channel}")
        if not a.completed:
            meta += "  ·  YARIM (iptal edildi)"
        self.lbl_rec_meta.setText(meta)
        self._populate_details()
        self.evaluate()

    @QtCore.Slot()
    def on_test_finished(self) -> None:
        self.progress.setVisible(False)
        self._worker = None
        if self.test is None:
            self.banner.set_idle("Analiz tamamlanamadı", "Ayrıntı için durum çubuğuna bakın.")
        else:
            self.statusBar().showMessage(
                f"Analiz tamamlandı: {self.test.analysis.n_blocks} blok.")
        self._update_actions()

    @QtCore.Slot()
    def on_cancel(self) -> None:
        for w in (self._worker, self._ref_worker):
            if w is not None:
                w.stop()
        self.statusBar().showMessage("İptal ediliyor (işlenen blok tamamlanıyor)…")

    def evaluate(self) -> None:
        """Test kaydının kararını (yeniden) üretir: referans varsa kıyas, yoksa mutlak."""
        if self.test is None:
            return
        a = self.test.analysis
        self.comparison = None
        report = a.absolute
        source_text = ("Referans yok: mutlak eşiklerle değerlendirildi. Motor kaynaklı "
                       "titreşim arıza sanılabilir; Referans sayfasından sağlam kayıt ekleyin.")
        if len(self.reference):
            try:
                self.comparison = compare(a.fingerprint, self.reference, self.config.gearbox)
                report = self.comparison.report
                source_text = (f"{len(self.reference)} sağlam kayıtla karşılaştırıldı  ·  "
                               f"{', '.join(self.comparison.bins_compared)}")
            except ValueError as exc:
                source_text = f"Referansla kıyaslanamadı: {exc} (mutlak eşikler gösteriliyor)"
        self.banner.set_report(report, source_text)
        self.components.update_report(report)
        self.findings.update_report(report)
        has_cmp = self.comparison is not None
        self.deviations.setVisible(has_cmp)
        self.deviation_hint.setVisible(not has_cmp)
        if has_cmp:
            self.deviations.update_deviations(self.comparison.deviations)
        self.plot_ref.set_test(a.fingerprint.spectrum_orders, a.fingerprint.spectrum_amp)
        self._update_actions()

    @QtCore.Slot()
    def on_add_test_to_reference(self) -> None:
        if self.test is None:
            return
        fp = self.test.analysis.fingerprint
        ans = QtWidgets.QMessageBox.question(
            self, "Referansa ekle",
            f"'{fp.name}' kaydı SAĞLAM ünite olarak referansa eklensin mi?\n\n"
            "Yalnızca sağlam olduğu bilinen üniteleri ekleyin; arızalı bir kayıt "
            "referansı bozar ve benzer arızaları gizler.")
        if ans != QtWidgets.QMessageBox.Yes:
            return
        self._add_fingerprint(fp)

    # ========================================================== referans
    def _load_reference(self) -> Reference:
        try:
            if self.reference_path.exists():
                ref = Reference.load(self.reference_path)
                log.info("Referans yüklendi: %s (%d kayıt)", self.reference_path, len(ref))
                return ref
        except Exception:                                   # noqa: BLE001
            log.exception("Referans dosyası okunamadı: %s", self.reference_path)
        return Reference()

    def _save_reference(self) -> None:
        try:
            self.reference.save(self.reference_path)
        except Exception as exc:                            # noqa: BLE001
            self.on_error(f"Referans kaydedilemedi: {exc}")

    def _add_fingerprint(self, fp) -> None:
        try:
            self.reference.add(fp)
        except ValueError as exc:
            self.on_error(str(exc))
            return
        self._save_reference()
        self._refresh_reference()
        self.evaluate()
        self.statusBar().showMessage(f"Referansa eklendi: {fp.name}")

    @QtCore.Slot()
    def on_ref_add(self) -> None:
        if self._ref_worker is not None:
            return
        dlg = RecordingDialog(
            "Sağlam kayıt ekle", self.config.acquisition.channels,
            self.config.acquisition.sample_rate,
            locked_channel=self.reference.channel, ask_name=True, parent=self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        req = dlg.request()
        if req.channel is None and self.reference.channel:
            req.channel = self.reference.channel
        worker = RecordingWorker(req, self.config, emit_blocks=False, keep_source=False)
        worker.status.connect(self._on_status)
        worker.progress.connect(self._on_ref_progress)
        worker.done.connect(self.on_ref_done)
        worker.failed.connect(self.on_error)
        worker.finished.connect(self.on_ref_finished)
        self._ref_worker = worker
        self.ref_progress.setRange(0, 0)
        self.ref_progress.setVisible(True)
        self._start_job(worker)
        self._update_actions()

    @QtCore.Slot(object)
    def on_ref_done(self, outcome: RecordingOutcome) -> None:
        if not outcome.analysis.completed:
            self.statusBar().showMessage("Referans kaydı iptal edildi; eklenmedi.")
            return
        self._add_fingerprint(outcome.analysis.fingerprint)

    @QtCore.Slot()
    def on_ref_finished(self) -> None:
        self.ref_progress.setVisible(False)
        self._ref_worker = None
        self._update_actions()

    @QtCore.Slot()
    def on_ref_remove(self) -> None:
        rows = sorted({i.row() for i in self.ref_table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for r in rows:
            self.reference.remove(r)
        self._save_reference()
        self._refresh_reference()
        self.evaluate()

    @QtCore.Slot()
    def on_ref_export(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Referansı kaydet", "referans.json", "Referans (*.json)",
            options=self._file_dialog_options())
        if path:
            self.reference.save(path)
            self.statusBar().showMessage(f"Referans yazıldı: {path}")

    @QtCore.Slot()
    def on_ref_import(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Referans aç", "", "Referans (*.json);;Tüm dosyalar (*)",
            options=self._file_dialog_options())
        if not path:
            return
        try:
            self.reference = Reference.load(path)
        except Exception as exc:                            # noqa: BLE001
            self.on_error(f"Referans okunamadı: {exc}")
            return
        self._save_reference()
        self._refresh_reference()
        self.evaluate()

    def _refresh_reference(self) -> None:
        ref = self.reference
        n = len(ref)
        checks = ref.self_check(self.config.gearbox) if n else []
        self.ref_table.setRowCount(n)
        for r, fp in enumerate(ref.recordings):
            cells = [fp.name, fp.rpm_text, str(fp.n_blocks), fp.channel, "", fp.created[:10]]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setForeground(QtGui.QBrush(QtGui.QColor(C.text if c == 0 else C.text_dim)))
                self.ref_table.setItem(r, c, item)
            if r < len(checks):
                _, level, text = checks[r]
                label = Severity.name(level) if n >= 2 else "—"
                item = self.ref_table.item(r, 4)
                item.setText(f"{label}  ·  {text}" if n >= 2 else text)
                item.setForeground(QtGui.QBrush(QtGui.QColor(
                    severity_color(level) if n >= 2 else C.muted)))

        if n == 0:
            summary = ("<b>Referans tanımlı değil.</b><br><span style='color:%s;'>Testler "
                       "mutlak eşiklerle değerlendirilir; motor kaynaklı titreşim arıza "
                       "sanılabilir.</span>" % C.muted)
            pill = "Referans yok"
        else:
            advice = ("" if n >= 3 else
                      f"<br><span style='color:{severity_color(Severity.WATCH)};'>"
                      f"En az 3 kayıt önerilir (şu an {n}).</span>")
            summary = (f"<b>{n} sağlam kayıt</b> &nbsp;·&nbsp; kanal {ref.channel} "
                       f"&nbsp;·&nbsp; devir aralıkları: {ref.bins_text()}{advice}")
            pill = f"Referans: {n} kayıt · {ref.channel}"
        self.lbl_ref_summary.setText(summary)
        self.ref_pill.setText(pill)
        self.plot_ref.set_reference(ref.spectrum_orders, ref.spectrum_mean,
                                    ref.spectrum_lo, ref.spectrum_hi)
        self._update_actions()

    # ======================================================== grafikler
    def _populate_details(self) -> None:
        if not self.results:
            self.slider.setEnabled(False)
            return
        first = self.results[0]
        self.cmb_channel.blockSignals(True)
        current = self.cmb_channel.currentText()
        self.cmb_channel.clear()
        self.cmb_channel.addItems(list(first.order_spectra.keys()))
        idx = self.cmb_channel.findText(current or first.primary_channel)
        self.cmb_channel.setCurrentIndex(max(idx, 0))
        self.cmb_channel.blockSignals(False)
        lo, hi = self.results[0].index, self.results[-1].index
        self.slider.blockSignals(True)
        self.slider.setRange(lo, hi)
        self.slider.setValue(hi)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self._show_result(self.results[-1])

    def _result_at(self, index: int) -> Optional[BlockResult]:
        for res in self.results:
            if res.index == index:
                return res
        return None

    @QtCore.Slot(int)
    def on_slider(self, value: int) -> None:
        res = self._result_at(value)
        if res is not None:
            self._show_result(res)

    @QtCore.Slot()
    def on_view_changed(self, *_args) -> None:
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
        res = self._result_at(self.slider.value()) or self.results[-1]
        self._show_result(res)

    def _show_result(self, res: BlockResult) -> None:
        """Sonucu grafiklere basar.

        PySide6, C++ tarafından çağrılan Python kodunda yakalanmayan bir
        istisnada süreci sonlandırır; bu yüzden gösterim hataları yutulur,
        log'a yazılır ve durum çubuğundan bildirilir - uygulama ayakta kalır.
        """
        try:
            self._show_result_unsafe(res)
        except Exception:                                   # noqa: BLE001
            log.exception("Blok %s gösterilemedi", res.index)
            self.statusBar().showMessage(
                f"Blok {res.index} çizilemedi (ayrıntı log dosyasında).")

    def _show_result_unsafe(self, res: BlockResult) -> None:
        ch = self.cmb_channel.currentText() or res.primary_channel
        if self.cmb_wave.currentIndex() == 0:
            self.plot_wave.set_mode("time")
            self.plot_wave.update_data(res.time_x, res.time_y)
        else:
            self.plot_wave.set_mode("angle")
            self.plot_wave.update_data(res.angle_x, res.angle_y)

        sp = res.order_spectra.get(ch) or next(iter(res.order_spectra.values()), None)
        gb = self.config.gearbox
        if sp is not None:
            focus = gb.max_order * self.config.analysis.mesh_harmonics * 1.15
            self.plot_order.update_data(sp.orders, sp.amplitude, res.markers,
                                        focus_order=focus)
        self.plot_kurt.update_data(res.kurtogram)
        shaft_orders = {sh.key: (sh.ratio, sh.name) for sh in gb.shafts}
        self.plot_env.update_data(res.envelope, shaft_orders)
        self.table.update_indicators(res.indicators)
        self.kinematics.update_state(res.kinematics)
        self._displayed_index = res.index
        self.lbl_block.setText(
            f"Blok {res.index + 1}  ·  t = {res.block.t0:.2f} – {res.block.t1:.2f} s  ·  "
            f"{res.mean_rpm:.0f} d/dk  ·  "
            f"{'kararlı devir' if res.block.steady else 'değişken devir'}")
        self._update_trend_plot()

    def _update_trend_plot(self) -> None:
        if not self.results:
            return
        last = self.results[-1].indicators
        if not last:
            return
        # en şüpheli (FM4'ü en yüksek) dişlinin trendi gösterilir
        def peak(gk: str) -> float:
            return max((r.indicators[gk].fm4 for r in self.results if gk in r.indicators),
                       default=0.0)
        key = max(last.keys(), key=peak)
        self.plot_trend.setTitle(f"İndeks Trendi · {last[key].gear_name}",
                                 color=C.text, size="10pt")
        colors = ["#ef4444", "#5b8cff", "#22c55e", "#eab308"]
        for i, metric in enumerate(("fm4", "fm0", "slf", "na4_star")):
            vals = [getattr(r.indicators[key], metric) for r in self.results
                    if key in r.indicators]
            self.plot_trend.update_series(metric.upper(), vals, colors[i])

    @QtCore.Slot()
    def on_export(self) -> None:
        if not self.results:
            self.on_error("Dışa aktarılacak sonuç yok.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "İndeks CSV kaydet", "indeksler.csv", "CSV (*.csv)",
            options=self._file_dialog_options())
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

    # ========================================================== yardımcı
    @QtCore.Slot(str)
    def on_error(self, message: str) -> None:
        log.error("Arayüz hatası: %s", message)
        self.statusBar().showMessage(f"HATA: {message}")
        path = installed_log_path()
        detail = f"\n\nAyrıntılı kayıt: {path}" if path is not None else ""
        QtWidgets.QMessageBox.warning(self, "Hata", f"{message}{detail}")

    def _update_actions(self) -> None:
        busy = self._worker is not None
        ref_busy = self._ref_worker is not None
        self.btn_open.setEnabled(not busy)
        self.btn_cancel.setVisible(busy or ref_busy)
        self.btn_add_to_ref.setVisible(self.test is not None and not busy)
        self.btn_ref_add.setEnabled(not ref_busy)
        self.btn_ref_remove.setEnabled(bool(self.ref_table.selectedIndexes()) and not ref_busy)
        self.btn_ref_export.setEnabled(len(self.reference) > 0)
        self.btn_export.setEnabled(bool(self.results) and not busy)

    def _release_source(self) -> None:
        """Önceki test kaydının bellek eşlemesini kapatır (iş yokken)."""
        if self.source is not None and not self._jobs:
            try:
                self.source.close()
            except Exception:                               # noqa: BLE001
                log.exception("Kaynak kapatılamadı")
        self.source = None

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
    reference: Optional[str] = None,
) -> int:
    """Uygulamayı başlatır. Kayıt verilmişse doğrudan analiz eder."""
    from .diagnostics import install as install_diagnostics

    log_path = install_diagnostics(debug=debug)
    print(f"VibroDiag kayıt dosyası: {log_path}")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("VibroDiag")
    win = MainWindow(config, reference_path=reference)
    win.show()
    if data:
        if not rpm and not constant_rpm:
            win.on_error("Kayıt için --rpm veya --constant-rpm verilmeli.")
        else:
            win.start_test(RecordingRequest(data_path=data, rpm_path=rpm,
                                            constant_rpm=constant_rpm))
    try:
        code = int(app.exec())
    except Exception:                                       # noqa: BLE001
        log.exception("Uygulama beklenmedik şekilde sonlandı")
        raise
    log.info("Uygulama kapandı (çıkış kodu %s)", code)
    return code
