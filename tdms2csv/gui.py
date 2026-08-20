"""tdms2csv grafik arayüzü - bağımsız TDMS -> CSV dönüştürücü.

Tasarım notları:
  * Dönüşüm daima arka plan iş parçacığında yapılır; arayüz kilitlenmez.
    İşçi nesnesine KALICI referans tutulur (`_jobs`): `moveToThread()` sahiplik
    oluşturmadığı için referans tutulmazsa çöp toplayıcı işçiyi çalışırken
    siler ve süreç iz bırakmadan kapanır.
  * Windows'ta Qt'nin kendi dosya diyaloğu kullanılır: yerel diyalog, kurulu
    shell uzantılarını (DLP, antivirüs, bulut senkronizasyonu) sürece yükler
    ve bunlar çökmelere yol açabilir.
  * Toplu (batch) çalışma esastır: listeye birden çok dosya eklenir, kanal
    seçimi ADA GÖRE tüm dosyalara uygulanır.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from .core import (
    ConversionOptions,
    TdmsImportError,
    TdmsInfo,
    convert_file,
    safe_inspect,
)

__all__ = ["ConverterWindow", "run"]

QSS = """
QWidget { background:#0e1116; color:#c8d0dc; }
QGroupBox { border:1px solid #2a3140; border-radius:4px; margin-top:9px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; color:#8fa0b8; }
QPushButton { background:#1c2430; border:1px solid #2f3a4a; padding:5px 12px;
              border-radius:3px; }
QPushButton:hover { background:#25303f; }
QPushButton:disabled { color:#5b6675; border-color:#232a34; }
QPushButton#primary { background:#1d4ed8; border-color:#2563eb; color:#ffffff;
                      font-weight:bold; }
QPushButton#primary:hover { background:#2563eb; }
QPushButton#primary:disabled { background:#1c2430; color:#5b6675;
                               border-color:#232a34; }
QTreeWidget, QListWidget, QPlainTextEdit { background:#12151c;
                                           border:1px solid #2a3140; }
QHeaderView::section { background:#1b2029; color:#9aa6b8; border:0; padding:4px; }
QLineEdit, QComboBox, QSpinBox { background:#1c2430; border:1px solid #2f3a4a;
                                 padding:3px; }
QProgressBar { border:1px solid #2a3140; text-align:center; }
QProgressBar::chunk { background:#2563eb; }
"""


class ConversionWorker(QtCore.QObject):
    """Dosyaları sırayla dönüştüren arka plan işçisi."""

    progress = QtCore.Signal(float, str)
    file_done = QtCore.Signal(object)          # List[ConversionResult]
    message = QtCore.Signal(str)
    finished = QtCore.Signal(int, int)         # (başarılı, başarısız)

    def __init__(self, jobs: Sequence[Tuple[Path, Path]],
                 options: ConversionOptions,
                 excluded_groups: Set[str],
                 excluded_channels: Set[str]):
        super().__init__()
        self._jobs = list(jobs)
        self._options = options
        self._excluded_groups = set(excluded_groups)
        self._excluded_channels = set(excluded_channels)
        self._stop = False

    @QtCore.Slot()
    def stop(self) -> None:
        self._stop = True

    @QtCore.Slot()
    def run(self) -> None:
        done = failed = 0
        total = len(self._jobs)
        for i, (src, out) in enumerate(self._jobs):
            if self._stop:
                self.message.emit("Kullanıcı tarafından durduruldu.")
                break
            self.message.emit(f"► {src.name}")
            try:
                info = safe_inspect(src)
                if not info.ok:
                    raise ValueError(info.error)
                groups = [g for g in info.groups if g not in self._excluded_groups]
                channels = [c.name for c in info.channels
                            if c.numeric
                            and c.group in groups
                            and c.name not in self._excluded_channels]
                if not channels:
                    raise ValueError("seçili kanal yok")

                def _cb(frac: float, msg: str, _i=i) -> None:
                    if msg.startswith("UYARI"):
                        self.message.emit("   " + msg)
                    self.progress.emit((_i + frac) / total, msg)

                results = convert_file(src, out, self._options,
                                       groups=groups, channels=channels,
                                       progress=_cb)
                self.file_done.emit(results)
                for r in results:
                    self.message.emit(
                        f"   ✓ {r.target.name}  ({r.rows:,} satır, "
                        f"{r.channels} kanal, {r.bytes_written / 1e6:.1f} MB)")
                done += 1
            except Exception as exc:                  # noqa: BLE001
                failed += 1
                self.message.emit(f"   ✗ HATA: {type(exc).__name__}: {exc}")
            self.progress.emit((i + 1) / total, "")
        self.finished.emit(done, failed)


class ConverterWindow(QtWidgets.QMainWindow):
    """TDMS -> CSV dönüştürücü ana penceresi."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TDMS → CSV Dönüştürücü")
        self.resize(1080, 720)
        self.setStyleSheet(QSS)

        self._infos: Dict[Path, TdmsInfo] = {}
        self._jobs: List[Tuple[QtCore.QThread, QtCore.QObject]] = []
        self._worker: Optional[ConversionWorker] = None

        self._build_ui()
        self._update_actions()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- dosya listesi ---
        files_box = QtWidgets.QGroupBox("1. TDMS dosyaları")
        fl = QtWidgets.QVBoxLayout(files_box)
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QPushButton("Dosya Ekle…")
        self.btn_add.clicked.connect(self.on_add_files)
        self.btn_add_dir = QtWidgets.QPushButton("Klasör Ekle…")
        self.btn_add_dir.clicked.connect(self.on_add_folder)
        self.btn_remove = QtWidgets.QPushButton("Seçileni Çıkar")
        self.btn_remove.clicked.connect(self.on_remove_selected)
        self.btn_clear = QtWidgets.QPushButton("Listeyi Temizle")
        self.btn_clear.clicked.connect(self.on_clear)
        for b in (self.btn_add, self.btn_add_dir, self.btn_remove, self.btn_clear):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        fl.addLayout(btn_row)

        self.file_list = QtWidgets.QTreeWidget()
        self.file_list.setHeaderLabels(["Dosya", "Boyut", "Grup", "Kanal", "Süre"])
        self.file_list.setRootIsDecorated(False)
        self.file_list.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        self.file_list.currentItemChanged.connect(self.on_file_selected)
        self.file_list.setMaximumHeight(170)
        hdr = self.file_list.header()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for i in range(1, 5):
            hdr.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        fl.addWidget(self.file_list)
        root.addWidget(files_box)

        # --- içerik ağacı + ayarlar ---
        middle = QtWidgets.QHBoxLayout()

        content_box = QtWidgets.QGroupBox("2. Dönüştürülecek kanallar")
        cl = QtWidgets.QVBoxLayout(content_box)
        hint = QtWidgets.QLabel(
            "İşareti kaldırılan grup/kanal adları <b>tüm dosyalarda</b> hariç tutulur."
        )
        hint.setStyleSheet("color:#8fa0b8;")
        hint.setWordWrap(True)
        cl.addWidget(hint)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Grup / Kanal", "Örnek", "Fs [Hz]", "Birim"])
        self.tree.itemChanged.connect(self.on_tree_item_changed)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for i in range(1, 4):
            hdr.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        cl.addWidget(self.tree)
        middle.addWidget(content_box, 3)

        opt_box = QtWidgets.QGroupBox("3. CSV ayarları")
        form = QtWidgets.QFormLayout(opt_box)
        self.chk_time = QtWidgets.QCheckBox("Zaman sütunu ekle")
        self.chk_time.setChecked(True)
        self.chk_time.setToolTip(
            "Kanal özelliklerindeki wf_increment'ten türetilir; "
            "örnekleme frekansı CSV'den geri okunabilir."
        )
        form.addRow(self.chk_time)

        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItems(["Standart  (,  ve  .)",
                                  "Türkçe Excel  (;  ve  ,)",
                                  "Sekme  (TAB  ve  .)",
                                  "Özel"])
        self.cmb_preset.currentIndexChanged.connect(self.on_preset_changed)
        form.addRow("Biçim:", self.cmb_preset)

        self.edit_delim = QtWidgets.QLineEdit(",")
        self.edit_delim.setMaxLength(3)
        self.edit_delim.textEdited.connect(lambda _: self.cmb_preset.setCurrentIndex(3))
        form.addRow("Sütun ayırıcı:", self.edit_delim)

        self.cmb_decimal = QtWidgets.QComboBox()
        self.cmb_decimal.addItems([".", ","])
        self.cmb_decimal.currentIndexChanged.connect(
            lambda _: self.cmb_preset.setCurrentIndex(3))
        form.addRow("Ondalık ayırıcı:", self.cmb_decimal)

        self.edit_fmt = QtWidgets.QLineEdit("%.6g")
        self.edit_fmt.setToolTip("Sayı biçimi. %.6g ≈ 6 anlamlı basamak, "
                                 "%.4f ≈ 4 ondalık.")
        form.addRow("Sayı biçimi:", self.edit_fmt)

        self.spin_decimate = QtWidgets.QSpinBox()
        self.spin_decimate.setRange(1, 1_000_000)
        self.spin_decimate.setToolTip("1 = tüm örnekler. 100 = her 100. örnek "
                                      "(hızlı önizleme).")
        form.addRow("Seyreltme (her N):", self.spin_decimate)

        self.spin_maxrows = QtWidgets.QSpinBox()
        self.spin_maxrows.setRange(0, 2_000_000_000)
        self.spin_maxrows.setSpecialValueText("sınırsız")
        form.addRow("En fazla satır:", self.spin_maxrows)
        middle.addWidget(opt_box, 2)
        root.addLayout(middle, 1)

        # --- çıktı ---
        out_box = QtWidgets.QGroupBox("4. Çıktı klasörü")
        ol = QtWidgets.QHBoxLayout(out_box)
        self.edit_out = QtWidgets.QLineEdit()
        self.edit_out.setPlaceholderText(
            "Boş bırakılırsa CSV dosyaları kaynak TDMS'in yanına yazılır")
        btn_browse = QtWidgets.QPushButton("Gözat…")
        btn_browse.clicked.connect(self.on_browse_out)
        ol.addWidget(self.edit_out, 1)
        ol.addWidget(btn_browse)
        root.addWidget(out_box)

        # --- eylem + ilerleme ---
        action = QtWidgets.QHBoxLayout()
        self.btn_convert = QtWidgets.QPushButton("Dönüştür")
        self.btn_convert.setObjectName("primary")
        self.btn_convert.clicked.connect(self.on_convert)
        self.btn_stop = QtWidgets.QPushButton("Durdur")
        self.btn_stop.clicked.connect(self.on_stop)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        action.addWidget(self.btn_convert)
        action.addWidget(self.btn_stop)
        action.addWidget(self.progress, 1)
        root.addLayout(action)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setStyleSheet(
            "font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size:11px;")
        self.log.setMinimumHeight(150)
        root.addWidget(self.log)

        self.setCentralWidget(central)
        self.statusBar().showMessage("TDMS dosyası ekleyerek başlayın.")

    # ------------------------------------------------------------ yardımcı
    def _file_dialog_options(self) -> "QtWidgets.QFileDialog.Option":
        """Windows'ta yerel diyalog kapalı: shell uzantıları sürece yüklenmesin."""
        opts = QtWidgets.QFileDialog.Option(0)
        if os.name == "nt" and os.environ.get("TDMS2CSV_NATIVE_DIALOGS") != "1":
            opts |= QtWidgets.QFileDialog.Option.DontUseNativeDialog
        return opts

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())

    def _start_job(self, worker: QtCore.QObject) -> QtCore.QThread:
        """İşçiyi kendi iş parçacığında başlatır ve yaşam süresini garantiler."""
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        self._jobs.append((thread, worker))
        # closure/lambda DEĞİL: PySide6'da QObject olmayan bir çağrılabilire
        # bağlanan sinyal doğrudan bağlanır ve slot işçi iş parçacığında
        # çalışır; arayüz nesnelerine oradan dokunmak süreci düşürür.
        thread.finished.connect(self._on_job_finished)
        thread.start()
        return thread

    @QtCore.Slot()
    def _on_job_finished(self) -> None:
        thread = self.sender()
        self._jobs = [(t, w) for (t, w) in self._jobs if t is not thread]

    # --------------------------------------------------------- dosya ekleme
    @QtCore.Slot()
    def on_add_files(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "TDMS dosyaları seç", "", "TDMS (*.tdms);;Tüm dosyalar (*)",
            options=self._file_dialog_options(),
        )
        self._add_paths([Path(p) for p in paths])

    @QtCore.Slot()
    def on_add_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "TDMS klasörü seç", "", options=self._file_dialog_options()
        )
        if folder:
            found = sorted(Path(folder).glob("*.tdms"))
            if not found:
                self._log(f"Klasörde .tdms dosyası yok: {folder}")
            self._add_paths(found)

    def _add_paths(self, paths: Sequence[Path]) -> None:
        added = 0
        for path in paths:
            if path in self._infos:
                continue
            try:
                info = safe_inspect(path)
            except TdmsImportError as exc:
                QtWidgets.QMessageBox.critical(self, "nptdms bulunamadı", str(exc))
                return
            self._infos[path] = info
            item = QtWidgets.QTreeWidgetItem([
                path.name,
                f"{path.stat().st_size / 1e6:.1f} MB",
                str(len(info.groups)) if info.ok else "-",
                str(len(info.channels)) if info.ok else "-",
                self._duration_text(info),
            ])
            item.setData(0, QtCore.Qt.UserRole, str(path))
            item.setToolTip(0, str(path))
            if not info.ok:
                item.setForeground(0, QtGui.QBrush(QtGui.QColor("#e74c3c")))
                item.setToolTip(0, info.error)
                self._log(f"✗ {path.name}: {info.error}")
            self.file_list.addTopLevelItem(item)
            added += 1
        if added:
            self._log(f"{added} dosya eklendi.")
            if self.file_list.currentItem() is None:
                self.file_list.setCurrentItem(self.file_list.topLevelItem(0))
        self._update_actions()

    @staticmethod
    def _duration_text(info: TdmsInfo) -> str:
        if not info.ok:
            return "-"
        durations = [c.duration for c in info.channels if c.duration]
        return f"{max(durations):.1f} s" if durations else "-"

    @QtCore.Slot()
    def on_remove_selected(self) -> None:
        for item in self.file_list.selectedItems():
            path = Path(item.data(0, QtCore.Qt.UserRole))
            self._infos.pop(path, None)
            idx = self.file_list.indexOfTopLevelItem(item)
            self.file_list.takeTopLevelItem(idx)
        self._update_actions()

    @QtCore.Slot()
    def on_clear(self) -> None:
        self.file_list.clear()
        self.tree.clear()
        self._infos.clear()
        self._update_actions()

    # ------------------------------------------------------------ içerik
    @QtCore.Slot()
    def on_file_selected(self, current=None, _previous=None) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        item = current or self.file_list.currentItem()
        if item is not None:
            info = self._infos.get(Path(item.data(0, QtCore.Qt.UserRole)))
            if info is not None and info.ok:
                for group in info.groups:
                    gi = QtWidgets.QTreeWidgetItem([group, "", "", ""])
                    gi.setFlags(gi.flags() | QtCore.Qt.ItemIsUserCheckable)
                    gi.setCheckState(0, QtCore.Qt.Checked
                                     if group not in self._excluded_groups()
                                     else QtCore.Qt.Unchecked)
                    gi.setData(0, QtCore.Qt.UserRole, ("group", group))
                    for c in info.channels_in(group):
                        ci = QtWidgets.QTreeWidgetItem([
                            c.name, f"{c.length:,}",
                            f"{c.sample_rate:.1f}" if c.sample_rate else "-",
                            c.unit,
                        ])
                        ci.setFlags(ci.flags() | QtCore.Qt.ItemIsUserCheckable)
                        checked = (c.numeric
                                   and c.name not in self._excluded_channels())
                        ci.setCheckState(0, QtCore.Qt.Checked if checked
                                         else QtCore.Qt.Unchecked)
                        ci.setData(0, QtCore.Qt.UserRole, ("channel", c.name))
                        if not c.numeric:
                            ci.setDisabled(True)
                            ci.setToolTip(0, "Sayısal olmayan kanal - dışa aktarılamaz")
                        gi.addChild(ci)
                    self.tree.addTopLevelItem(gi)
                    gi.setExpanded(True)
        self.tree.blockSignals(False)

    def _excluded_groups(self) -> Set[str]:
        return getattr(self, "_excl_groups", set())

    def _excluded_channels(self) -> Set[str]:
        return getattr(self, "_excl_channels", set())

    @QtCore.Slot()
    def on_tree_item_changed(self, item, _column: int = 0) -> None:
        kind, name = item.data(0, QtCore.Qt.UserRole)
        excluded = item.checkState(0) == QtCore.Qt.Unchecked
        target = "_excl_groups" if kind == "group" else "_excl_channels"
        current: Set[str] = set(getattr(self, target, set()))
        current.discard(name)
        if excluded:
            current.add(name)
        setattr(self, target, current)

        if kind == "group":
            self.tree.blockSignals(True)
            for i in range(item.childCount()):
                child = item.child(i)
                if not child.isDisabled():
                    child.setCheckState(0, item.checkState(0))
            self.tree.blockSignals(False)

    # ------------------------------------------------------------- ayarlar
    @QtCore.Slot(int)
    def on_preset_changed(self, index: int) -> None:
        presets = {0: (",", "."), 1: (";", ","), 2: ("\t", ".")}
        if index in presets:
            delim, decimal = presets[index]
            self.edit_delim.blockSignals(True)
            self.cmb_decimal.blockSignals(True)
            self.edit_delim.setText("\\t" if delim == "\t" else delim)
            self.cmb_decimal.setCurrentText(decimal)
            self.edit_delim.blockSignals(False)
            self.cmb_decimal.blockSignals(False)

    @QtCore.Slot()
    def on_browse_out(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Çıktı klasörü seç", self.edit_out.text() or "",
            options=self._file_dialog_options(),
        )
        if folder:
            self.edit_out.setText(folder)

    def _options(self) -> ConversionOptions:
        delim = self.edit_delim.text()
        if delim in ("\\t", "\\\\t"):
            delim = "\t"
        return ConversionOptions(
            include_time=self.chk_time.isChecked(),
            delimiter=delim,
            decimal=self.cmb_decimal.currentText(),
            float_format=self.edit_fmt.text() or "%.6g",
            decimate=self.spin_decimate.value(),
            max_rows=self.spin_maxrows.value() or None,
        )

    # ------------------------------------------------------------ dönüşüm
    @QtCore.Slot()
    def on_convert(self) -> None:
        sources = [Path(self.file_list.topLevelItem(i).data(0, QtCore.Qt.UserRole))
                   for i in range(self.file_list.topLevelItemCount())]
        sources = [p for p in sources if self._infos.get(p) and self._infos[p].ok]
        if not sources:
            QtWidgets.QMessageBox.information(
                self, "Dosya yok", "Dönüştürülecek geçerli TDMS dosyası yok.")
            return
        try:
            options = self._options()
            options.validate()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Ayar hatası", str(exc))
            return

        out_root = Path(self.edit_out.text()) if self.edit_out.text().strip() else None
        jobs = [(p, out_root if out_root else p.parent) for p in sources]

        self.progress.setValue(0)
        self._log(f"\n=== {len(jobs)} dosya dönüştürülüyor "
                  f"(ayırıcı '{options.delimiter}', ondalık '{options.decimal}') ===")

        worker = ConversionWorker(jobs, options,
                                  self._excluded_groups(), self._excluded_channels())
        worker.progress.connect(self._on_progress)
        worker.message.connect(self._log)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self._start_job(worker)
        self._update_actions(running=True)

    @QtCore.Slot(float, str)
    def _on_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        if message:
            self.statusBar().showMessage(message)

    @QtCore.Slot(int, int)
    def _on_finished(self, done: int, failed: int) -> None:
        self.progress.setValue(100)
        self._worker = None
        self._update_actions(running=False)
        summary = f"Tamamlandı: {done} dosya dönüştürüldü"
        if failed:
            summary += f", {failed} başarısız"
        self._log("=== " + summary + " ===")
        self.statusBar().showMessage(summary)

    @QtCore.Slot()
    def on_stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._log("Durdurma istendi; sıradaki dosyalar atlanacak.")

    def _update_actions(self, running: bool = False) -> None:
        has_files = self.file_list.topLevelItemCount() > 0
        self.btn_convert.setEnabled(has_files and not running)
        self.btn_stop.setEnabled(running)
        for b in (self.btn_add, self.btn_add_dir, self.btn_remove, self.btn_clear):
            b.setEnabled(not running)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        for _thread, worker in list(self._jobs):
            stop = getattr(worker, "stop", None)
            if callable(stop):
                stop()
        for thread, _worker in list(self._jobs):
            thread.quit()
            thread.wait(5000)
        super().closeEvent(event)


def run(argv: Optional[Sequence[str]] = None) -> int:
    """Arayüzü başlatır."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        list(argv) if argv else sys.argv)
    app.setApplicationName("TDMS → CSV")
    win = ConverterWindow()
    win.show()
    return int(app.exec())
