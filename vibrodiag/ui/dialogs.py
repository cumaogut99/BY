"""Kayıt seçme diyaloğu: veri dosyası + devir kaynağı + kanal tek ekranda."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

from PySide6 import QtCore, QtWidgets

from .workers import RecordingRequest

__all__ = ["RecordingDialog", "file_dialog_options"]

DATA_FILTER = "Titreşim verisi (*.f32 *.bin *.raw *.npy *.csv *.txt);;Tüm dosyalar (*)"
RPM_FILTER = "Devir CSV (*.csv *.txt);;Tüm dosyalar (*)"


def file_dialog_options() -> "QtWidgets.QFileDialog.Option":
    """Dosya diyaloğu seçenekleri.

    Windows'ta YEREL diyalog, kurulu shell uzantılarını (DLP/sınıflandırma
    araçları, antivirüs, bulut senkronizasyonu) doğrudan bu sürece yükler.
    Bu uzantılar Qt'nin boyama döngüsüne müdahale edip uygulamayı iz
    bırakmadan kapatabilir. Qt'nin kendi diyaloğu bu riski ortadan kaldırır.
    Yerel diyalog gerekiyorsa VIBRODIAG_NATIVE_DIALOGS=1 ile geri açılabilir.
    """
    opts = QtWidgets.QFileDialog.Option(0)
    if os.name == "nt" and os.environ.get("VIBRODIAG_NATIVE_DIALOGS") != "1":
        opts |= QtWidgets.QFileDialog.Option.DontUseNativeDialog
    return opts


def _guess_rpm_file(data_path: Path) -> Optional[Path]:
    """Veri dosyasının yanında aynı adlı devir dosyası varsa bulur."""
    stem = data_path.with_suffix("")
    for cand in (Path(f"{stem}.rpm.csv"), Path(f"{data_path}.rpm.csv"),
                 data_path.with_name(f"{stem.name}_rpm.csv")):
        if cand.exists():
            return cand
    return None


class RecordingDialog(QtWidgets.QDialog):
    """Kayıt + devir kaynağı + (isteğe bağlı) ad ve kanal."""

    def __init__(self, title: str, channels: Sequence[str], default_rate: float,
                 locked_channel: Optional[str] = None, ask_name: bool = False,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(560)
        self.channels = tuple(channels)
        self.default_rate = float(default_rate)
        self._usecols = None
        self._sample_rate = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(14)
        head = QtWidgets.QLabel(title)
        head.setObjectName("PageTitle")
        head.setStyleSheet("font-size:18px;")
        lay.addWidget(head)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(12)

        # veri dosyası
        self.ed_data = QtWidgets.QLineEdit()
        self.ed_data.setPlaceholderText("İvmeölçer kaydı (.f32 .bin .npy .csv ...)")
        self.ed_data.textChanged.connect(self._validate)
        b_data = QtWidgets.QPushButton("Gözat…")
        b_data.clicked.connect(self._browse_data)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ed_data, 1)
        row.addWidget(b_data)
        form.addRow("Kayıt", row)

        # devir
        self.rb_file = QtWidgets.QRadioButton("Devir dosyası")
        self.rb_const = QtWidgets.QRadioButton("Sabit devir")
        self.rb_file.setChecked(True)
        self.ed_rpm = QtWidgets.QLineEdit()
        self.ed_rpm.setPlaceholderText("time,rpm kolonlu CSV")
        self.ed_rpm.textChanged.connect(self._validate)
        b_rpm = QtWidgets.QPushButton("Gözat…")
        b_rpm.clicked.connect(self._browse_rpm)
        self.sp_rpm = QtWidgets.QDoubleSpinBox()
        self.sp_rpm.setRange(1.0, 100000.0)
        self.sp_rpm.setDecimals(0)
        self.sp_rpm.setValue(1200.0)
        self.sp_rpm.setSuffix(" d/dk")
        rpm_box = QtWidgets.QGridLayout()
        rpm_box.setHorizontalSpacing(8)
        rpm_box.addWidget(self.rb_file, 0, 0)
        rpm_box.addWidget(self.ed_rpm, 0, 1)
        rpm_box.addWidget(b_rpm, 0, 2)
        rpm_box.addWidget(self.rb_const, 1, 0)
        rpm_box.addWidget(self.sp_rpm, 1, 1)
        self.rb_file.toggled.connect(self._sync_rpm_mode)
        form.addRow("Devir", rpm_box)

        # ad
        self.ed_name = QtWidgets.QLineEdit()
        self.ed_name.setPlaceholderText("örn. Ünite 1042")
        if ask_name:
            form.addRow("Ad", self.ed_name)

        # kanal
        self.cmb_channel = QtWidgets.QComboBox()
        self.cmb_channel.addItem("Otomatik (en darbeli radyal kanal)", None)
        for ch in self.channels:
            self.cmb_channel.addItem(ch, ch)
        ch_row = QtWidgets.QVBoxLayout()
        ch_row.setSpacing(2)
        ch_row.addWidget(self.cmb_channel)
        if locked_channel:
            idx = self.cmb_channel.findData(locked_channel)
            if idx >= 0:
                self.cmb_channel.setCurrentIndex(idx)
            self.cmb_channel.setEnabled(False)
            hint = QtWidgets.QLabel("Referansla aynı kanal kullanılır.")
            hint.setObjectName("Hint")
            ch_row.addWidget(hint)
        form.addRow("Kanal", ch_row)
        lay.addLayout(form)

        self.warning = QtWidgets.QLabel("")
        self.warning.setStyleSheet("color:#ef4444;")
        lay.addWidget(self.warning)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch(1)
        cancel = QtWidgets.QPushButton("Vazgeç")
        cancel.setObjectName("Ghost")
        cancel.clicked.connect(self.reject)
        self.btn_ok = QtWidgets.QPushButton("Analiz Et")
        self.btn_ok.setObjectName("Primary")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_accept)
        btns.addWidget(cancel)
        btns.addWidget(self.btn_ok)
        lay.addLayout(btns)
        self._sync_rpm_mode()

    # --- etkileşim ------------------------------------------------------------
    def _browse_data(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Kayıt seç", "", DATA_FILTER, options=file_dialog_options())
        if path:
            self.set_data_path(path)

    def _browse_rpm(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Devir dosyası seç", "", RPM_FILTER, options=file_dialog_options())
        if path:
            self.ed_rpm.setText(path)
            self.rb_file.setChecked(True)

    def set_data_path(self, path: str) -> None:
        self.ed_data.setText(path)
        if not self.ed_name.text():
            self.ed_name.setText(Path(path).stem)
        if not self.ed_rpm.text():
            guess = _guess_rpm_file(Path(path))
            if guess is not None:
                self.ed_rpm.setText(str(guess))

    def _sync_rpm_mode(self) -> None:
        file_mode = self.rb_file.isChecked()
        self.ed_rpm.setEnabled(file_mode)
        self.sp_rpm.setEnabled(not file_mode)
        self._validate()

    def _validate(self) -> bool:
        data = self.ed_data.text().strip()
        ok = bool(data) and Path(data).exists()
        if self.rb_file.isChecked():
            rpm = self.ed_rpm.text().strip()
            ok = ok and bool(rpm) and Path(rpm).exists()
        self.btn_ok.setEnabled(ok)
        return ok

    def _on_accept(self) -> None:
        if not self._validate():
            self.warning.setText("Kayıt ve devir dosyası mevcut olmalı.")
            return
        path = Path(self.ed_data.text().strip())
        if path.suffix.lower() in (".csv", ".txt", ".tsv"):
            from .import_dialog import ImportDialog
            try:
                dlg = ImportDialog(path, self.channels, self.default_rate, self)
            except Exception as exc:                       # noqa: BLE001
                self.warning.setText(f"Dosya tanınamadı: {exc}")
                return
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            s = dlg.settings()
            self._usecols, self._sample_rate = s.usecols, s.sample_rate
        self.accept()

    def request(self) -> RecordingRequest:
        file_mode = self.rb_file.isChecked()
        return RecordingRequest(
            data_path=self.ed_data.text().strip(),
            rpm_path=self.ed_rpm.text().strip() if file_mode else None,
            constant_rpm=None if file_mode else float(self.sp_rpm.value()),
            name=self.ed_name.text().strip(),
            channel=self.cmb_channel.currentData(),
            usecols=self._usecols,
            sample_rate=self._sample_rate,
        )
