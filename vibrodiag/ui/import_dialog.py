"""CSV / metin dosyası içe aktarma diyaloğu.

Gerçek ölçüm dosyalarının kolon düzeni değişkendir (zaman damgası, sıra
numarası, fazladan kanallar...). Bu diyalog dosyayı önce tanır, tahmin
ettiği eşlemeyi gösterir ve kullanıcıya düzeltme imkânı verir. Dönüşüm
ancak onaylandıktan sonra (arka planda, akışla) başlar.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from PySide6 import QtWidgets

from ..io.ingest import TextFormat, sniff_text_file

__all__ = ["ImportDialog", "ImportSettings"]


class ImportSettings:
    """Diyalogdan çıkan içe aktarma ayarları."""

    def __init__(self, usecols: Sequence[int], sample_rate: float,
                 channel_names: Sequence[str]):
        self.usecols = list(usecols)
        self.sample_rate = float(sample_rate)
        self.channel_names = tuple(channel_names)


class ImportDialog(QtWidgets.QDialog):
    """Kolon eşleme ve örnekleme frekansı onayı."""

    def __init__(self, path: Path, channel_names: Sequence[str],
                 default_sample_rate: float, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.channel_names = tuple(channel_names)
        self.setWindowTitle(f"İçe Aktar - {self.path.name}")
        self.setMinimumWidth(560)

        self.fmt: TextFormat = sniff_text_file(self.path)
        layout = QtWidgets.QVBoxLayout(self)

        info = QtWidgets.QLabel(
            f"<b>{self.path.name}</b><br>"
            f"<span style='color:#8c95a5;'>Tespit edilen: {self.fmt.describe()}</span>"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # --- kolon eşleme ---
        box = QtWidgets.QGroupBox("Kanal - kolon eşlemesi")
        form = QtWidgets.QFormLayout(box)
        self.combos: List[QtWidgets.QComboBox] = []
        guess = self.fmt.data_columns
        for i, name in enumerate(self.channel_names):
            cmb = QtWidgets.QComboBox()
            for c in range(self.fmt.n_cols):
                cmb.addItem(self.fmt.column_label(c), userData=c)
            if i < len(guess):
                cmb.setCurrentIndex(guess[i])
            form.addRow(f"{name} ekseni:", cmb)
            self.combos.append(cmb)
        layout.addWidget(box)

        # --- örnekleme frekansı ---
        rate_box = QtWidgets.QGroupBox("Örnekleme frekansı")
        rl = QtWidgets.QHBoxLayout(rate_box)
        self.spin_rate = QtWidgets.QDoubleSpinBox()
        self.spin_rate.setRange(1.0, 1e7)
        self.spin_rate.setDecimals(2)
        self.spin_rate.setSuffix(" Hz")
        self.spin_rate.setValue(self.fmt.sample_rate or float(default_sample_rate))
        rl.addWidget(self.spin_rate)
        if self.fmt.sample_rate:
            note = QtWidgets.QLabel(
                f"Zaman kolonundan hesaplandı: {self.fmt.sample_rate:.2f} Hz"
            )
            if abs(self.fmt.sample_rate - default_sample_rate) / max(default_sample_rate, 1) > 0.02:
                note.setText(note.text() + f"  (ayarlanan: {default_sample_rate:.0f} Hz)")
                note.setStyleSheet("color:#f97316;")
            else:
                note.setStyleSheet("color:#22c55e;")
            rl.addWidget(note, 1)
        layout.addWidget(rate_box)

        # --- önizleme ---
        if self.fmt.preview is not None and self.fmt.preview.size:
            table = QtWidgets.QTableWidget(min(5, self.fmt.preview.shape[0]),
                                           self.fmt.n_cols)
            table.setHorizontalHeaderLabels(
                [self.fmt.column_label(c).split(": ", 1)[-1]
                 for c in range(self.fmt.n_cols)]
            )
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            table.setMaximumHeight(160)
            for r in range(table.rowCount()):
                for c in range(self.fmt.n_cols):
                    table.setItem(r, c, QtWidgets.QTableWidgetItem(
                        f"{self.fmt.preview[r, c]:.5g}"))
            layout.addWidget(QtWidgets.QLabel("İlk satırlar:"))
            layout.addWidget(table)

        self.warning = QtWidgets.QLabel("")
        self.warning.setStyleSheet("color:#ef4444;")
        layout.addWidget(self.warning)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._buttons = buttons

    def _on_accept(self) -> None:
        cols = [c.currentData() for c in self.combos]
        if len(set(cols)) != len(cols):
            self.warning.setText("Aynı kolon birden fazla kanala atanamaz.")
            return
        self.accept()

    def settings(self) -> ImportSettings:
        return ImportSettings(
            usecols=[c.currentData() for c in self.combos],
            sample_rate=self.spin_rate.value(),
            channel_names=self.channel_names,
        )
