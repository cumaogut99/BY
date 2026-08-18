"""Teşhis ve sağlık paneli bileşenleri."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..diagnosis.rules import DiagnosticReport
from ..diagnosis.thresholds import SEVERITY_COLORS, Severity, Thresholds
from ..indicators import GearIndicators

__all__ = ["HealthPanel", "IndicatorTable", "DiagnosisTextBox", "KinematicsPanel"]


def _severity_for(value: float, warn: float, alarm: float) -> int:
    if value >= alarm:
        return Severity.ALARM
    if value >= warn:
        return Severity.WARNING
    if value >= 0.8 * warn:
        return Severity.WATCH
    return Severity.OK


class IndicatorTable(QtWidgets.QTableWidget):
    """Dişli başına sağlık indeksleri; hücreler eşiklere göre renklenir."""

    COLUMNS = ("Dişli", "Z", "FM0", "FM4", "M6A", "M8A", "NA4*", "SLF", "Crest", "RMS")

    def __init__(self, thresholds: Optional[Thresholds] = None, parent=None):
        super().__init__(0, len(self.COLUMNS), parent)
        self.th = thresholds or Thresholds()
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.setAlternatingRowColors(True)
        hdr = self.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for i in range(1, len(self.COLUMNS)):
            hdr.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        self.setMinimumHeight(140)

    def update_indicators(self, indicators: Dict[str, GearIndicators]) -> None:
        th = self.th
        self.setRowCount(len(indicators))
        for row, (key, ci) in enumerate(indicators.items()):
            specs: List[Tuple[str, int]] = [
                (ci.gear_name, Severity.OK),
                (str(ci.teeth), Severity.OK),
                (f"{ci.fm0:.2f}", _severity_for(ci.fm0, th.fm0_abs_warn, th.fm0_abs_alarm)),
                (f"{ci.fm4:.2f}", _severity_for(ci.fm4, th.fm4_warn, th.fm4_alarm)),
                (f"{ci.m6a:.1f}", _severity_for(ci.m6a, th.m6a_warn, th.m6a_alarm)),
                (f"{ci.m8a:.0f}", _severity_for(ci.m8a, th.m8a_warn, th.m8a_alarm)),
                (f"{ci.na4_star:.2f}", _severity_for(ci.na4_star, th.na4_warn, th.na4_alarm)),
                (f"{ci.slf:.3f}", _severity_for(ci.slf, th.slf_warn, th.slf_alarm)),
                (f"{ci.crest_factor:.2f}",
                 _severity_for(ci.crest_factor, th.crest_warn, th.crest_alarm)),
                (f"{ci.rms:.4f}", Severity.OK),
            ]
            for col, (text, sev) in enumerate(specs):
                item = self.item(row, col)
                if item is None:
                    item = QtWidgets.QTableWidgetItem()
                    item.setTextAlignment(
                        QtCore.Qt.AlignLeft if col == 0 else QtCore.Qt.AlignCenter
                    )
                    self.setItem(row, col, item)
                item.setText(text)
                if sev == Severity.OK:
                    item.setBackground(QtGui.QBrush(QtGui.QColor("#1b2029")))
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#c8d0dc")))
                else:
                    color = QtGui.QColor(SEVERITY_COLORS[sev])
                    item.setBackground(QtGui.QBrush(color))
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#101318")))


class HealthPanel(QtWidgets.QWidget):
    """Sağlık skoru + genel durum göstergesi."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(3)

        top = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("DURUM: —")
        f = self.status.font()
        f.setPointSize(13)
        f.setBold(True)
        self.status.setFont(f)
        self.status.setMinimumWidth(170)

        self.score_bar = QtWidgets.QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(100)
        self.score_bar.setFormat("Sağlık skoru: %v / 100")
        self.score_bar.setMinimumWidth(200)
        top.addWidget(self.status)
        top.addWidget(self.score_bar, 1)

        # blok bilgisi kendi satırında -> skor metniyle çakışmaz
        self.info = QtWidgets.QLabel("")
        self.info.setStyleSheet("color:#9aa6b8;")
        self.info.setWordWrap(True)

        layout.addLayout(top)
        layout.addWidget(self.info)

    def update_report(self, report: DiagnosticReport, extra: str = "") -> None:
        color = SEVERITY_COLORS[report.overall_severity]
        self.status.setText(f"DURUM: {report.severity_label}")
        self.status.setStyleSheet(f"color:{color};")
        self.score_bar.setValue(int(round(report.health_score)))
        self.score_bar.setStyleSheet(
            f"QProgressBar::chunk {{background-color:{color};}}"
            f"QProgressBar {{border:1px solid #2a3140; text-align:center; color:#dfe6f0;}}"
        )
        self.info.setText(extra)


class DiagnosisTextBox(QtWidgets.QTextEdit):
    """Çıkarım metni kutusu (renkli, HTML)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setStyleSheet(
            "background:#12151c; color:#c8d0dc; border:1px solid #2a3140;"
            "font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size:11px;"
        )
        self.setMinimumHeight(180)

    def update_report(self, report: DiagnosticReport, header: str = "") -> None:
        parts: List[str] = []
        if header:
            parts.append(f"<div style='color:#8fa0b8;'>{header}</div>")
        color = SEVERITY_COLORS[report.overall_severity]
        parts.append(
            f"<div style='color:{color}; font-weight:bold; font-size:13px;'>"
            f"GENEL DURUM: {report.severity_label} &nbsp;|&nbsp; "
            f"Sağlık skoru: {report.health_score:.0f}/100</div><hr>"
        )
        if not report.findings:
            parts.append(
                "<div style='color:#2ecc71;'>Tüm indeksler eşiklerin altında; "
                "belirgin hasar bulgusu yok.</div>"
            )
        for f in report.findings:
            c = SEVERITY_COLORS[f.severity]
            parts.append(
                f"<div style='margin-top:8px;'>"
                f"<span style='color:{c}; font-weight:bold;'>[{f.severity_label}]</span> "
                f"<b style='color:#e8eef8;'>{f.component}</b><br>"
                f"<span style='color:#dfe6f0;'>{f.title}</span> "
                f"<span style='color:#7f8ea3;'>(güven: {f.confidence * 100:.0f}%)</span>"
                f"<div style='color:#9aa6b8; margin-left:12px;'>Neden: "
                + " &nbsp;|&nbsp; ".join(f.evidence) + "</div>"
                + (f"<div style='color:#7f8ea3; margin-left:12px;'>Öneri: "
                   f"{f.recommendation}</div>" if f.recommendation else "")
                + "</div>"
            )
        for note in report.notes:
            parts.append(f"<div style='color:#7f8ea3; margin-top:8px;'>NOT: {note}</div>")
        self.setHtml("".join(parts))


class KinematicsPanel(QtWidgets.QGroupBox):
    """Anlık kinematik frekanslar."""

    def __init__(self, parent=None):
        super().__init__("Kinematik (anlık devirden hesaplanır)", parent)
        self.label = QtWidgets.QLabel("—")
        self.label.setStyleSheet(
            "color:#c8d0dc; font-family: Consolas, 'DejaVu Sans Mono', monospace;"
            "font-size:11px;"
        )
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.addWidget(self.label)

    def update_state(self, state) -> None:
        rows = [f"RPM (krank)  : {state.rpm:8.1f} d/dk"]
        for sh in state.gearbox.shafts:
            rows.append(
                f"{sh.name:<14s}: {state.shaft_freq[sh.key]:8.2f} Hz "
                f"(order {state.shaft_order[sh.key]:.4f})"
            )
        for m in state.gearbox.meshes:
            rows.append(
                f"{m.key:<14s}: {state.mesh_freq[m.key]:8.2f} Hz "
                f"(order {state.mesh_order[m.key]:.2f})"
            )
        self.label.setText("\n".join(rows))
