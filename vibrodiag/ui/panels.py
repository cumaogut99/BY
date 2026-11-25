"""Arayüz bileşenleri: karar bandı, bileşen kartları, bulgular, tablolar."""

from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from ..config import GearboxConfig
from ..diagnosis.rules import DiagnosticReport, Finding
from ..diagnosis.thresholds import Severity, Thresholds
from ..indicators import GearIndicators
from .theme import VERDICT_TEXT, C, severity_color, soft

__all__ = [
    "Card", "VerdictBanner", "ComponentGrid", "FindingsView",
    "DeviationTable", "IndicatorTable", "style_table", "KinematicsPanel", "page_header",
]


def page_header(title: str, subtitle: str) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    t = QtWidgets.QLabel(title)
    t.setObjectName("PageTitle")
    s = QtWidgets.QLabel(subtitle)
    s.setObjectName("PageSubtitle")
    s.setWordWrap(True)
    lay.addWidget(t)
    lay.addWidget(s)
    return w


class Card(QtWidgets.QFrame):
    """Yuvarlatılmış kenarlı içerik kartı (isteğe bağlı başlıkla)."""

    def __init__(self, title: str = "", parent=None, margins: int = 16):
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QtWidgets.QVBoxLayout(self)
        self.body.setContentsMargins(margins, margins - 2, margins, margins)
        self.body.setSpacing(10)
        if title:
            lbl = QtWidgets.QLabel(title)
            lbl.setObjectName("SectionTitle")
            self.body.addWidget(lbl)


# --------------------------------------------------------------------------
# Karar bandı
# --------------------------------------------------------------------------


class VerdictBanner(QtWidgets.QFrame):
    """Testin tek bakışta okunan sonucu: SAĞLAM / İZLENMELİ / ŞÜPHELİ / ARIZALI."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(18)

        self.dot = QtWidgets.QLabel()
        self.dot.setFixedSize(14, 14)

        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        self.title = QtWidgets.QLabel("Henüz test yok")
        self.subtitle = QtWidgets.QLabel("Bir kayıt açıp analiz edin.")
        self.subtitle.setObjectName("Muted")
        self.subtitle.setWordWrap(True)
        self.source = QtWidgets.QLabel("")
        self.source.setObjectName("Hint")
        self.source.setWordWrap(True)
        texts.addWidget(self.title)
        texts.addWidget(self.subtitle)
        texts.addWidget(self.source)

        score_box = QtWidgets.QVBoxLayout()
        score_box.setSpacing(0)
        self.score = QtWidgets.QLabel("—")
        self.score.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        cap = QtWidgets.QLabel("sağlık skoru")
        cap.setObjectName("Hint")
        cap.setAlignment(QtCore.Qt.AlignRight)
        score_box.addWidget(self.score)
        score_box.addWidget(cap)

        lay.addWidget(self.dot, 0, QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        lay.addLayout(texts, 1)
        lay.addLayout(score_box)
        self.set_idle()

    def _paint(self, color: str) -> None:
        self.dot.setStyleSheet(f"background:{color}; border-radius:7px;")
        self.setStyleSheet(
            f"#Card {{ background:{soft(color, 0.10)}; border:1px solid {soft(color, 0.45)};"
            f" border-radius:12px; }}")
        self.title.setStyleSheet(f"color:{color}; font-size:26px; font-weight:800;")

    def set_idle(self, text: str = "Henüz test yok",
                 sub: str = "Bir kayıt açıp analiz edin.") -> None:
        self._paint(C.muted)
        self.title.setText(text)
        self.subtitle.setText(sub)
        self.source.setText("")
        self.score.setText("—")
        self.score.setStyleSheet(f"color:{C.muted}; font-size:30px; font-weight:700;")

    def set_report(self, report: DiagnosticReport, source_text: str) -> None:
        color = severity_color(report.overall_severity)
        word, sub = VERDICT_TEXT[report.overall_severity]
        self._paint(color)
        self.title.setText(word)
        self.subtitle.setText(sub)
        self.source.setText(source_text)
        self.score.setText(f"{report.health_score:.0f}")
        self.score.setStyleSheet(f"color:{color}; font-size:30px; font-weight:700;")

    def verdict(self) -> str:
        return self.title.text()


# --------------------------------------------------------------------------
# Bileşen kartları
# --------------------------------------------------------------------------


class _ComponentTile(QtWidgets.QFrame):
    def __init__(self, name: str, detail: str, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(200)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)
        head = QtWidgets.QHBoxLayout()
        self.dot = QtWidgets.QLabel()
        self.dot.setFixedSize(10, 10)
        self.name = QtWidgets.QLabel(name)
        self.name.setStyleSheet("font-weight:600;")
        self.status = QtWidgets.QLabel("—")
        self.status.setAlignment(QtCore.Qt.AlignRight)
        head.addWidget(self.dot)
        head.addWidget(self.name, 1)
        head.addWidget(self.status)
        self.detail = QtWidgets.QLabel(detail)
        self.detail.setObjectName("Hint")
        self.reason = QtWidgets.QLabel("")
        self.reason.setWordWrap(True)
        self.reason.setStyleSheet(f"color:{C.text_dim}; font-size:12px;")
        lay.addLayout(head)
        lay.addWidget(self.detail)
        lay.addWidget(self.reason)
        self.set_state(None, "")

    def set_state(self, level: Optional[int], reason: str) -> None:
        if level is None:
            color, label = C.faint, "—"
        else:
            color = severity_color(level)
            label = Severity.name(level)
        self.dot.setStyleSheet(f"background:{color}; border-radius:5px;")
        self.status.setText(label)
        self.status.setStyleSheet(f"color:{color}; font-weight:600; font-size:12px;")
        self.reason.setText(reason)
        border = soft(color, 0.5) if level not in (None, Severity.OK) else C.border
        self.setStyleSheet(f"#Card {{ background:{C.card}; border:1px solid {border};"
                           f" border-radius:12px; }}")


class ComponentGrid(QtWidgets.QWidget):
    """Her dişli ve şaft için durum kutucuğu."""

    def __init__(self, gearbox: GearboxConfig, parent=None):
        super().__init__(parent)
        self.gearbox = gearbox
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)
        self.tiles: Dict[str, _ComponentTile] = {}
        items: List[Tuple[str, str, str]] = []
        for g in gearbox.gears:
            items.append((g.key, g.name, f"Dişli · Z={g.teeth}"))
        for s in gearbox.shafts:
            items.append((s.key, s.name, f"Şaft · order {s.ratio:.3f}"))
        cols = max(3, len(gearbox.gears))
        for i, (key, name, detail) in enumerate(items):
            tile = _ComponentTile(name, detail)
            self.tiles[key] = tile
            grid.addWidget(tile, i // cols, i % cols)

    def _key_for(self, f: Finding) -> Optional[str]:
        for g in self.gearbox.gears:
            if f.component.startswith(g.name):
                return g.key
        for s in self.gearbox.shafts:
            if f.component.startswith(s.name):
                return s.key
        return None

    def clear(self) -> None:
        for t in self.tiles.values():
            t.set_state(None, "")

    def update_report(self, report: DiagnosticReport) -> None:
        worst: Dict[str, Finding] = {}
        shared: List[Finding] = []
        for f in report.findings:
            key = self._key_for(f)
            if key is None:
                shared.append(f)
                continue
            if key not in worst or f.severity > worst[key].severity:
                worst[key] = f
        for key, tile in self.tiles.items():
            f = worst.get(key)
            if f is None:
                tile.set_state(Severity.OK, "Sapma yok")
            else:
                tile.set_state(f.severity, f.title)
        # dişli ayrımı yapılamayan ortak bulgu (ör. GMF çakışması) dişlilere yansır
        for f in shared:
            if not f.code.endswith("WEAR"):
                continue
            for g in self.gearbox.gears:
                tile = self.tiles[g.key]
                if g.key not in worst and f.severity > Severity.OK:
                    tile.set_state(Severity.WATCH, "Kavrama genliği arttı (ortak)")


# --------------------------------------------------------------------------
# Bulgular
# --------------------------------------------------------------------------


class FindingsView(QtWidgets.QTextBrowser):
    """Bulguların sade dille listesi."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenLinks(False)
        self.setMinimumHeight(160)
        self.document().setDocumentMargin(2)

    def update_report(self, report: DiagnosticReport, header: str = "") -> None:
        e = html.escape
        parts: List[str] = []
        if header:
            parts.append(f"<div style='color:{C.muted}; font-size:12px;'>{e(header)}</div>")
        if not report.findings:
            parts.append(
                f"<p style='color:{severity_color(Severity.OK)};'>Belirgin bir bulgu yok.</p>")
        for f in report.findings:
            c = severity_color(f.severity)
            ev = "".join(f"<li>{e(x)}</li>" for x in f.evidence)
            parts.append(
                f"<div style='margin:10px 0 4px 0;'>"
                f"<span style='color:{c}; font-weight:700;'>{e(f.severity_label)}</span>"
                f"&nbsp;&nbsp;<b>{e(f.component)}</b> — {e(f.title)}"
                f"<span style='color:{C.faint};'>&nbsp;&nbsp;güven %{f.confidence * 100:.0f}</span>"
                f"</div>"
                f"<ul style='margin:0 0 0 -18px; color:{C.text_dim};'>{ev}</ul>"
                + (f"<div style='color:{C.muted}; margin-left:6px;'>→ {e(f.recommendation)}"
                   f"</div>" if f.recommendation else "")
            )
        for note in report.notes:
            parts.append(f"<p style='color:{C.faint}; font-size:12px;'>ⓘ {e(note)}</p>")
        self.setHtml("".join(parts))

    def plain(self) -> str:
        return self.toPlainText()


# --------------------------------------------------------------------------
# Tablolar
# --------------------------------------------------------------------------


def style_table(t: QtWidgets.QTableWidget, columns: Sequence[str]) -> None:
    t.setHorizontalHeaderLabels(list(columns))
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
    t.setShowGrid(False)
    t.setAlternatingRowColors(True)
    t.setFocusPolicy(QtCore.Qt.NoFocus)


def _set(t: QtWidgets.QTableWidget, row: int, col: int, text: str,
         color: Optional[str] = None, bold: bool = False,
         align=QtCore.Qt.AlignCenter) -> None:
    item = t.item(row, col)
    if item is None:
        item = QtWidgets.QTableWidgetItem()
        t.setItem(row, col, item)
    item.setText(text)
    item.setTextAlignment(align | QtCore.Qt.AlignVCenter)
    item.setForeground(QtGui.QBrush(QtGui.QColor(color or C.text)))
    f = item.font()
    f.setBold(bold)
    item.setFont(f)


class DeviationTable(QtWidgets.QTableWidget):
    """Referansa göre en büyük sapmalar."""

    COLUMNS = ("Bileşen", "Öznitelik", "Test", "Referans", "Fark", "z")

    def __init__(self, gearbox: GearboxConfig, parent=None):
        super().__init__(0, len(self.COLUMNS), parent)
        style_table(self, self.COLUMNS)
        hdr = self.horizontalHeader()
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for i in (0, 2, 3, 4, 5):
            hdr.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        self.full = {g.key: f"{g.name} (Z={g.teeth})" for g in gearbox.gears}
        self.full.update({s.key: s.name for s in gearbox.shafts})
        self.full["overall"] = "Genel (birincil kanal)"
        self.setMinimumHeight(220)

    def update_deviations(self, deviations: Iterable, limit: int = 15) -> None:
        rows = sorted(deviations, key=lambda d: -d.z)[:limit]
        self.setRowCount(len(rows))
        for r, d in enumerate(rows):
            color = severity_color(d.level) if d.level else C.text_dim
            diff = f"{d.db:+.1f} dB" if d.amplitude else f"{d.test - d.center:+.3g}"
            comp = "Genel" if d.component == "overall" else d.component
            _set(self, r, 0, comp, align=QtCore.Qt.AlignLeft)
            self.item(r, 0).setToolTip(self.full.get(d.component, d.component))
            _set(self, r, 1, d.label, align=QtCore.Qt.AlignLeft)
            _set(self, r, 2, f"{d.test:.3g}")
            _set(self, r, 3, f"{d.center:.3g} ± {d.spread:.2g}", C.muted)
            _set(self, r, 4, diff, color)
            _set(self, r, 5, f"{d.z:+.1f}", color, bold=d.level > 0)


def _severity_for(value: float, warn: float, alarm: float) -> int:
    if value >= alarm:
        return Severity.ALARM
    if value >= warn:
        return Severity.WARNING
    if value >= 0.8 * warn:
        return Severity.WATCH
    return Severity.OK


class IndicatorTable(QtWidgets.QTableWidget):
    """Gösterilen blok için dişli indeksleri.

    Satırlar indeks, sütunlar dişlidir (dar yan panele sığar). Değerler
    mutlak eşiklere göre renklenir; bu renkler bilgi amaçlıdır, karar
    referans kıyasından gelir.
    """

    ROWS = ("FM0", "FM4", "M6A", "NA4*", "SLF", "Crest", "RMS")

    def __init__(self, thresholds: Optional[Thresholds] = None, parent=None):
        super().__init__(len(self.ROWS), 0, parent)
        self.th = thresholds or Thresholds()
        style_table(self, ())
        self.verticalHeader().setVisible(True)
        self.setVerticalHeaderLabels(list(self.ROWS))
        self.verticalHeader().setStyleSheet(
            f"QHeaderView::section {{ background:{C.card}; color:{C.muted}; border:none;"
            f" padding:0 10px; font-weight:600; font-size:12px; }}")
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.setMinimumHeight(250)

    def update_indicators(self, indicators: Dict[str, GearIndicators]) -> None:
        th = self.th
        gears = list(indicators.values())
        self.setColumnCount(len(gears))
        self.setHorizontalHeaderLabels([f"{ci.gear_key} · Z={ci.teeth}" for ci in gears])
        for col, ci in enumerate(gears):
            self.horizontalHeaderItem(col).setToolTip(ci.gear_name)
            cells: List[Tuple[str, int]] = [
                (f"{ci.fm0:.2f}", _severity_for(ci.fm0, th.fm0_abs_warn, th.fm0_abs_alarm)),
                (f"{ci.fm4:.2f}", _severity_for(ci.fm4, th.fm4_warn, th.fm4_alarm)),
                (f"{ci.m6a:.1f}", _severity_for(ci.m6a, th.m6a_warn, th.m6a_alarm)),
                (f"{ci.na4_star:.2f}", _severity_for(ci.na4_star, th.na4_warn, th.na4_alarm)),
                (f"{ci.slf:.3f}", _severity_for(ci.slf, th.slf_warn, th.slf_alarm)),
                (f"{ci.crest_factor:.2f}",
                 _severity_for(ci.crest_factor, th.crest_warn, th.crest_alarm)),
                (f"{ci.rms:.4f}", Severity.OK),
            ]
            for row, (text, sev) in enumerate(cells):
                _set(self, row, col, text, severity_color(sev) if sev else C.text_dim,
                     bold=sev >= Severity.WARNING)

    def cell_color(self, row: int, col: int) -> str:
        return self.item(row, col).foreground().color().name()


class KinematicsPanel(QtWidgets.QLabel):
    """Anlık kinematik frekanslar (tek satırlık özet)."""

    def __init__(self, parent=None):
        super().__init__("—", parent)
        self.setObjectName("Hint")
        self.setWordWrap(True)

    def update_state(self, state) -> None:
        parts = [f"{state.rpm:.0f} d/dk"]
        for sh in state.gearbox.shafts:
            parts.append(f"{sh.name} {state.shaft_freq[sh.key]:.1f} Hz")
        for m in state.gearbox.meshes:
            parts.append(f"{m.key} {state.mesh_freq[m.key]:.0f} Hz")
        self.setText("  ·  ".join(parts))
