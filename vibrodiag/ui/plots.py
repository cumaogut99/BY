"""Grafik bileşenleri (pyqtgraph).

Performans notları:
  * Tüm diziler pipeline tarafında ZATEN seyreltilmiştir (min/max decimation),
    dolayısıyla çizim maliyeti veri boyutundan bağımsızdır.
  * setData çağrıları mevcut eğri nesnesini günceller; her blokta yeni item
    oluşturulmaz (GC baskısı ve yeniden çizim maliyeti olmaz).
  * Antialiasing kapalı, downsampling açık: 10k+ nokta bile akıcı çizilir.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

from ..kinematics import FrequencyMarker

__all__ = [
    "TimeWaveformPlot",
    "OrderSpectrumPlot",
    "KurtogramPlot",
    "EnvelopePlot",
    "TrendPlot",
    "MARKER_COLORS",
]

MARKER_COLORS = {
    "shaft": "#4aa3ff",
    "mesh": "#ff9f43",
    "sideband": "#9b59b6",
}

pg.setConfigOptions(antialias=False, useOpenGL=False, background="#12151c",
                    foreground="#c8d0dc")


class _BasePlot(pg.PlotWidget):
    """Ortak biçimlendirme."""

    def __init__(self, title: str, x_label: str, y_label: str, parent=None):
        super().__init__(parent=parent)
        self.setTitle(title, color="#dfe6f0", size="10pt")
        self.setLabel("bottom", x_label)
        self.setLabel("left", y_label)
        self.showGrid(x=True, y=True, alpha=0.25)
        self.setMenuEnabled(False)
        self.setClipToView(True)
        vb = self.getViewBox()
        vb.setDefaultPadding(0.02)


class TimeWaveformPlot(_BasePlot):
    """Zaman veya açı serisi (transient darbeleri göstermek için)."""

    def __init__(self, parent=None):
        super().__init__("Zaman / Açı Dalga Formu", "Zaman [s]", "İvme [g]", parent)
        self.curve = self.plot(pen=pg.mkPen("#5dd6a0", width=1))
        self._mode = "time"

    def set_mode(self, mode: str) -> None:
        """mode: 'time' (ham) | 'angle' (TSA, tur cinsinden)."""
        self._mode = mode
        if mode == "angle":
            self.setTitle("Açı Serisi - TSA (Krank Mili)", color="#dfe6f0", size="10pt")
            self.setLabel("bottom", "Açı [tur]")
            self.curve.setPen(pg.mkPen("#ffd166", width=1))
        else:
            self.setTitle("Zaman Dalga Formu (Ham)", color="#dfe6f0", size="10pt")
            self.setLabel("bottom", "Zaman [s]")
            self.curve.setPen(pg.mkPen("#5dd6a0", width=1))

    def update_data(self, x: np.ndarray, y: np.ndarray) -> None:
        if x.size == 0:
            self.curve.setData([], [])
            return
        self.curve.setData(x, y)


class OrderSpectrumPlot(_BasePlot):
    """Order spektrumu + kinematik işaretçiler (kesikli dikey çizgiler)."""

    def __init__(self, parent=None):
        super().__init__("Order Spektrumu", "Order [krank devrinin katı]",
                         "Genlik [g]", parent)
        self.curve = self.plot(pen=pg.mkPen("#4aa3ff", width=1))
        self._lines: List[pg.InfiniteLine] = []
        self._labels: List[pg.TextItem] = []
        self._show_sidebands = True
        self._log = False

    def set_show_sidebands(self, show: bool) -> None:
        self._show_sidebands = bool(show)

    def set_log_mode(self, enabled: bool) -> None:
        """Genlik eksenini logaritmik yapar (küçük yan bantlar görünür olur)."""
        self._log = bool(enabled)
        self.setLogMode(x=False, y=self._log)
        self.setLabel("left", "Genlik [g]" + (" (log)" if self._log else ""))

    def update_data(
        self,
        orders: np.ndarray,
        amplitude: np.ndarray,
        markers: Sequence[FrequencyMarker] = (),
        max_order: Optional[float] = None,
        focus_order: Optional[float] = None,
    ) -> None:
        """focus_order: varsayılan görünümün üst sınırı (veri daha geniştir)."""
        if orders.size == 0:
            self.curve.setData([], [])
            return
        if max_order is not None:
            keep = orders <= max_order
            orders, amplitude = orders[keep], amplitude[keep]
        if self._log:
            amplitude = np.maximum(amplitude, 1e-9)
        self.curve.setData(orders, amplitude)
        y_max = float(amplitude.max()) if amplitude.size else 1.0
        if self._log:
            y_max = float(np.log10(y_max))
        self._draw_markers(markers, float(orders[-1]) if orders.size else 0.0, y_max)
        if focus_order and focus_order < orders[-1]:
            self.setXRange(0.0, float(focus_order), padding=0.02)

    def _draw_markers(self, markers: Sequence[FrequencyMarker],
                      max_order: float, y_max: float) -> None:
        for item in self._lines:
            self.removeItem(item)
        for item in self._labels:
            self.removeItem(item)
        self._lines.clear()
        self._labels.clear()

        # Etiketlenecekler: kavrama harmonikleri + yalnızca 1x şaft bileşenleri.
        # (şaft order'ları birbirine çok yakın olduğu için tüm harmonikleri
        #  etiketlemek okunamaz bir yığılma üretiyor)
        labelled = [m for m in markers
                    if m.kind == "mesh" or (m.kind == "shaft" and not m.key[0].isdigit())]
        labelled.sort(key=lambda m: m.order)
        seen_order: List[float] = []
        min_gap = max_order * 0.03            # çakışan etiketleri birleştir

        for m in markers:
            if m.order > max_order or m.order <= 0:
                continue
            if m.kind == "sideband" and not self._show_sidebands:
                continue
            color = MARKER_COLORS.get(m.kind, "#888888")
            width = 1 if m.kind == "sideband" else 2
            style = QtCore.Qt.DotLine if m.kind == "sideband" else QtCore.Qt.DashLine
            line = pg.InfiniteLine(
                pos=m.order, angle=90,
                pen=pg.mkPen(color, width=width, style=style),
            )
            self.addItem(line, ignoreBounds=True)
            self._lines.append(line)

        for m in labelled:
            if m.order > max_order:
                continue
            if any(abs(m.order - o) < min_gap for o in seen_order):
                continue          # yakın etiketlerden yalnızca ilki yazılır
            seen_order.append(m.order)
            color = MARKER_COLORS.get(m.kind, "#888888")
            # ardışık etiketler dikeyde kaydırılır -> üst üste binmez
            level = len(seen_order) % 3
            txt = pg.TextItem(m.key, color=color, anchor=(0, 1))
            txt.setPos(m.order, y_max * (1.0 - 0.09 * level))
            self.addItem(txt, ignoreBounds=True)
            self._labels.append(txt)


class KurtogramPlot(pg.GraphicsLayoutWidget):
    """Fast Kurtogram ısı haritası (frekans x bant genişliği)."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.plot_item = self.addPlot(title="Fast Kurtogram (Spectral Kurtosis)")
        self.plot_item.setLabel("bottom", "Frekans [Hz]")
        self.plot_item.setLabel("left", "Seviye (bant genişliği)")
        self.plot_item.setMenuEnabled(False)
        self.image = pg.ImageItem()
        self.plot_item.addItem(self.image)
        self.colormap = self._colormap()
        self.image.setLookupTable(self.colormap.getLookupTable(0.0, 1.0, 256))
        self.colorbar = pg.ColorBarItem(
            values=(0.0, 1.0), colorMap=self.colormap, label="SK",
            interactive=False, width=12,
        )
        self.colorbar.setImageItem(self.image, insert_in=self.plot_item)
        self.marker = pg.ScatterPlotItem(
            size=14, pen=pg.mkPen("#ffffff", width=2), brush=pg.mkBrush(255, 255, 255, 0)
        )
        self.plot_item.addItem(self.marker)
        self.text = pg.TextItem("", color="#ffffff", anchor=(0, 0))
        self.plot_item.addItem(self.text)
        self._bandwidths: np.ndarray = np.zeros(0)

    @staticmethod
    def _colormap() -> "pg.ColorMap":
        pos = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        col = np.array(
            [[10, 12, 40, 255], [20, 90, 150, 255], [30, 175, 130, 255],
             [235, 200, 60, 255], [240, 60, 45, 255]], dtype=np.ubyte
        )
        return pg.ColorMap(pos, col)

    def update_data(self, kurt) -> None:
        if kurt is None or kurt.kurtosis_map.size == 0:
            self.image.clear()
            self.marker.setData([], [])
            self.text.setText("")
            return
        kmap = np.asarray(kurt.kurtosis_map, dtype=np.float32)
        lo, hi = float(np.nanmin(kmap)), float(np.nanmax(kmap))
        if hi <= lo:
            hi = lo + 1e-6
        # ImageItem (x, y) düzeni: satır = x -> transpoze et
        self.image.setImage(kmap.T, autoLevels=False, levels=(lo, hi))
        self.colorbar.setLevels((lo, hi))
        f_max = float(kurt.freqs[-1]) if kurt.freqs.size else 1.0
        n_lvl = kmap.shape[0]
        self.image.setRect(QtCore.QRectF(0.0, -0.5, f_max, float(n_lvl)))
        self._bandwidths = np.asarray(kurt.bandwidths)

        axis = self.plot_item.getAxis("left")
        ticks = [(i, f"{bw:.0f} Hz") for i, bw in enumerate(self._bandwidths)]
        step = max(1, len(ticks) // 10)
        axis.setTicks([ticks[::step]])

        self.marker.setData([kurt.best_center], [kurt.best_level])
        self.text.setText(
            f"f_c = {kurt.best_center:.0f} Hz | BW = {kurt.best_bandwidth:.0f} Hz "
            f"| SK = {kurt.best_kurtosis:.1f}"
        )
        self.text.setPos(0.0, n_lvl - 0.5)
        self.plot_item.setXRange(0, f_max, padding=0.0)
        self.plot_item.setYRange(-0.5, n_lvl - 0.5, padding=0.0)


class EnvelopePlot(_BasePlot):
    """Zarf spektrumu (order ekseninde) + şaft/yan bant işaretçileri."""

    def __init__(self, parent=None):
        super().__init__("Zarf Spektrumu (Hilbert)", "Order [krank devrinin katı]",
                         "Zarf genliği", parent)
        self.curve = self.plot(pen=pg.mkPen("#ff6b81", width=1))
        self._lines: List[pg.InfiniteLine] = []
        self._labels: List[pg.TextItem] = []
        self.band_text = pg.TextItem("", color="#c8d0dc", anchor=(0, 0))
        self.addItem(self.band_text, ignoreBounds=True)
        self._log = False

    def set_log_mode(self, enabled: bool) -> None:
        self._log = bool(enabled)
        self.setLogMode(x=False, y=self._log)

    def update_data(self, env, shaft_orders: Dict[str, Tuple[float, str]],
                    harmonics: int = 4) -> None:
        for item in self._lines:
            self.removeItem(item)
        for item in self._labels:
            self.removeItem(item)
        self._lines.clear()
        self._labels.clear()

        if env is None or env.amplitude.size == 0:
            self.curve.setData([], [])
            self.band_text.setText("")
            return
        amp = np.maximum(env.amplitude, 1e-12) if self._log else env.amplitude
        self.curve.setData(env.freqs, amp)
        y_max = float(amp.max()) if amp.size else 1.0
        if self._log:
            y_max = float(np.log10(y_max))
        x_max = float(env.freqs[-1])

        palette = ["#4aa3ff", "#5dd6a0", "#ffd166"]
        for i, (key, (order, name)) in enumerate(shaft_orders.items()):
            color = palette[i % len(palette)]
            for h in range(1, harmonics + 1):
                o = order * h
                if o > x_max:
                    break
                line = pg.InfiniteLine(
                    pos=o, angle=90,
                    pen=pg.mkPen(color, width=2 if h == 1 else 1,
                                 style=QtCore.Qt.DashLine),
                )
                self.addItem(line, ignoreBounds=True)
                self._lines.append(line)
            txt = pg.TextItem(f"f_rot {name}", color=color, anchor=(0, 1))
            txt.setPos(order, y_max * (1.0 - 0.10 * i))
            self.addItem(txt, ignoreBounds=True)
            self._labels.append(txt)

        self.band_text.setText(
            f"Demodülasyon bandı: {env.band[0]:.0f} - {env.band[1]:.0f} Hz"
        )
        self.band_text.setPos(0.0, y_max * 1.12)


class TrendPlot(_BasePlot):
    """Seçilen indeksin bloklar boyunca trendi."""

    def __init__(self, parent=None):
        super().__init__("İndeks Trendi", "Blok", "Değer", parent)
        self._curves: Dict[str, pg.PlotDataItem] = {}
        self.addLegend(offset=(-10, 10))

    def update_series(self, name: str, values: Sequence[float], color: str) -> None:
        arr = np.asarray(values, dtype=float)
        curve = self._curves.get(name)
        if curve is None:
            curve = self.plot(pen=pg.mkPen(color, width=2), name=name)
            self._curves[name] = curve
        curve.setData(np.arange(arr.size), arr)

    def clear_series(self) -> None:
        for c in self._curves.values():
            self.removeItem(c)
        self._curves.clear()
