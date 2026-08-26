"""Zaman ekseni gezinti grafiği (navigator).

Kaydın TAMAMI tek bakışta görünür: min/max zarfı `.tlod` piramidinden okunur,
dolayısıyla 10 GB'lık bir dosyada bile ekrana yalnızca birkaç bin nokta gelir
ve RAM tüketimi dosya boyutundan bağımsızdır. Yakınlaştıkça daha ince katman
seçilir; yeterince yakınlaşıldığında doğrudan ham veri okunur.

Kullanıcı burada iki şeyi belirler:
  * ANALİZ ARALIĞI - taralı bölge (kenarlarından tutup boyutlandırılır,
    ortasından tutup kaydırılır). Yalnızca bu aralık bloklara bölünür.
  * İMLEÇ - dikey çizgi. Spektrum/kurtogram/zarf panelleri imlecin
    bulunduğu bloğun verisini gösterir.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pyqtgraph as pg
from PySide6 import QtCore

from ..io.lod import EnvelopeProvider

__all__ = ["TimeNavigator"]

_ENVELOPE_PEN = pg.mkPen("#5dd6a0", width=1)
_ENVELOPE_BRUSH = pg.mkBrush(93, 214, 160, 90)
_RANGE_BRUSH = pg.mkBrush(74, 163, 255, 70)
_RANGE_HOVER = pg.mkBrush(74, 163, 255, 110)
_RANGE_EDGE = pg.mkPen("#4aa3ff", width=2)
_RANGE_EDGE_HOVER = pg.mkPen("#8fc9ff", width=3)
_BLOCK_BRUSH = pg.mkBrush(241, 196, 15, 90)
_CURSOR_PEN = pg.mkPen("#f1c40f", width=2)
_CURSOR_HOVER = pg.mkPen("#ffe27a", width=3)

_TOOLTIP = (
    "Taralı bölge: ANALİZ ARALIĞI - kenarından tutup boyutlandırın, "
    "ortasından tutup kaydırın.\n"
    "Sarı çizgi: İMLEÇ - tıklayın ya da sürükleyin; alttaki spektrumlar "
    "imlecin bulunduğu bloğu gösterir.\n"
    "Fare tekerleği: yakınlaştırma (kayıt tamamı piramitten çizilir, "
    "veri RAM'e alınmaz)."
)


class TimeNavigator(pg.PlotWidget):
    """Tüm kaydın zaman alanı görünümü + aralık seçimi + imleç."""

    rangeChanged = QtCore.Signal(float, float)      # analiz aralığı kesinleşti
    rangeDragged = QtCore.Signal(float, float)      # sürükleme sırasında (anlık)
    cursorMoved = QtCore.Signal(float)              # imleç yeni konumda

    MAX_POINTS = 2000
    REFRESH_MS = 80

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setMinimumHeight(120)
        self.setMaximumHeight(190)
        self.setTitle("Zaman Alanı - Tüm Kayıt", color="#dfe6f0", size="10pt")
        self.setLabel("bottom", "Zaman [s]")
        self.setLabel("left", "İvme [g]")
        self.showGrid(x=True, y=True, alpha=0.2)
        self.setMenuEnabled(False)

        self._provider: Optional[EnvelopeProvider] = None
        self._duration = 0.0
        self._channel: int | str = 0
        self._refreshing = False

        vb = self.getViewBox()
        vb.setMouseEnabled(x=True, y=False)
        vb.setDefaultPadding(0.0)

        # min/max zarfı: iki eğri + aralarını dolduran bant
        self.curve_min = self.plot(pen=_ENVELOPE_PEN)
        self.curve_max = self.plot(pen=_ENVELOPE_PEN)
        self.fill = pg.FillBetweenItem(self.curve_min, self.curve_max, brush=_ENVELOPE_BRUSH)
        self.addItem(self.fill)

        # analiz aralığı
        self.region = pg.LinearRegionItem(
            values=(0.0, 0.0), brush=_RANGE_BRUSH, hoverBrush=_RANGE_HOVER, movable=True
        )
        self.region.setZValue(-20)
        for line in self.region.lines:
            line.setPen(_RANGE_EDGE)
            line.setHoverPen(_RANGE_EDGE_HOVER)
        self.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChangeFinished.connect(self._on_region_finished)
        self.region.sigRegionChanged.connect(self._on_region_dragged)

        # imlecin bulunduğu blok
        self.block_band = pg.LinearRegionItem(
            values=(0.0, 0.0), brush=_BLOCK_BRUSH, movable=False
        )
        self.block_band.setZValue(-10)
        self.block_band.setVisible(False)
        self.addItem(self.block_band, ignoreBounds=True)

        # imleç
        self.cursor = pg.InfiniteLine(pos=0.0, angle=90, movable=True, pen=_CURSOR_PEN,
                                      hoverPen=_CURSOR_HOVER)
        self.cursor.setZValue(20)
        self.addItem(self.cursor, ignoreBounds=True)
        self.cursor.sigDragged.connect(self._on_cursor_dragged)
        self.cursor.sigPositionChangeFinished.connect(self._on_cursor_dragged)

        self.hint = pg.TextItem("", color="#8fa0b8", anchor=(0, 0))
        self.addItem(self.hint, ignoreBounds=True)

        # yakınlaştırma sonrası daha ince katmandan yeniden okuma (geciktirmeli)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.REFRESH_MS)
        self._timer.timeout.connect(self._refresh)
        vb.sigXRangeChanged.connect(lambda *_: self._timer.start())

        self.scene().sigMouseClicked.connect(self._on_scene_click)
        self.setToolTip(_TOOLTIP)
        self.set_enabled(False)

    # ------------------------------------------------------------- kurulum
    def set_enabled(self, enabled: bool) -> None:
        self.region.setVisible(enabled)
        self.cursor.setVisible(enabled)
        self.hint.setText(
            "" if enabled else "Veri yükleyin: tüm kayıt burada görünür."
        )

    def set_provider(self, provider: Optional[EnvelopeProvider],
                     channel: int | str = 0) -> None:
        """Yeni bir kaynak bağlar ve tüm kaydı gösterir."""
        self._provider = provider
        self._channel = channel
        if provider is None:
            self._duration = 0.0
            self.curve_min.setData([], [])
            self.curve_max.setData([], [])
            self.set_enabled(False)
            return
        self._duration = float(provider.duration)
        vb = self.getViewBox()
        vb.setLimits(xMin=0.0, xMax=self._duration)
        self.cursor.setBounds((0.0, self._duration))
        self.region.setBounds((0.0, self._duration))
        self.set_enabled(True)
        self.set_range(0.0, self._duration, emit=False)
        self.set_cursor(0.0, emit=False)
        self.setXRange(0.0, self._duration, padding=0.0)
        self._refresh()

    def set_channel(self, channel: int | str) -> None:
        if channel == self._channel:
            return
        self._channel = channel
        self._refresh()

    @property
    def duration(self) -> float:
        return self._duration

    # --------------------------------------------------------------- aralık
    def range(self) -> Tuple[float, float]:
        t0, t1 = self.region.getRegion()
        return float(t0), float(t1)

    def set_range(self, t0: float, t1: float, emit: bool = True) -> None:
        t0 = max(0.0, min(float(t0), self._duration))
        t1 = max(0.0, min(float(t1), self._duration))
        if t1 < t0:
            t0, t1 = t1, t0
        self.region.blockSignals(True)
        self.region.setRegion((t0, t1))
        self.region.blockSignals(False)
        if emit:
            self.rangeChanged.emit(t0, t1)

    def select_visible(self) -> None:
        """Görünen pencereyi analiz aralığı yapar (yakınlaş -> seç)."""
        (x0, x1), _ = self.getViewBox().viewRange()
        self.set_range(max(0.0, x0), min(self._duration, x1))

    def select_all(self) -> None:
        self.set_range(0.0, self._duration)

    @QtCore.Slot(object)
    def _on_region_finished(self, _item=None) -> None:
        t0, t1 = self.range()
        self.rangeChanged.emit(t0, t1)

    @QtCore.Slot(object)
    def _on_region_dragged(self, _item=None) -> None:
        t0, t1 = self.range()
        self.rangeDragged.emit(t0, t1)

    # ---------------------------------------------------------------- imleç
    def cursor_time(self) -> float:
        return float(self.cursor.value())

    def set_cursor(self, t: float, emit: bool = True) -> None:
        t = max(0.0, min(float(t), self._duration))
        self.cursor.blockSignals(True)
        self.cursor.setValue(t)
        self.cursor.blockSignals(False)
        if emit:
            self.cursorMoved.emit(t)

    def set_block_band(self, t0: Optional[float], t1: Optional[float]) -> None:
        """İmlecin düştüğü bloğu vurgular."""
        if t0 is None or t1 is None or t1 <= t0:
            self.block_band.setVisible(False)
            return
        self.block_band.setRegion((float(t0), float(t1)))
        self.block_band.setVisible(True)

    @QtCore.Slot(object)
    def _on_cursor_dragged(self, _item=None) -> None:
        self.cursorMoved.emit(self.cursor_time())

    def _on_scene_click(self, ev) -> None:
        """Grafikte bir yere tıklamak imleci oraya taşır."""
        if self._provider is None or ev.button() != QtCore.Qt.LeftButton:
            return
        vb = self.getViewBox()
        if not self.sceneBoundingRect().contains(ev.scenePos()):
            return
        point = vb.mapSceneToView(ev.scenePos())
        self.set_cursor(point.x())

    # -------------------------------------------------------------- çizim
    @QtCore.Slot()
    def _refresh(self) -> None:
        """Görünen pencere için uygun LOD katmanından zarfı yeniden okur."""
        if self._provider is None or self._refreshing:
            return
        (x0, x1), _ = self.getViewBox().viewRange()
        x0 = max(0.0, float(x0))
        x1 = min(self._duration, float(x1))
        if x1 <= x0:
            return
        self._refreshing = True
        try:
            t, lo, hi = self._provider.read(x0, x1, self._channel, self.MAX_POINTS)
            if t.size == 0:
                self.curve_min.setData([], [])
                self.curve_max.setData([], [])
                return
            self.curve_min.setData(t, lo)
            self.curve_max.setData(t, hi)
            pad = 0.08 * max(1e-9, float(hi.max() - lo.min()))
            self.setYRange(float(lo.min()) - pad, float(hi.max()) + pad, padding=0.0)
            self.hint.setPos(x0, float(hi.max()) + pad)
        finally:
            self._refreshing = False

    def clear_data(self) -> None:
        self.set_provider(None)
