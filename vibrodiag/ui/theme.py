"""Arayüz teması: tek yerde tanımlı renkler ve stil sayfası."""

from __future__ import annotations

from ..diagnosis.thresholds import SEVERITY_COLORS, Severity

__all__ = ["C", "QSS", "VERDICT_TEXT", "severity_color", "soft"]


class C:
    """Renk belirteçleri (token)."""

    bg = "#0f1218"
    sidebar = "#12161d"
    surface = "#171b23"
    card = "#1c212b"
    card_hover = "#222836"
    border = "#262c38"
    border_strong = "#323a4a"
    text = "#e7eaf0"
    text_dim = "#b4bccb"
    muted = "#8c95a5"
    faint = "#5f6878"
    accent = "#5b8cff"
    accent_hover = "#7aa2ff"
    accent_press = "#4a78e6"


# Test kararının sade dili (bulgu düzeyindeki etiketler NORMAL/İZLE/UYARI/ALARM kalır)
VERDICT_TEXT = {
    Severity.OK: ("SAĞLAM", "Referanstan anlamlı bir sapma yok."),
    Severity.WATCH: ("İZLENMELİ", "Küçük sapmalar var; tekrar ölçüm önerilir."),
    Severity.WARNING: ("ŞÜPHELİ", "Belirgin sapma var; ilgili bileşen kontrol edilmeli."),
    Severity.ALARM: ("ARIZALI", "Güçlü sapma: ünite kullanılmamalı."),
}


def severity_color(level: int) -> str:
    return SEVERITY_COLORS.get(int(level), C.muted)


def soft(hex_color: str, alpha: float = 0.14) -> str:
    """Rengin yarı saydam hâli (kart arka planları için)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{int(alpha * 255)})"


QSS = f"""
* {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", "Noto Sans", sans-serif; }}
QMainWindow, QDialog {{ background:{C.bg}; }}
QWidget {{ color:{C.text}; font-size:13px; }}
QToolTip {{ background:{C.card}; color:{C.text}; border:1px solid {C.border_strong};
            padding:6px; border-radius:6px; }}

/* --- yan menü --- */
#Sidebar {{ background:{C.sidebar}; border-right:1px solid {C.border}; }}
#AppTitle {{ font-size:18px; font-weight:700; color:{C.text}; }}
#AppSubtitle {{ color:{C.muted}; font-size:12px; }}
#NavButton {{ background:transparent; border:none; border-radius:8px; text-align:left;
              padding:10px 14px; color:{C.text_dim}; font-size:14px; }}
#NavButton:hover {{ background:{C.card}; color:{C.text}; }}
#NavButton:checked {{ background:{soft(C.accent, 0.18)}; color:{C.text}; font-weight:600; }}
#SidebarFoot {{ color:{C.faint}; font-size:11px; }}

/* --- sayfa --- */
#Page {{ background:{C.bg}; }}
#PageTitle {{ font-size:22px; font-weight:700; }}
#PageSubtitle {{ color:{C.muted}; font-size:13px; }}
#SectionTitle {{ font-size:14px; font-weight:600; color:{C.text}; }}
#Muted {{ color:{C.muted}; }}
#Hint {{ color:{C.muted}; font-size:12px; }}

#Card {{ background:{C.card}; border:1px solid {C.border}; border-radius:12px; }}
#Chip {{ background:{C.surface}; border:1px solid {C.border}; border-radius:10px;
         padding:3px 10px; color:{C.text_dim}; font-size:12px; }}

/* --- düğmeler --- */
QPushButton {{ background:{C.card}; border:1px solid {C.border_strong}; border-radius:8px;
               padding:8px 16px; color:{C.text}; }}
QPushButton:hover {{ background:{C.card_hover}; }}
QPushButton:disabled {{ color:{C.faint}; border-color:{C.border}; background:{C.surface}; }}
QPushButton#Primary {{ background:{C.accent}; border:1px solid {C.accent}; color:white;
                       font-weight:600; }}
QPushButton#Primary:hover {{ background:{C.accent_hover}; }}
QPushButton#Primary:pressed {{ background:{C.accent_press}; }}
QPushButton#Primary:disabled {{ background:{C.surface}; border-color:{C.border};
                                color:{C.faint}; }}
QPushButton#Ghost {{ background:transparent; border:1px solid transparent; color:{C.text_dim}; }}
QPushButton#Ghost:hover {{ background:{C.card}; color:{C.text}; }}

/* --- giriş alanları --- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background:{C.surface}; border:1px solid {C.border_strong}; border-radius:7px;
    padding:6px 8px; color:{C.text}; selection-background-color:{C.accent}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color:{C.accent}; }}
QComboBox QAbstractItemView {{ background:{C.card}; border:1px solid {C.border_strong};
                               selection-background-color:{soft(C.accent, 0.3)}; }}
QCheckBox, QRadioButton {{ spacing:8px; color:{C.text_dim}; }}

/* --- tablolar --- */
QTableWidget {{ background:{C.card}; border:none; gridline-color:{C.border};
                alternate-background-color:{C.surface}; border-radius:8px; }}
QTableWidget::item {{ padding:4px 6px; }}
QHeaderView::section {{ background:{C.card}; color:{C.muted}; border:none;
                        border-bottom:1px solid {C.border}; padding:8px 6px;
                        font-weight:600; font-size:12px; }}
QHeaderView {{ background:{C.card}; border:none; }}
QTableCornerButton::section {{ background:{C.card}; border:none; }}

QTextBrowser, QTextEdit {{ background:transparent; border:none; color:{C.text}; }}

/* --- ilerleme / kaydırıcı --- */
QProgressBar {{ background:{C.surface}; border:none; border-radius:3px; height:6px;
                text-align:center; color:transparent; }}
QProgressBar::chunk {{ background:{C.accent}; border-radius:3px; }}
QSlider::groove:horizontal {{ height:4px; background:{C.border_strong}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{C.accent}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:white; width:14px; height:14px; margin:-6px 0;
                              border-radius:7px; }}

QScrollArea {{ background:transparent; border:none; }}
QScrollBar:vertical {{ background:transparent; width:10px; margin:2px; }}
QScrollBar::handle:vertical {{ background:{C.border_strong}; border-radius:4px; min-height:30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; width:0; }}
QScrollBar:horizontal {{ background:transparent; height:10px; margin:2px; }}
QScrollBar::handle:horizontal {{ background:{C.border_strong}; border-radius:4px; min-width:30px; }}

QSplitter::handle {{ background:{C.bg}; }}
QStatusBar {{ background:{C.sidebar}; color:{C.muted}; border-top:1px solid {C.border}; }}
QStatusBar::item {{ border:none; }}
QGroupBox {{ border:1px solid {C.border}; border-radius:10px; margin-top:14px; padding-top:6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left:12px; padding:0 4px; color:{C.muted}; }}
QMessageBox {{ background:{C.card}; }}
"""
