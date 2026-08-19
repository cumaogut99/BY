"""Çökme/hata izleme altyapısı testleri."""

import logging

import pytest

from vibrodiag.ui import diagnostics


def test_install_creates_log_file(tmp_path):
    path = diagnostics.install(debug=True, log_path=tmp_path / "app.log")
    logging.getLogger("vibrodiag").info("merhaba")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "VibroDiag başlatıldı" in text
    assert "merhaba" in text
    assert diagnostics.installed_log_path() == path


def test_uncaught_exception_is_logged(tmp_path):
    import sys
    path = diagnostics.install(log_path=tmp_path / "exc.log")
    try:
        raise RuntimeError("kasıtlı hata")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    text = path.read_text(encoding="utf-8")
    assert "Yakalanmayan istisna" in text
    assert "kasıtlı hata" in text


def test_install_is_idempotent(tmp_path):
    p1 = diagnostics.install(log_path=tmp_path / "a.log")
    p2 = diagnostics.install(log_path=tmp_path / "a.log")
    assert p1 == p2
    root = logging.getLogger()
    ours = [h for h in root.handlers if getattr(h, "_vibrodiag", False)]
    assert len(ours) == 2          # dosya + stderr, tekrar birikmemeli


def test_log_path_respects_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBRODIAG_LOG_DIR", str(tmp_path / "özel"))
    assert diagnostics.log_file_path().parent == tmp_path / "özel"


def test_qt_messages_are_captured(tmp_path):
    pytest.importorskip("PySide6.QtCore")
    from PySide6 import QtCore
    path = diagnostics.install(log_path=tmp_path / "qt.log")
    QtCore.qWarning("test qt uyarısı")
    assert "test qt uyarısı" in path.read_text(encoding="utf-8")
