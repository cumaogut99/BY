"""tdms2csv - TDMS (NI / DEWESoft) dosyalarını CSV'ye çeviren bağımsız araç.

Kendi arayüzü ve kendi komut satırı vardır; başka bir projeye bağımlı değildir.
Gereksinimler: numpy, nptdms (arayüz için ayrıca PySide6).

    python tdms2csv.py              # grafik arayüz
    python tdms2csv.py --cli ...    # komut satırı
"""

from .core import (
    ConversionOptions,
    ConversionResult,
    TdmsChannelInfo,
    TdmsImportError,
    TdmsInfo,
    convert_file,
    inspect_tdms,
    nptdms_available,
    safe_inspect,
)

__version__ = "1.0.0"

__all__ = [
    "ConversionOptions", "ConversionResult", "TdmsChannelInfo", "TdmsImportError",
    "TdmsInfo", "convert_file", "inspect_tdms", "nptdms_available", "safe_inspect",
    "__version__",
]
