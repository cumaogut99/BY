"""
campbell_diagram_tool.py
=========================

Abaqus v2021 .dat modal cikti dosyalarindan Campbell diyagrami ureten
uretim kalitesinde bir Python araci.

DESTEKLENEN .dat FORMATLARI:
-------------------------------------------
Parser'lar GERCEK Abaqus v2021 .dat yerlesimini esas alir:

  1) EIGENVALUE OUTPUT — baslik iki satira yayilir, FREQUENCY tek baslik
     altinda (RAD/TIME) ve (CYCLES/TIME) alt sutunlarina bolunur:

         MODE NO   EIGENVALUE        FREQUENCY        GENERALIZED MASS  ...
                             (RAD/TIME)  (CYCLES/TIME)
              1    2.65186E+06    1628.5      259.18       1.0000       ...

  2) EFFECTIVE MASS — baslik 'E F F E C T I V E   M A S S' (sonunda OUTPUT
     yok), sutunlar X-COMPONENT ... Z-ROTATION, FREQUENCY sutunu YOK ve
     'TOTAL EFFECTIVE MASS' satiri BASILMAZ. Frekans, mode_no uzerinden
     EIGENVALUE OUTPUT tablosundan eslestirilir; toplam efektif kutle mod
     bazli degerlerin toplamidir.

  3) Kutle/atalet — 'TOTAL MASS OF MODEL' ve 'MOMENTS OF INERTIA ABOUT THE
     ORIGIN' (global eksene gore) bloklari; degerler basligin ALTINDAKI
     satirda, araya bos satir ve/veya 'I(XX) I(YY) I(ZZ)' etiket satiri
     girerek basilir.

Geriye donuk uyumluluk icin eski/alternatif yerlesim de desteklenir:
'EFFECTIVE MASS OUTPUT' basligi + FREQUENCY sutunu + 'TOTAL EFFECTIVE MASS ='
satiri, ve 'MASS =' / 'I11 =' / 'I22 =' / 'I33 =' bicimi.

Satir okuma sabit sutun genisligine, bosluk sayisina veya sayi gosterimine
(1628.5 ile 1.6285E+03 farki) BAGLI DEGILDIR: token bazli calisir, yalnizca
"tamsayi mod no + tamamen sayisal alanlar" satirlari veri kabul edilir ve her
tablo bir sonraki blok basliginda kesilir. Parse edilemeyen bir blok icin
dosya adi + civardaki satirlarla birlikte acik bir ParseError firlatilir
(sessizce atlanmaz).
"""

from __future__ import annotations

import re
import os
import math
import glob
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize


# ============================================================================
# 0. VERI YAPILARI
# ============================================================================

DIRECTIONS = ["X", "Y", "Z"]
ROT_DIRECTIONS = ["RX", "RY", "RZ"]
ALL_DIRECTIONS = DIRECTIONS + ROT_DIRECTIONS


class ParseError(Exception):
    """Dosya parse edilemediginde, hangi dosya/blokta basarisiz oldugunu
    acikca belirten hata sinifi. Sessiz atlama YOK."""
    pass


@dataclass
class ModelMassInertia:
    """Modelin gercek fiziksel kutle ve orijine gore atalet momenti bilgisi."""
    total_mass_kg: float
    inertia_origin: dict[str, float] = field(default_factory=dict)  # {"RX": I11, "RY": I22, "RZ": I33}
    source_file: str = ""


@dataclass
class DatFileModalResult:
    """Tek bir .dat dosyasindan (tek step icin) parse edilen modal veri seti."""
    source_file: str
    step_label: str
    eigen_df: pd.DataFrame                 # mode_no, freq_hz, eigenvalue, gen_mass, damping
    eff_mass_df: pd.DataFrame              # mode_no, freq_hz, X, Y, Z, RX, RY, RZ (effective mass, per mode)
    total_eff_mass: dict[str, float]       # {"X":..., "Y":..., "Z":..., "RX":..., "RY":..., "RZ":...}
    model_mass_inertia: Optional[ModelMassInertia] = None


# ============================================================================
# 1. YARDIMCI: DOSYA OKUMA (CRLF / LF GUVENLI)
# ============================================================================

def _read_dat_text(filepath: str) -> str:
    """Dosyayi CRLF/LF farki gozetmeksizin oku, \\r karakterini regex'e
    sizdirmadan normalize et."""
    try:
        with open(filepath, "r", encoding="latin-1", newline="") as f:
            raw = f.read()
    except FileNotFoundError:
        raise ParseError(f"[{filepath}] Dosya bulunamadi.")
    except OSError as exc:
        raise ParseError(f"[{filepath}] Dosya okunamadi: {exc}")

    # \r\n -> \n, tekil \r -> \n (eski Mac tarzi ihtimaline karsi da)
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    return text


# Fortran-tarzi bilimsel sayi: 1.234567E+02 / -1.23E-05 / 1.0D+00 gibi varyasyonlari yakalar
_NUM = r"[-+]?\d+\.\d+[EDed][-+]?\d+|[-+]?\d+\.\d*|[-+]?\d+"


def _spaced_header(phrase: str) -> str:
    """Abaqus .dat basliklari genellikle 'E I G E N V A L U E   O U T P U T'
    gibi harf araları bosluklu yazilir. Verilen ifadenin her harfi arasina
    esnek bosluk (\\s*) izni veren, kelimeler arasina ise \\s+ koyan bir
    regex parcasi uretir."""
    words = phrase.split()
    word_patterns = [r"\s*".join(re.escape(ch) for ch in w) for w in words]
    return r"\s+".join(word_patterns)


def _to_float(token: str) -> float:
    """Fortran D-exponent (1.234D+02) veya standart E-exponent stringini float'a cevirir."""
    token = token.strip().replace("D", "E").replace("d", "e")
    return float(token)


_NUM_TOKEN_RE = re.compile(rf"(?:{_NUM})\Z")


def _is_num_token(token: str) -> bool:
    """Token tek basina gecerli bir Fortran/bilimsel sayi mi?"""
    return bool(_NUM_TOKEN_RE.match(token))


def _title_pattern(phrase: str) -> str:
    """Baslik SATIRIN TAMAMINI kaplayacak sekilde (satirda baska icerik yok)
    eslesen regex. Abaqus'ta blok basliklari her zaman kendi satirlarindadir;
    boylece 'TOTAL EFFECTIVE MASS =' gibi VERI satirlari yanlislikla baslik
    sanilmaz."""
    return rf"^[ \t]*{_spaced_header(phrase)}[ \t]*$"


def _find_title(text: str, phrase: str, start: int = 0) -> Optional[re.Match]:
    """Bir blok basligini bulur. Once 'kendi satirinda' (anchored) arar; bazi
    Abaqus varyantlarinda baslik satirinda ek metin olabilecegi icin bulunamazsa
    serbest aramaya duser."""
    anchored = re.compile(_title_pattern(phrase), re.IGNORECASE | re.MULTILINE)
    m = anchored.search(text, start)
    if m:
        return m
    loose = re.compile(_spaced_header(phrase), re.IGNORECASE)
    return loose.search(text, start)


# Bir tablo blogunun nerede bittigini belirlemek icin kullanilan diger blok
# basliklari (hem gercek Abaqus hem de eski/dummy format basliklari).
_SECTION_TITLES = (
    "EIGENVALUE OUTPUT",
    "PARTICIPATION FACTORS",
    "MODAL PARTICIPATION FACTORS",
    "EFFECTIVE MASS OUTPUT",
    "EFFECTIVE MASS",
    "GENERALIZED MASSES",
    "MASS PROPERTIES OF ENTIRE MODEL",
    "TOTAL MASS OF MODEL",
    "MEMORY ESTIMATE",
    "MOMENTS OF INERTIA ABOUT THE ORIGIN",
    "MOMENT OF INERTIA ABOUT THE ORIGIN",
)


def _block_after(text: str, start: int) -> str:
    """`start` konumundan itibaren, BIR SONRAKI blok basligina (veya dosya
    sonuna) kadar olan metni doner. Boylece bir tablonun satir tarayicisi
    komsu tablolarin (orn. PARTICIPATION FACTORS) satirlarini yutmaz."""
    end = len(text)
    for phrase in _SECTION_TITLES:
        m = re.compile(_title_pattern(phrase), re.IGNORECASE | re.MULTILINE).search(text, start)
        if m and m.start() < end:
            end = m.start()
    return text[start:end]


def _iter_numeric_rows(block: str, min_values: int) -> list[tuple[int, list[float]]]:
    """Abaqus tablo satirlarini format-bagimsiz okur: ilk token tamsayi
    (MODE NO), kalan TUM token'lar sayisal olmalidir.

    Sabit sutun genisligi / bosluk sayisi / bilimsel-vs-ondalik gosterim
    farklarindan etkilenmez; bu yuzden hem
        1   2.65186E+06   1628.5   259.18   1.0000   0.0000     (gercek Abaqus)
    hem de
        1   3.5000E+04    1.8708E+02  2.9770E+01  1.0000E+00  0.0000E+00
    satirlarini ayni sekilde okur.

    Doner: [(mode_no, [deger, ...]), ...]
    """
    rows: list[tuple[int, list[float]]] = []
    for line in block.splitlines():
        tokens = line.split()
        if len(tokens) < min_values + 1:
            continue
        if not re.fullmatch(r"\d+", tokens[0]):
            continue
        rest = tokens[1:]
        if not all(_is_num_token(t) for t in rest):
            continue
        try:
            values = [_to_float(t) for t in rest]
        except ValueError:
            continue
        rows.append((int(tokens[0]), values))
    return rows


def _first_numeric_line(block: str, count: int, max_lines: int = 40) -> Optional[list[float]]:
    """Blogun basindan itibaren, EN AZ `count` adet sayisal token iceren ve
    baska (sayisal olmayan) token icermeyen ILK satiri bulup ilk `count`
    degerini doner. Gercek Abaqus ciktisinda baslik ile deger satiri arasinda
    bos satir ve/veya 'I(XX) I(YY) I(ZZ)' gibi etiket satirlari bulunur."""
    for line in block.splitlines()[:max_lines]:
        tokens = line.split()
        if len(tokens) < count:
            continue
        if not all(_is_num_token(t) for t in tokens):
            continue
        try:
            return [_to_float(t) for t in tokens[:count]]
        except ValueError:
            continue
    return None


# ============================================================================
# 2. EIGENVALUE OUTPUT PARSER
# ============================================================================

def parse_eigenvalue_table(text: str, source_file: str) -> pd.DataFrame:
    """
    "EIGENVALUE OUTPUT" tablosunu parse eder.

    Gercek Abaqus formatinda baslik IKI satira yayilir ve FREQUENCY tek bir
    baslik altinda iki alt sutundur:

            E I G E N V A L U E    O U T P U T

        MODE NO   EIGENVALUE          FREQUENCY        GENERALIZED MASS  COMPOSITE MODAL DAMPING
                              (RAD/TIME)  (CYCLES/TIME)

             1    2.65186E+06    1628.5      259.18        1.0000            0.0000

    Yani veri satiri her zaman: MODE NO + 5 sayisal alan
      (EIGENVALUE, FREQUENCY[rad/s], FREQUENCY[Hz], GENERALIZED MASS, DAMPING)

    Parser sutun genisligine / bosluk sayisina / sayi gosterimine (1628.5 ile
    1.6285E+03 farki) bagli DEGILDIR: baslik satirlari token bazli elenir,
    yalnizca "tamsayi + tamamen sayisal alanlar" satirlari veri kabul edilir.
    """
    header_match = _find_title(text, "EIGENVALUE OUTPUT")
    if not header_match:
        raise ParseError(f"[{source_file}] 'EIGENVALUE OUTPUT' basligi bulunamadi.")

    # Blok, bir sonraki blok basligina (gercek Abaqus'ta PARTICIPATION FACTORS)
    # kadar sinirlandirilir; aksi halde komsu tablolarin satirlari da yutulurdu.
    block = _block_after(text, header_match.end())

    raw_rows = _iter_numeric_rows(block, min_values=4)
    if not raw_rows:
        raise ParseError(
            f"[{source_file}] EIGENVALUE OUTPUT blogu bulundu ama hicbir mod "
            f"satiri parse edilemedi. Beklenen satir bicimi: 'MODE_NO EIGENVALUE "
            f"FREQ(RAD/TIME) FREQ(CYCLES/TIME) GEN.MASS DAMPING'. "
            f"Blok basi ~200 karakter: {block[:200]!r}"
        )

    rows = []
    seen: set[int] = set()
    for mode_no, values in raw_rows:
        if mode_no in seen:  # Abaqus sayfa kirilimlarinda tablo basligi tekrarlanabilir
            continue
        seen.add(mode_no)
        rows.append({
            "mode_no": mode_no,
            "eigenvalue": values[0],
            "freq_rad_s": values[1],
            "freq_hz": values[2],
            "generalized_mass": values[3] if len(values) > 3 else np.nan,
            "modal_damping": values[4] if len(values) > 4 else 0.0,
        })

    df = pd.DataFrame(rows).sort_values("mode_no").reset_index(drop=True)

    # Dogrulama: FREQUENCY(CYCLES/TIME) = FREQUENCY(RAD/TIME) / 2*pi olmali.
    # Uymuyorsa sutunlar kaymis demektir — sessizce yanlis Campbell diyagrami
    # uretmek yerine acikca uyar.
    with np.errstate(invalid="ignore", divide="ignore"):
        expected_hz = df["freq_rad_s"] / (2.0 * math.pi)
        rel_err = np.abs(df["freq_hz"] - expected_hz) / np.where(
            np.abs(expected_hz) > 0, np.abs(expected_hz), np.nan
        )
    if np.nanmax(rel_err) > 0.02:
        warnings.warn(
            f"[{source_file}] EIGENVALUE OUTPUT: FREQUENCY(CYCLES/TIME) sutunu "
            f"FREQUENCY(RAD/TIME)/2pi ile uyusmuyor (maks. sapma "
            f"%{100 * np.nanmax(rel_err):.1f}). Sutun sirasi beklenenden farkli "
            f"olabilir — frekans degerlerini kontrol edin."
        )

    return df


# ============================================================================
# 3. EFFECTIVE MASS OUTPUT PARSER
# ============================================================================

def parse_effective_mass_table(
    text: str,
    source_file: str,
    eigen_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Efektif kutle tablosunu parse eder. IKI format desteklenir:

    (A) GERCEK ABAQUS FORMATI — baslik "E F F E C T I V E   M A S S",
        FREQUENCY sutunu YOKTUR ve sutun adlari yon degil bilesen adidir:

            MODE NO  X-COMPONENT  Y-COMPONENT  Z-COMPONENT  X-ROTATION  Y-ROTATION  Z-ROTATION
                 1   4.44787E-03  2.06637E-04  2.56509E-04    16.586      12.564      167.09

        Bu formatta "TOTAL EFFECTIVE MASS" satiri da BASILMAZ; toplam efektif
        kutle mod bazli degerlerin toplamidir. Frekans bilgisi EIGENVALUE
        OUTPUT tablosundan (mode_no uzerinden) eslestirilir.

    (B) ESKI/ALTERNATIF FORMAT — baslik "EFFECTIVE MASS OUTPUT", satirda
        FREQUENCY sutunu ve tablo sonunda "TOTAL EFFECTIVE MASS =" satiri var.

    Doner:
        eff_mass_df: mode_no, freq_hz, X, Y, Z, RX, RY, RZ (mod bazli effective mass)
        total_eff_mass: {"X":..., "Y":..., "Z":..., "RX":..., "RY":..., "RZ":...}
    """
    # Once "kendi satirinda" duran basliklar aranir ("EFFECTIVE MASS OUTPUT"
    # eski format, "EFFECTIVE MASS" gercek Abaqus); ancak o zaman
    # "TOTAL EFFECTIVE MASS =" VERI satiri baslik sanilmaz. Ikisi de yoksa
    # serbest aramaya dusulur.
    header_match = None
    for phrase in ("EFFECTIVE MASS OUTPUT", "EFFECTIVE MASS"):
        header_match = re.search(_title_pattern(phrase), text, re.IGNORECASE | re.MULTILINE)
        if header_match:
            break
    if not header_match:
        header_match = re.search(_spaced_header("EFFECTIVE MASS OUTPUT"), text, re.IGNORECASE)
    if not header_match:
        raise ParseError(
            f"[{source_file}] Efektif kutle tablosu basligi bulunamadi "
            f"('E F F E C T I V E   M A S S' veya 'EFFECTIVE MASS OUTPUT')."
        )

    block = _block_after(text, header_match.end())

    # Satir bicimi: MODE NO + 6 alan (gercek Abaqus) veya MODE NO + 7 alan
    # (FREQUENCY sutunlu eski format).
    raw_rows = _iter_numeric_rows(block, min_values=6)
    if not raw_rows:
        raise ParseError(
            f"[{source_file}] Efektif kutle blogu bulundu ama hicbir mod satiri "
            f"parse edilemedi. Beklenen satir bicimi: 'MODE_NO X Y Z RX RY RZ' "
            f"(gercek Abaqus) veya 'MODE_NO FREQ X Y Z RX RY RZ'. "
            f"Blok basi ~200 karakter: {block[:200]!r}"
        )

    # Satirlarin cogunlugu 7 alanliysa ilk alan FREQUENCY'dir.
    has_freq_col = sum(1 for _, v in raw_rows if len(v) >= 7) > len(raw_rows) / 2

    freq_lookup: dict[int, float] = {}
    if eigen_df is not None and not eigen_df.empty:
        freq_lookup = dict(zip(eigen_df["mode_no"], eigen_df["freq_hz"]))

    rows = []
    seen: set[int] = set()
    for mode_no, values in raw_rows:
        if mode_no in seen:
            continue
        seen.add(mode_no)
        if has_freq_col:
            freq_hz = values[0]
            comps = values[1:7]
        else:
            freq_hz = freq_lookup.get(mode_no, np.nan)
            comps = values[0:6]
        row = {"mode_no": mode_no, "freq_hz": freq_hz}
        row.update({d: comps[i] for i, d in enumerate(ALL_DIRECTIONS)})
        rows.append(row)

    eff_mass_df = pd.DataFrame(rows).sort_values("mode_no").reset_index(drop=True)

    if not has_freq_col:
        missing = eff_mass_df.loc[eff_mass_df["freq_hz"].isna(), "mode_no"].tolist()
        if missing:
            raise ParseError(
                f"[{source_file}] EFFECTIVE MASS tablosunda FREQUENCY sutunu yok "
                f"(gercek Abaqus formati) ve su modlar EIGENVALUE OUTPUT "
                f"tablosunda bulunamadi: {missing}. Frekans eslestirmesi "
                f"yapilamadigi icin Campbell diyagrami cizilemez."
            )

    # TOTAL EFFECTIVE MASS satiri sadece eski formatta basilir. Gercek Abaqus
    # ciktisinda yoktur -> mod bazli degerlerin toplami kullanilir.
    total_pat = re.compile(
        rf"TOTAL\s+EFFECTIVE\s+MASS\s*[:=]?\s*"
        rf"({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})",
        re.IGNORECASE,
    )
    total_match = total_pat.search(block)
    if total_match:
        total_eff_mass = {
            d: _to_float(total_match.group(i + 1)) for i, d in enumerate(ALL_DIRECTIONS)
        }
    else:
        total_eff_mass = {d: float(eff_mass_df[d].sum()) for d in ALL_DIRECTIONS}

    return eff_mass_df, total_eff_mass


# ============================================================================
# 4. MODEL GERCEK KUTLE VE ATALET MOMENTI PARSER
# ============================================================================

def parse_model_mass_inertia(text: str, source_file: str) -> ModelMassInertia:
    """
    Modelin gercek TOPLAM KUTLESI ve ORIJINE GORE atalet momentini (I11, I22,
    I33 -> RX, RY, RZ olarak eslenir) parse eder.

    IKI format desteklenir:

    (A) GERCEK ABAQUS FORMATI — deger, basligindan SONRAKI satirda (araya bos
        satir ve/veya etiket satiri girerek) basilir:

                    TOTAL MASS OF MODEL

                     1.9982445E-02

                    MOMENTS OF INERTIA ABOUT THE ORIGIN
                       I(XX)          I(YY)          I(ZZ)

                     596.2242       785.4703       887.2491

    (B) ESKI/ALTERNATIF FORMAT — 'MASS =' ve 'I11 =' / 'I22 =' / 'I33 ='
        seklinde etiket-esittir-deger.

    Atalet momenti GLOBAL EKSENE (orijine) gore olan degerlerdir; agirlik
    merkezine gore basilan 'MOMENTS OF INERTIA ABOUT THE CENTER OF MASS'
    blogu bilerek KULLANILMAZ.
    """
    total_mass = None

    # (A) 'TOTAL MASS OF MODEL' -> sonraki sayisal satir
    mass_header = re.search(r"TOTAL\s+MASS\s+OF\s+(?:THE\s+)?MODEL", text, re.IGNORECASE)
    if mass_header:
        vals = _first_numeric_line(text[mass_header.end():], count=1)
        if vals:
            total_mass = vals[0]

    # (B) 'MASS = ...'
    if total_mass is None:
        mass_pat = re.search(rf"\bMASS\s*[:=]\s*({_NUM})", text, re.IGNORECASE)
        if mass_pat:
            total_mass = _to_float(mass_pat.group(1))

    if total_mass is None:
        raise ParseError(
            f"[{source_file}] Modelin toplam kutlesi bulunamadi "
            f"('TOTAL MASS OF MODEL' blogu veya 'MASS =' satiri)."
        )
    if total_mass == 0.0:
        raise ParseError(f"[{source_file}] Modelin toplam kutlesi 0 olarak okundu — gecersiz.")

    origin_header = re.search(
        r"MOMENTS?\s+OF\s+INERTIA\s+ABOUT\s+THE\s+ORIGIN", text, re.IGNORECASE
    )
    if not origin_header:
        raise ParseError(
            f"[{source_file}] 'MOMENTS OF INERTIA ABOUT THE ORIGIN' basligi bulunamadi."
        )

    inertia_block = text[origin_header.end(): origin_header.end() + 800]
    inertia: dict[str, float] = {}

    # (B) Etiketli varyant: I11 = / I(XX) =
    label_sets = (
        (("I11", "RX"), ("I22", "RY"), ("I33", "RZ")),
        ((r"I\(XX\)", "RX"), (r"I\(YY\)", "RY"), (r"I\(ZZ\)", "RZ")),
    )
    for labels in label_sets:
        found = {}
        for label, key in labels:
            m = re.search(rf"{label}\s*[:=]\s*({_NUM})", inertia_block, re.IGNORECASE)
            if not m:
                break
            found[key] = _to_float(m.group(1))
        if len(found) == 3:
            inertia = found
            break

    # (A) Gercek Abaqus: 'I(XX) I(YY) I(ZZ)' etiket satirinin ardindan gelen
    # ilk 3-sayili satir.
    if not inertia:
        vals = _first_numeric_line(inertia_block, count=3)
        if vals:
            inertia = {"RX": vals[0], "RY": vals[1], "RZ": vals[2]}

    if not inertia:
        raise ParseError(
            f"[{source_file}] 'MOMENTS OF INERTIA ABOUT THE ORIGIN' blogunda "
            f"I(XX)/I(YY)/I(ZZ) (veya I11/I22/I33) degerleri okunamadi. "
            f"Blok basi ~200 karakter: {inertia_block[:200]!r}"
        )

    return ModelMassInertia(total_mass_kg=total_mass, inertia_origin=inertia, source_file=source_file)


# ============================================================================
# 5. TEK DOSYA / BATCH PARSE ORKESTRASYONU
# ============================================================================

def parse_dat_file(filepath: str) -> list[DatFileModalResult]:
    """
    Bir .dat dosyasindaki TUM step/frekans bloklarini bulur ve her biri icin
    ayri bir DatFileModalResult dondurur. Model mass/inertia bilgisi dosyada
    bir kez gecer varsayilir ve tum step sonuclarina paylastirilir (bulunursa).
    """
    text = _read_dat_text(filepath)

    # Baslik once 'kendi satirinda' aranir (gercek Abaqus ciktisinda oyledir);
    # bulunamazsa serbest aramaya dusulur.
    eigen_headers = list(
        re.finditer(_title_pattern("EIGENVALUE OUTPUT"), text, re.IGNORECASE | re.MULTILINE)
    )
    if not eigen_headers:
        eigen_headers = list(re.finditer(_spaced_header("EIGENVALUE OUTPUT"), text, re.IGNORECASE))
    if not eigen_headers:
        raise ParseError(f"[{filepath}] Dosyada hic 'EIGENVALUE OUTPUT' blogu bulunamadi.")

    # Model mass/inertia bilgisi opsiyonel: yoksa uyar, kesme ratio hesabini atla
    model_mass_inertia = None
    try:
        model_mass_inertia = parse_model_mass_inertia(text, filepath)
    except ParseError as exc:
        warnings.warn(
            f"[{filepath}] Model kutle/atalet bilgisi parse edilemedi -> "
            f"mass/inertia capture ratio hesaplanamayacak. Detay: {exc}"
        )

    results: list[DatFileModalResult] = []
    for idx, header in enumerate(eigen_headers, start=1):
        # Bu step'e ait segment: bu basliktan bir sonrakine (veya dosya sonuna) kadar
        seg_start = header.start()
        seg_end = eigen_headers[idx].start() if idx < len(eigen_headers) else len(text)
        segment = text[seg_start:seg_end]

        eigen_df = parse_eigenvalue_table(segment, filepath)
        # Gercek Abaqus EFFECTIVE MASS tablosunda FREQUENCY sutunu yoktur;
        # frekans, eigen_df'ten mode_no uzerinden eslestirilir.
        eff_mass_df, total_eff_mass = parse_effective_mass_table(segment, filepath, eigen_df=eigen_df)

        results.append(DatFileModalResult(
            source_file=filepath,
            step_label=f"step_{idx}",
            eigen_df=eigen_df,
            eff_mass_df=eff_mass_df,
            total_eff_mass=total_eff_mass,
            model_mass_inertia=model_mass_inertia,
        ))

    return results


def parse_dat_batch(pattern_or_paths: str | list[str]) -> list[DatFileModalResult]:
    """Birden fazla .dat dosyasini (glob pattern veya path listesi) batch parse eder."""
    if isinstance(pattern_or_paths, str):
        paths = sorted(glob.glob(pattern_or_paths))
        if not paths:
            raise ParseError(f"Glob pattern hicbir dosyayla eslesmedi: {pattern_or_paths!r}")
    else:
        paths = pattern_or_paths

    all_results: list[DatFileModalResult] = []
    for p in paths:
        all_results.extend(parse_dat_file(p))
    return all_results


# ============================================================================
# 6. MODAL YETERLILIK KONTROLU (mass/inertia capture ratio) — HER SEYDEN ONCE
# ============================================================================

def compute_capture_ratios(result: DatFileModalResult, threshold_pct: float = 90.0) -> pd.DataFrame:
    """
    mass_capture_ratio_X/Y/Z ve inertia_capture_ratio_RX/RY/RZ hesaplar.
    Modelin gercek kutle/atalet bilgisi yoksa NaN + uyari doner.
    """
    rows = []
    mmi = result.model_mass_inertia
    for direction in ALL_DIRECTIONS:
        total_eff = result.total_eff_mass.get(direction, np.nan)
        if mmi is None:
            denom = np.nan
        elif direction in DIRECTIONS:
            denom = mmi.total_mass_kg
        else:
            denom = mmi.inertia_origin.get(direction, np.nan)

        ratio_pct = (total_eff / denom * 100.0) if (denom not in (0, None) and not np.isnan(denom)) else np.nan
        label = "YETERSIZ (%90 alti)" if (not np.isnan(ratio_pct) and ratio_pct < threshold_pct) else (
            "YETERLI" if not np.isnan(ratio_pct) else "HESAPLANAMADI"
        )
        rows.append({
            "yon": direction,
            "total_effective": total_eff,
            "referans_deger": denom,
            "oran_%": round(ratio_pct, 2) if not np.isnan(ratio_pct) else np.nan,
            "durum": label,
        })

    df = pd.DataFrame(rows)
    print(f"\n{'='*70}\n"
          f"MODAL YETERLILIK KONTROLU — Efektif Kutle/Atalet Yakalama Oranlari (%)\n"
          f"[{result.source_file} / {result.step_label}]\n{'='*70}")
    print(df.to_string(index=False))
    if (df["durum"] == "YETERSIZ (%90 alti)").any():
        print(">>> UYARI: Bir veya daha fazla yonde modal kesme (mode truncation) "
              "yetersiz — Campbell diyagrami yorumlanmadan once ek mod cikartilmasi "
              "degerlendirilmelidir.")
    print(f"{'='*70}\n")
    return df


# ============================================================================
# 7. MOD BAZLI EFFECTIVE MASS RATIO
# ============================================================================

def compute_effective_mass_ratio(result: DatFileModalResult) -> pd.DataFrame:
    """
    Her mod icin effective_mass_ratio_X/Y/Z = eff_mass_component / total_effective_mass_(yon)
    hesaplar ve eff_mass_df ile birlestirilmis bir DataFrame doner.
    Ayrica dogrulama: her yon icin sum(ratio) <= 1.0 olmali (aksi halde parsing hatasi
    isareti).
    """
    df = result.eff_mass_df.copy()
    for direction in DIRECTIONS:
        total = result.total_eff_mass.get(direction, np.nan)
        if not total or np.isnan(total) or total == 0:
            df[f"eff_mass_ratio_{direction}"] = np.nan
            continue
        df[f"eff_mass_ratio_{direction}"] = df[direction] / total

    for direction in DIRECTIONS:
        col = f"eff_mass_ratio_{direction}"
        if col in df.columns:
            total_ratio = df[col].sum(skipna=True)
            if total_ratio > 1.0 + 1e-3:
                warnings.warn(
                    f"[{result.source_file}/{result.step_label}] PARSING VALIDASYON UYARISI: "
                    f"{direction} yonu icin sum(effective_mass_ratio) = {total_ratio:.4f} > 1.0. "
                    f"Bu, TOTAL EFFECTIVE MASS degerinin yanlis okundugunu veya mod satirlarinin "
                    f"hatali parse edildigini gosterebilir — sonuclari gorsel kontrole gerek "
                    f"kalmadan supheyle degerlendirin."
                )
    return df


# ============================================================================
# 8. SICAKLIK OLCEKLEME
# ============================================================================

def apply_temperature_scaling(df: pd.DataFrame, temp_coefficient: float, freq_col: str = "freq_hz") -> pd.DataFrame:
    """f_scaled = f_original * temp_coefficient. Katsayi disaridan verilir, koda gomulmez."""
    out = df.copy()
    out[f"{freq_col}_scaled"] = out[freq_col] * temp_coefficient
    return out


# ============================================================================
# 9. ORDER LINES VE REZONANS KESISIMLERI
# ============================================================================

def generate_order_lines(rpm_min: float, rpm_max: float, rpm_step: float,
                          order_list: list[float]) -> dict[float, pd.DataFrame]:
    """Her order icin excitation_freq(Hz) = order * rpm / 60 dogrusunu uretir."""
    rpm_range = np.arange(rpm_min, rpm_max + rpm_step / 2, rpm_step)
    order_lines = {}
    for order in order_list:
        freq_hz = order * rpm_range / 60.0
        order_lines[order] = pd.DataFrame({"rpm": rpm_range, "freq_hz": freq_hz})
    return order_lines


def compute_mode_comparison(
    scaled_df_1: pd.DataFrame,
    scaled_df_2: pd.DataFrame,
    freq_col: str = "freq_hz_scaled",
    label_1: str = "Dosya 1",
    label_2: str = "Dosya 2",
) -> pd.DataFrame:
    """
    Iki analiz sonucunun (orn. tasarim degisikligi ONCESI/SONRASI) dogal mod
    frekanslarini karsilastirir — 'karsilastirma (diff) modu'.

    Eslestirme MODE_NO SIRASINA GOREDIR (basit ve deterministik): 1. dosyanin
    1. modu, 2. dosyanin 1. moduyla karsilastirilir, vb. Bu, cogu durumda
    doğrudur (mod sayisi ve sirasi degismediyse), ANCAK tasarim degisikligi
    modlarin sirasini fiilen degistirdiyse (orn. eskiden 3. sirada olan bir
    mod artik 2. sirada beliriyorsa) YANILTICI olabilir — sonuclari
    yorumlarken bu sinirlamayi goz onunde bulundurun.

    Doner: mode_no, freq_<label_1>, freq_<label_2>, fark_hz, fark_%, yon
    """
    df1 = scaled_df_1[["mode_no", freq_col]].rename(columns={freq_col: "freq_1"})
    df2 = scaled_df_2[["mode_no", freq_col]].rename(columns={freq_col: "freq_2"})
    merged = pd.merge(df1, df2, on="mode_no", how="outer").sort_values("mode_no").reset_index(drop=True)

    merged["fark_hz"] = merged["freq_2"] - merged["freq_1"]
    merged["fark_%"] = np.where(
        merged["freq_1"].notna() & (merged["freq_1"] != 0),
        (merged["fark_hz"] / merged["freq_1"] * 100.0),
        np.nan,
    )

    def _yon(row) -> str:
        if pd.isna(row["freq_1"]) or pd.isna(row["freq_2"]):
            return "Eslesme yok"
        if row["fark_hz"] > 1e-9:
            return "Artti"
        if row["fark_hz"] < -1e-9:
            return "Azaldi"
        return "Degismedi"

    merged["yon"] = merged.apply(_yon, axis=1)
    merged["freq_1"] = merged["freq_1"].round(3)
    merged["freq_2"] = merged["freq_2"].round(3)
    merged["fark_hz"] = merged["fark_hz"].round(3)
    merged["fark_%"] = merged["fark_%"].round(2)

    merged = merged.rename(columns={
        "freq_1": f"Frekans_{label_1} (Hz)",
        "freq_2": f"Frekans_{label_2} (Hz)",
    })
    return merged


def find_resonance_crossings(mode_freqs: pd.DataFrame, order_lines: dict[float, pd.DataFrame],
                              freq_col: str = "freq_hz_scaled",
                              tolerance_pct: float = 2.0) -> pd.DataFrame:
    """
    Mod frekansi (sabit, RPM'den bagimsiz varsayilir) ile her order cizgisinin
    kesistigi RPM noktalarini tespit eder. Tolerans: order cizgisi frekansinin
    mod frekansina gore % sapmasi.
    """
    crossings = []
    for _, mode_row in mode_freqs.iterrows():
        f_mode = mode_row[freq_col]
        if pd.isna(f_mode) or f_mode <= 0:
            continue
        for order, line_df in order_lines.items():
            diffs_pct = np.abs(line_df["freq_hz"] - f_mode) / f_mode * 100.0
            idx_min = diffs_pct.idxmin()
            if diffs_pct.loc[idx_min] <= tolerance_pct:
                crossings.append({
                    "mode_no": int(mode_row["mode_no"]),
                    "mode_freq_hz": f_mode,
                    "order": order,
                    "rpm_kritik": float(line_df["rpm"].loc[idx_min]),
                    "sapma_%": round(float(diffs_pct.loc[idx_min]), 3),
                })
    result_df = pd.DataFrame(crossings)
    if not result_df.empty:
        result_df = result_df.sort_values(["rpm_kritik", "mode_no"]).reset_index(drop=True)
    return result_df


# ============================================================================
# 9b. SAFETY FACTOR (HAYALI FREKANS BANDI) KRITIK BOLGE TESPITI
# ============================================================================

def find_safety_critical_bands(
    mode_freqs: pd.DataFrame,
    order_lines: dict[float, pd.DataFrame],
    safety_factor: float,
    rpm_min: float,
    rpm_max: float,
    freq_col: str = "freq_hz_scaled",
    critical_rpm_range: Optional[tuple[float, float]] = None,
) -> list[dict]:
    """
    Her GOSTERILEN dogal mod icin frekans ekseninde f_mode*(1 ± safety_factor)
    araligini (hayali/safety-margin bandi) hesaplar. Bu, gercek mod frekansindan
    AYRI bir kavramdir — mod cizgisiyle karistirilmamasi icin ayri linestyle/renk
    ile cizilir (bkz. plot_campbell_diagram).

    critical_rpm_range verilirse (kritik RPM tanimi aktifse), "kritik bolge"
    sadece bu RPM penceresi (rpm_crit_min..rpm_crit_max) ile kesisen bantlar
    icin isaretlenir ve dikdortgenin dusey (RPM) uzanimi da bu pencereyle
    sinirlanir — yani artik butun RPM Tanimi araligini degil, sadece
    kullanicinin belirttigi kritik RPM penceresini kapsar (refine edilmis
    davranis). critical_rpm_range verilmezse eski davranis korunur: kesisim
    kontrolu ve dikdortgen yuksekligi tum (rpm_min..rpm_max) araligini kapsar.

    safety_factor: orn. 0.15 -> ±%15 marj.
    """
    if critical_rpm_range is not None:
        window_min, window_max = critical_rpm_range
        if window_min > window_max:
            window_min, window_max = window_max, window_min
    else:
        window_min, window_max = rpm_min, rpm_max

    bands = []
    for _, row in mode_freqs.iterrows():
        f = row[freq_col]
        if pd.isna(f) or f <= 0:
            continue
        f_low = f * (1.0 - safety_factor)
        f_high = f * (1.0 + safety_factor)

        hits = []
        for order, line_df in order_lines.items():
            if order == 0:
                continue
            rpm_a = 60.0 * f_low / order
            rpm_b = 60.0 * f_high / order
            band_rpm_min, band_rpm_max = (rpm_a, rpm_b) if rpm_a <= rpm_b else (rpm_b, rpm_a)
            overlap_min = max(band_rpm_min, window_min)
            overlap_max = min(band_rpm_max, window_max)
            if overlap_min <= overlap_max:
                hits.append({"order": order, "rpm_start": overlap_min, "rpm_end": overlap_max})

        bands.append({
            "mode_no": int(row["mode_no"]),
            "f_mode": f,
            "f_low": f_low,
            "f_high": f_high,
            "hits": hits,
            "critical": len(hits) > 0,
            "zone_rpm_min": window_min,
            "zone_rpm_max": window_max,
        })
    return bands


def find_resonance_rpm_critical_zones(
    crossings: pd.DataFrame,
    freq_margin_factor: float,
    rpm_margin_pct: float,
) -> list[dict]:
    """
    Bolum 9b'deki (mod-frekansi merkezli) safety bandindan FARKLI, ikinci bir
    opsiyonel mekanizma: her TESPIT EDILMIS rezonans kesisimi (crossings —
    yani kirmizi daire ile isaretlenen order/mod kesisim noktalari) icin,
    kesisimin RPM degeri (rpm_kritik) etrafinda kullanicinin girdigi yuzdeye
    (rpm_margin_pct) gore "hayali" RPM sinirlari hesaplar:
        rpm_low  = rpm_kritik * (1 - rpm_margin_pct/100)
        rpm_high = rpm_kritik * (1 + rpm_margin_pct/100)

    Bu iki hayali RPM siniri arasinda kalan bolge, kesisimin ait oldugu mod
    frekansi etrafinda freq_margin_factor genislikli bir bantla (x ekseni)
    sinirlanarak kirmizi saydam dikdortgen olarak isaretlenir.

    freq_margin_factor: bandin frekans (x ekseni) genisligini belirler — GUI
    tarafinda safety factor katsayisiyla ayni deger kullanilir (ayrica bir
    girdi istenmez).
    rpm_margin_pct: orn. 15 -> ±%15 RPM marji.
    """
    zones: list[dict] = []
    if crossings is None or crossings.empty:
        return zones

    p = rpm_margin_pct / 100.0
    for _, row in crossings.iterrows():
        f_mode = row["mode_freq_hz"]
        rpm_k = row["rpm_kritik"]
        if pd.isna(f_mode) or pd.isna(rpm_k) or rpm_k <= 0 or f_mode <= 0:
            continue
        rpm_low = rpm_k * (1.0 - p)
        rpm_high = rpm_k * (1.0 + p)
        f_low = f_mode * (1.0 - freq_margin_factor)
        f_high = f_mode * (1.0 + freq_margin_factor)
        zones.append({
            "mode_no": int(row["mode_no"]),
            "order": row["order"],
            "rpm_kritik": float(rpm_k),
            "rpm_low": rpm_low,
            "rpm_high": rpm_high,
            "f_low": f_low,
            "f_high": f_high,
        })
    return zones


# ============================================================================
# 9c. DISLI KACINMA FREKANSI (GMF) VE MODULASYON (YAN BANT) HESAPLARI
# ============================================================================
#
# Bu bolum, mevcut hicbir hesaplamayi/davranisi degistirmez — TAMAMEN OPSIYONEL
# ek bir analiz katmanidir. Amac: dislide "ana tasiyici" (carrier) frekans olan
# Gear Mesh Frequency (GMF = dis sayisi x mil frekansi) etrafinda; mil
# bozukluklari/dis asinmalari (saft frekansinin katlari) ve rulman ariza
# frekanslari (BPFO/BPFI/BSF/FTF) kaynakli modulasyon yan bantlarini hesaplar.
#
# Onemli kinematik gozlem: BPFO/BPFI/BSF/FTF (ve GMF, ve klasik order'lar) hep
# mil donme frekansi (fr = RPM/60) ile DOGRU ORANTILIDIR — yani her biri sabit
# bir "order" (carpan) ile ifade edilebilir. Bu sayede modulasyon/yan bant
# cizgileri de mevcut order-line altyapisiyla (rpm, freq_hz) AYNI formatta
# uretilip dogrudan cizilebilir ve kesisim tespitine sokulabilir.

def compute_bearing_fault_orders(
    num_balls: int,
    ball_diameter: float,
    pitch_diameter: float,
    contact_angle_deg: float = 0.0,
) -> dict[str, float]:
    """
    Standart bilyali rulman kinematik formulleriyle, karakteristik ariza
    frekanslarini MIL FREKANSINA ORANLA (yani "order" olarak) hesaplar:
        FTF  (Fundamental Train / kafes frekansi)
        BPFO (Ball Pass Frequency Outer race — dis bilezik)
        BPFI (Ball Pass Frequency Inner race — ic bilezik)
        BSF  (Ball Spin Frequency — bilye donus frekansi)

    Tum formuller fr = RPM/60 ile DOGRU ORANTILI oldugundan sonuc, RPM'den
    bagimsiz sabit birer carpan (order) olarak doner; gercek frekans (Hz) =
    order * (RPM/60). ball_diameter ve pitch_diameter ayni birimde olmalidir
    (orn. ikisi de mm) — oran alindigi icin birim sadece tutarli olmalidir.

    contact_angle_deg: rulmanin temas acisi (derece); saf radyal bilyali
    rulmanlarda 0 kabul edilir.
    """
    if num_balls <= 0:
        raise ValueError("Bilye sayisi (num_balls) sifirdan buyuk olmalidir.")
    if ball_diameter <= 0 or pitch_diameter <= 0:
        raise ValueError("Bilye capi ve kafes (pitch) capi sifirdan buyuk olmalidir.")

    phi = math.radians(contact_angle_deg)
    r = ball_diameter / pitch_diameter
    cos_term = r * math.cos(phi)

    ftf_order = 0.5 * (1.0 - cos_term)
    bpfo_order = (num_balls / 2.0) * (1.0 - cos_term)
    bpfi_order = (num_balls / 2.0) * (1.0 + cos_term)
    bsf_order = (pitch_diameter / (2.0 * ball_diameter)) * (1.0 - cos_term ** 2)

    return {"FTF": ftf_order, "BPFO": bpfo_order, "BPFI": bpfi_order, "BSF": bsf_order}


def generate_modulation_lines(
    rpm_min: float,
    rpm_max: float,
    rpm_step: float,
    num_teeth: int,
    shaft_sideband_count: int = 0,
    bearing_orders: Optional[dict[str, float]] = None,
    bearing_sideband_count: int = 0,
) -> dict[str, pd.DataFrame]:
    """
    GMF (ana tasiyici) ve modulasyon/yan bant cizgilerini, order_lines ile
    AYNI formatta (rpm, freq_hz sutunlu DataFrame) uretir; boylece mevcut
    order-line altyapisi (cizim, kesisim tespiti) degistirilmeden yeniden
    kullanilabilir.

    Uretilen anahtarlar:
      "GMF"                 -> ana tasiyici frekans (dis_sayisi x fr)
      "GMF-n" / "GMF+n"     -> mil/dis-asinmasi kaynakli yan bantlar (Z±n)
      "<BEARING_ADI>"       -> rulman ariza frekansi (orn. "BPFO"), tek basina
      "GMF-n(<BEARING_ADI>)" / "GMF+n(<BEARING_ADI>)"
                            -> rulman kaynakli GMF yan bantlari

    num_teeth: dislinin dis sayisi (GMF = num_teeth x RPM/60).
    shaft_sideband_count: GMF etrafinda mil frekansinin katlari (n=1..N)
        kadar yan bant cifti cizilir (eksantriklik/hizalama bozuklugu/dis
        asinmasi tipik olarak burada gorulur).
    bearing_orders: compute_bearing_fault_orders() ciktisi (opsiyonel).
    bearing_sideband_count: her rulman ariza frekansi icin GMF etrafinda
        kac yan bant cifti cizilecegi (0 = rulman yan bandi cizilmez, sadece
        rulman frekanslari tek basina cizilir).
    """
    if num_teeth <= 0:
        raise ValueError("Dis sayisi (num_teeth) sifirdan buyuk olmalidir.")

    lines: dict[str, pd.DataFrame] = {}
    rpm_range = np.arange(rpm_min, rpm_max + rpm_step / 2, rpm_step)

    def _order_line(order: float) -> pd.DataFrame:
        return pd.DataFrame({"rpm": rpm_range, "freq_hz": order * rpm_range / 60.0})

    lines["GMF"] = _order_line(float(num_teeth))

    for n in range(1, shaft_sideband_count + 1):
        lines[f"GMF-{n}"] = _order_line(num_teeth - n)
        lines[f"GMF+{n}"] = _order_line(num_teeth + n)

    if bearing_orders:
        for name, order in bearing_orders.items():
            lines[name] = _order_line(order)
            for n in range(1, bearing_sideband_count + 1):
                lines[f"GMF-{n}({name})"] = _order_line(num_teeth - n * order)
                lines[f"GMF+{n}({name})"] = _order_line(num_teeth + n * order)

    return lines


# ============================================================================
# 10. CAMPBELL DIYAGRAMI GORSELLESTIRME
# ============================================================================

# Sabit gorsel stil (tum dogal mod cizgileri ve tum order cizgileri kendi
# icinde AYNI renk/kalinlik/stil kullanir — mod sayisina veya order'a gore
# degismez):
_MODE_LINE_COLOR = "#1565C0"       # tum dogal mod cizgileri icin tek renk
_MODE_LINE_WIDTH = 2.0             # tum dogal mod cizgileri icin tek kalinlik
_ORDER_LINE_COLOR = "#E65100"      # tum order cizgileri icin tek renk
_ORDER_LINE_WIDTH = 1.6            # tum order cizgileri icin tek kalinlik (duz line)
_SAFETY_LINE_COLOR = "#757575"     # hayali (safety-margin) frekans cizgileri
_CRITICAL_ZONE_COLOR = "#D32F2F"   # kritik/tehlikeli bolge dolgu rengi
_CROSSING_COLOR = "#D32F2F"        # rezonans kesisim noktalari
_CRITICAL_RPM_LINE_COLOR = "#6A1B9A"    # kritik RPM min/max yatay referans cizgileri
_RESONANCE_RPM_LINE_COLOR = "#00796B"   # rezonans-bazli hayali RPM marji cizgileri

# Modulasyon/yan bant analizi (dislide GMF + rulman ariza frekanslari) icin
# ayri, birbirinden ayirt edilebilir renkler:
_GMF_COLOR = "#AD1457"                  # ana tasiyici (Gear Mesh Frequency)
_SHAFT_SIDEBAND_COLOR = "#F06292"       # saft/dis-asinmasi kaynakli GMF yan bantlari
_BEARING_COLORS = {                     # her rulman ariza frekansi icin ayri renk
    "BPFO": "#2E7D32",
    "BPFI": "#F9A825",
    "BSF": "#5D4037",
    "FTF": "#37474F",
}
_BEARING_SIDEBAND_COLOR = "#9E9D24"     # rulman kaynakli GMF yan bantlari (ortak)

# GUI'deki "Cizgi Gorunumu" panelinde kullanicinin renk/tip degistirebilecegi
# kategoriler: (dahili_anahtar, gosterim_adi, varsayilan_renk, varsayilan_linestyle)
# varsayilan_linestyle None ise (orn. kesisim isareti bir marker'dir, cizgi
# degildir) panelde tip secici gosterilmez, sadece renk secilebilir.
_STYLE_CATEGORIES = [
    # (anahtar, gosterim_adi, varsayilan_renk, varsayilan_linestyle, varsayilan_linewidth)
    ("mode", "Dogal mod", _MODE_LINE_COLOR, "-", _MODE_LINE_WIDTH),
    ("order", "Order cizgisi", _ORDER_LINE_COLOR, "-", _ORDER_LINE_WIDTH),
    ("safety", "Safety bandi", _SAFETY_LINE_COLOR, ":", 1.0),
    ("critical_rpm", "Kritik RPM", _CRITICAL_RPM_LINE_COLOR, "--", 1.4),
    ("resonance_rpm", "Rezonans RPM marji", _RESONANCE_RPM_LINE_COLOR, ":", 1.0),
    ("gmf", "GMF", _GMF_COLOR, "-", 2.0),
    ("shaft_sideband", "Saft yan bantlari", _SHAFT_SIDEBAND_COLOR, "--", 0.9),
    ("BPFO", "BPFO", _BEARING_COLORS["BPFO"], "-", 1.3),
    ("BPFI", "BPFI", _BEARING_COLORS["BPFI"], "-", 1.3),
    ("BSF", "BSF", _BEARING_COLORS["BSF"], "-", 1.3),
    ("FTF", "FTF", _BEARING_COLORS["FTF"], "-", 1.3),
    ("bearing_sideband", "Rulman yan bantlari", _BEARING_SIDEBAND_COLOR, ":", 0.9),
    ("crossing", "Kesisim isareti", _CROSSING_COLOR, None, 1.6),
]

_LINESTYLE_LABEL_TO_CODE = {
    "Duz": "-",
    "Kesikli": "--",
    "Noktali": ":",
    "Nokta-Cizgi": "-.",
}
_LINESTYLE_CODE_TO_LABEL = {v: k for k, v in _LINESTYLE_LABEL_TO_CODE.items()}

# Cizgi kalinligi secenekleri: her kategori kendi varsayilan kalinligina
# GORE olceklenir (Orta = kategorinin ozgun varsayilani, degisiklik olmaz;
# Ince/Kalin bu degerin belirli bir oraninda hesaplanir) — boylece hicbir
# kategori kullanicidan dokunulmadan gorsel olarak degismez.
_LINEWIDTH_LABELS = ["Ince", "Orta", "Kalin"]
_LINEWIDTH_SCALE = {"Ince": 0.6, "Orta": 1.0, "Kalin": 1.6}

# Birden fazla .dat dosyasi TEK grafikte birlestirildiginde, her dosyanin
# dogal mod cizgilerini birbirinden ayirt etmek icin kullanilan varsayilan
# renk paleti (dosya sayisi palet uzunlugunu asarsa basa donup tekrar kullanilir).
_MODE_FILE_PALETTE = [
    "#1565C0", "#2E7D32", "#AD1457", "#F9A825", "#6A1B9A",
    "#00838F", "#BF360C", "#5D4037", "#37474F", "#9E9D24",
]


def plot_campbell_diagram(
    mode_freqs: pd.DataFrame,
    order_lines: dict[float, pd.DataFrame],
    crossings: pd.DataFrame,
    rpm_min: float,
    rpm_max: float,
    capture_ratio_df: Optional[pd.DataFrame] = None,
    freq_col: str = "freq_hz_scaled",
    title: str = "Campbell Diyagrami",
    safety_enabled: bool = False,
    safety_factor: float = 0.15,
    critical_rpm_range: Optional[tuple[float, float]] = None,
    resonance_rpm_margin_enabled: bool = False,
    resonance_rpm_margin_pct: float = 15.0,
    modulation_lines: Optional[dict[str, pd.DataFrame]] = None,
    line_styles: Optional[dict[str, dict]] = None,
    legend_bbox_to_anchor: Optional[tuple] = None,
    capture_box_xy: Optional[tuple] = None,
    x_axis_label: str = "Frekans [Hz]",
    y_axis_label: str = "RPM",
    axis_label_fontsize: float = 11.0,
    axis_tick_fontsize: float = 9.0,
    axis_font_family: Optional[str] = None,
    x_axis_color: Optional[str] = None,
    y_axis_color: Optional[str] = None,
    x_axis_fontsize: Optional[float] = None,
    y_axis_fontsize: Optional[float] = None,
    x_axis_font_family: Optional[str] = None,
    y_axis_font_family: Optional[str] = None,
    x_tick_interval: Optional[float] = None,
    y_tick_interval: Optional[float] = None,
    save_path_png: Optional[str] = None,
    save_path_pdf: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    X: Frekans (Hz), Y: RPM.

    - Dogal mod cizgileri: TUMU ayni renk/kalinlik (dikey, sabit frekans).
      Her modun frekans degeri, x ekseninde ayrica tik/etiket olarak gosterilir.
    - Order cizgileri: TUMU ayni renk, duz (solid) cizgi, "NX" etiketli.
    - Rezonans kesisimleri: tumu ayni isaretle (kirmizi icibos daire).
    - Safety factor (opsiyonel): her gosterilen mod icin f_mode*(1±safety_factor)
      araliginda ince noktali "hayali" sinir cizgileri; bu bant icinde bir order
      cizgisiyle kesisim varsa saydam kirmizi dikdortgen ile kritik bolge olarak
      vurgulanir. Gercek mod cizgisiyle KARISTIRILMAMASI icin ayri renk/stil
      kullanilir.
    - Kritik RPM tanimi (opsiyonel): rpm_crit_min/rpm_crit_max icin yatay
      referans cizgileri cizilir. Safety factor da aktifse, kritik bolge
      dikdortgenleri artik TUM RPM Tanimi araligini degil, sadece bu kritik
      RPM penceresini kapsayacak sekilde refine edilir.
    - Rezonans RPM marji (opsiyonel, ayri bir mekanizma): her TESPIT EDILEN
      rezonans kesisiminin (kirmizi daire) RPM degeri etrafinda kullanicinin
      girdigi yuzdeye gore hayali RPM sinirlari cizilir; bu sinirlar arasinda
      kalan bolge (kesisimin ait oldugu mod frekansi bandiyla sinirli) yine
      kirmizi saydam dikdortgen ile kritik bolge olarak isaretlenir. Yukaridaki
      "Kritik RPM tanimi" tek bir GLOBAL pencereyken, bu ozellik HER kesisim
      icin AYRI VE YEREL bir RPM penceresi olusturur.
    - Legend: surukleyip konumu degistirilebilir (draggable) VE bir ogeye
      tiklayarak o kategoriyi (mod cizgileri / order cizgileri / safety /
      kritik bolge / kritik RPM cizgileri / rezonans RPM marji / GMF /
      saft yan bantlari / rulman frekanslari / rulman yan bantlari /
      rezonans kesisimleri) gorunur/gizli yapabilirsiniz.
    - Modulasyon analizi (opsiyonel, modulation_lines ile verilir): dislide
      ana tasiyici olan Gear Mesh Frequency (GMF) ile, mil/dis-asinmasi ve
      rulman ariza frekanslari (BPFO/BPFI/BSF/FTF) kaynakli GMF yan bantlari
      order-cizgisi mantigiyla (RPM'e dogru orantili) cizilir.
    - Fare imleci grafik uzerindeyken alt arac cubugunda (NavigationToolbar2Tk)
      anlik Frekans/RPM degerleri okunur (format_coord ozellestirildi).
    - line_styles (opsiyonel): her cizgi kategorisinin rengini/tipini
      degistirmek icin {"kategori": {"color": "#RRGGBB", "linestyle": "-"}}
      seklinde bir sozluk verilebilir; verilmeyen kategoriler/anahtarlar
      varsayilan (mevcut) gorunumde kalir.
    - x_axis_label/y_axis_label: Frekans/RPM eksen basliklarinin metni
      serbestce degistirilebilir. axis_label_fontsize (eksen basligi),
      axis_tick_fontsize (eksen uzerindeki sayilar) ve axis_font_family
      (yazi tipi ailesi, orn. "Arial") ile fontlar ozellestirilebilir.
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    # --- Renk/tip ayarlari: varsayilanlar + kullanicinin line_styles ile
    #     verdigi ozellestirmeler (verilmeyenler mevcut varsayilanda kalir) ---
    _resolved_styles: dict[str, dict] = {
        "mode": {"color": _MODE_LINE_COLOR, "linestyle": "-", "linewidth": _MODE_LINE_WIDTH},
        "order": {"color": _ORDER_LINE_COLOR, "linestyle": "-", "linewidth": _ORDER_LINE_WIDTH},
        "safety": {"color": _SAFETY_LINE_COLOR, "linestyle": ":", "linewidth": 1.0},
        "critical_rpm": {"color": _CRITICAL_RPM_LINE_COLOR, "linestyle": "--", "linewidth": 1.4},
        "resonance_rpm": {"color": _RESONANCE_RPM_LINE_COLOR, "linestyle": ":", "linewidth": 1.0},
        "gmf": {"color": _GMF_COLOR, "linestyle": "-", "linewidth": 2.0},
        "shaft_sideband": {"color": _SHAFT_SIDEBAND_COLOR, "linestyle": "--", "linewidth": 0.9},
        "BPFO": {"color": _BEARING_COLORS["BPFO"], "linestyle": "-", "linewidth": 1.3},
        "BPFI": {"color": _BEARING_COLORS["BPFI"], "linestyle": "-", "linewidth": 1.3},
        "BSF": {"color": _BEARING_COLORS["BSF"], "linestyle": "-", "linewidth": 1.3},
        "FTF": {"color": _BEARING_COLORS["FTF"], "linestyle": "-", "linewidth": 1.3},
        "bearing_sideband": {"color": _BEARING_SIDEBAND_COLOR, "linestyle": ":", "linewidth": 0.9},
        "crossing": {"color": None, "linewidth": 1.6},  # None = kesistigi modun rengini kullan (varsayilan)
    }
    if line_styles:
        for _key, _override in line_styles.items():
            if _key in _resolved_styles and _override:
                _resolved_styles[_key].update({k: v for k, v in _override.items() if v is not None})

    # Legend-tiklamasiyla goster/gizle icin kategori -> artist listesi haritasi
    category_artists: dict[str, list] = {}

    # --- Dogal mod cizgileri (dikey; TEK dosyada hepsi ayni renk/kalinlik;
    #     BIRDEN FAZLA dosya TEK grafikte birlestirildiyse her dosya kendi
    #     rengiyle ayirt edilir — kalinlik/stil yine ortak kalir) ---
    mode_freq_values: list[float] = []
    mode_artists: list = []          # tek-dosya modunda kullanilan ortak liste
    mode_artists_by_file: dict[str, list] = {}   # cok-dosya modunda dosya basina liste
    file_tag_labels: dict[str, str] = {}         # tag -> ilk gorulen source_label (legend icin)

    has_file_tags = "file_tag" in mode_freqs.columns and mode_freqs["file_tag"].notna().any()
    file_tags_present: list[str] = []
    mode_color_by_tag: dict[str, str] = {}
    mode_display_name_by_tag: dict[str, str] = {}
    if has_file_tags:
        file_tags_present = list(dict.fromkeys(
            t for t in mode_freqs["file_tag"].tolist() if pd.notna(t)
        ))
        _mode_by_file_overrides = (line_styles or {}).get("mode_by_file", {}) or {}
        _mode_display_name_overrides = (line_styles or {}).get("mode_display_names", {}) or {}
        for _i, _tag in enumerate(file_tags_present):
            mode_color_by_tag[_tag] = (
                _mode_by_file_overrides.get(_tag)
                or _MODE_FILE_PALETTE[_i % len(_MODE_FILE_PALETTE)]
            )
            if _mode_display_name_overrides.get(_tag):
                mode_display_name_by_tag[_tag] = _mode_display_name_overrides[_tag]
        if "source_label" in mode_freqs.columns:
            for _tag in file_tags_present:
                _match = mode_freqs.loc[mode_freqs["file_tag"] == _tag, "source_label"]
                if not _match.empty:
                    file_tag_labels[_tag] = str(_match.iloc[0])

    for _, row in mode_freqs.iterrows():
        f = row[freq_col]
        if pd.isna(f):
            continue
        mode_freq_values.append(float(f))
        _st = _resolved_styles["mode"]
        _tag = row.get("file_tag") if has_file_tags else None
        _color = mode_color_by_tag.get(_tag, _st["color"]) if _tag is not None and pd.notna(_tag) else _st["color"]
        line = ax.axvline(x=f, color=_color, linestyle=_st["linestyle"],
                           linewidth=_st["linewidth"], alpha=0.9, zorder=2)
        if _tag is not None and pd.notna(_tag):
            mode_artists_by_file.setdefault(_tag, []).append(line)
        else:
            mode_artists.append(line)

    if mode_artists_by_file:
        for _tag, _artists in mode_artists_by_file.items():
            category_artists[f"mod_{_tag}"] = _artists
    if mode_artists:
        category_artists["mod"] = mode_artists

    # --- Order cizgileri (diyagonal, hepsi ayni renk, duz cizgi) ---
    order_artists: list = []
    for order, line_df in order_lines.items():
        _st = _resolved_styles["order"]
        (line,) = ax.plot(line_df["freq_hz"], line_df["rpm"], color=_st["color"],
                           linestyle=_st["linestyle"], linewidth=_st["linewidth"], zorder=1)
        last = line_df.iloc[-1]
        txt = ax.text(last["freq_hz"], last["rpm"], f" {order}X", fontsize=8,
                       color=_st["color"], va="center")
        order_artists.extend([line, txt])
    if order_artists:
        category_artists["order"] = order_artists

    # --- Modulasyon/GMF analizi (opsiyonel): GMF, saft yan bantlari, rulman
    #     ariza frekanslari ve rulman kaynakli GMF yan bantlari ---
    if modulation_lines:
        gmf_artists: list = []
        shaft_sb_artists: list = []
        bearing_artists: dict[str, list] = {}
        bearing_sb_artists: list = []

        bearing_sideband_pat = re.compile(r"^GMF[+-]\d+\((.+)\)$")
        shaft_sideband_pat = re.compile(r"^GMF[+-]\d+$")

        for key, line_df in modulation_lines.items():
            if key == "GMF":
                _st = _resolved_styles["gmf"]
                (line,) = ax.plot(line_df["freq_hz"], line_df["rpm"], color=_st["color"],
                                    linestyle=_st["linestyle"], linewidth=_st["linewidth"], zorder=1.1)
                last = line_df.iloc[-1]
                txt = ax.text(last["freq_hz"], last["rpm"], " GMF", fontsize=8,
                               color=_st["color"], va="center", fontweight="bold")
                gmf_artists.extend([line, txt])
                continue

            m_bearing_sb = bearing_sideband_pat.match(key)
            if m_bearing_sb:
                _st = _resolved_styles["bearing_sideband"]
                (line,) = ax.plot(line_df["freq_hz"], line_df["rpm"], color=_st["color"],
                                    linestyle=_st["linestyle"], linewidth=_st["linewidth"], zorder=0.95)
                bearing_sb_artists.append(line)
                continue

            if shaft_sideband_pat.match(key):
                _st = _resolved_styles["shaft_sideband"]
                (line,) = ax.plot(line_df["freq_hz"], line_df["rpm"], color=_st["color"],
                                    linestyle=_st["linestyle"], linewidth=_st["linewidth"], zorder=0.95)
                shaft_sb_artists.append(line)
                continue

            if key in _BEARING_COLORS:
                _st = _resolved_styles[key]
                (line,) = ax.plot(line_df["freq_hz"], line_df["rpm"], color=_st["color"],
                                    linestyle=_st["linestyle"], linewidth=_st["linewidth"], zorder=1.0)
                last = line_df.iloc[-1]
                txt = ax.text(last["freq_hz"], last["rpm"], f" {key}", fontsize=7.5,
                               color=_st["color"], va="center")
                bearing_artists.setdefault(key, []).extend([line, txt])
                continue

        if gmf_artists:
            category_artists["gmf"] = gmf_artists
        if shaft_sb_artists:
            category_artists["shaft_sidebands"] = shaft_sb_artists
        for bname, artists in bearing_artists.items():
            category_artists[f"bearing_{bname}"] = artists
        if bearing_sb_artists:
            category_artists["bearing_sidebands"] = bearing_sb_artists

    # --- Safety factor: hayali frekans bandi + kritik bolge ---
    safety_line_artists: list = []
    critical_patch_artists: list = []
    if safety_enabled and mode_freq_values:
        safety_bands = find_safety_critical_bands(
            mode_freqs, order_lines, safety_factor, rpm_min, rpm_max,
            freq_col=freq_col, critical_rpm_range=critical_rpm_range,
        )
        for b in safety_bands:
            _st = _resolved_styles["safety"]
            l1 = ax.axvline(b["f_low"], color=_st["color"], linewidth=_st["linewidth"],
                             linestyle=_st["linestyle"], zorder=1.5)
            l2 = ax.axvline(b["f_high"], color=_st["color"], linewidth=_st["linewidth"],
                             linestyle=_st["linestyle"], zorder=1.5)
            safety_line_artists.extend([l1, l2])
            if b["critical"]:
                rect = mpatches.Rectangle(
                    (b["f_low"], b["zone_rpm_min"]),
                    b["f_high"] - b["f_low"],
                    b["zone_rpm_max"] - b["zone_rpm_min"],
                    facecolor=_CRITICAL_ZONE_COLOR, edgecolor="none", alpha=0.22, zorder=0.5,
                )
                ax.add_patch(rect)
                critical_patch_artists.append(rect)
    if safety_line_artists:
        category_artists["safety"] = safety_line_artists
    if critical_patch_artists:
        category_artists["critical"] = critical_patch_artists

    # --- Kritik RPM tanimi: yatay referans cizgileri ---
    critical_rpm_artists: list = []
    if critical_rpm_range is not None:
        crit_min, crit_max = critical_rpm_range
        if crit_min > crit_max:
            crit_min, crit_max = crit_max, crit_min
        l1 = ax.axhline(crit_min, color=_resolved_styles["critical_rpm"]["color"],
                         linewidth=_resolved_styles["critical_rpm"]["linewidth"],
                         linestyle=_resolved_styles["critical_rpm"]["linestyle"], zorder=1.3)
        l2 = ax.axhline(crit_max, color=_resolved_styles["critical_rpm"]["color"],
                         linewidth=_resolved_styles["critical_rpm"]["linewidth"],
                         linestyle=_resolved_styles["critical_rpm"]["linestyle"], zorder=1.3)
        critical_rpm_artists.extend([l1, l2])
    if critical_rpm_artists:
        category_artists["critical_rpm"] = critical_rpm_artists

    # --- Rezonans kesisim noktalari ---
    # Varsayilan: her kesisim, KESISTIGI DOGAL MODUN rengiyle boyanir (mod
    # cizgisiyle ayni renk — birlestirilmis modda dosyaya gore degisir).
    # Kullanici "Kesisim isareti" rengini elle secerse (line_styles["crossing"]
    # ["color"] doluysa), TUM kesisimler o sabit renkte gosterilir (eski
    # davranis) — boylece hem otomatik eslesme hem manuel gecersiz kilma
    # aynı anda desteklenir.
    crossing_artists: list = []
    if crossings is not None and not crossings.empty:
        _crossing_color_override = _resolved_styles["crossing"].get("color")
        _label_to_tag = {v: k for k, v in file_tag_labels.items()} if file_tag_labels else {}

        def _crossing_point_color(row) -> str:
            if _crossing_color_override:
                return _crossing_color_override
            if has_file_tags and "source_label" in crossings.columns:
                _tag = _label_to_tag.get(row.get("source_label"))
                if _tag is not None:
                    return mode_color_by_tag.get(_tag, _resolved_styles["mode"]["color"])
            return _resolved_styles["mode"]["color"]

        _point_colors = [_crossing_point_color(_row) for _, _row in crossings.iterrows()]

        scatter = ax.scatter(crossings["mode_freq_hz"], crossings["rpm_kritik"],
                              facecolors="none", edgecolors=_point_colors,
                              s=90, linewidths=_resolved_styles["crossing"].get("linewidth", 1.6), zorder=3)
        crossing_artists.append(scatter)
        for (_, c), _pc in zip(crossings.iterrows(), _point_colors):
            ann = ax.annotate(f"{c['rpm_kritik']:.0f} rpm", (c["mode_freq_hz"], c["rpm_kritik"]),
                               textcoords="offset points", xytext=(6, 6), fontsize=7,
                               color=_pc)
            crossing_artists.append(ann)
    if crossing_artists:
        category_artists["crossing"] = crossing_artists

    # --- Rezonans RPM marji (opsiyonel, kesisim-bazli yerel RPM bandi) ---
    resonance_rpm_artists: list = []
    if resonance_rpm_margin_enabled and crossings is not None and not crossings.empty:
        rpm_zones = find_resonance_rpm_critical_zones(
            crossings, freq_margin_factor=safety_factor, rpm_margin_pct=resonance_rpm_margin_pct
        )
        for z in rpm_zones:
            _st = _resolved_styles["resonance_rpm"]
            hl1 = ax.axhline(z["rpm_low"], color=_st["color"],
                              linewidth=_st["linewidth"], linestyle=_st["linestyle"], zorder=1.4)
            hl2 = ax.axhline(z["rpm_high"], color=_st["color"],
                              linewidth=_st["linewidth"], linestyle=_st["linestyle"], zorder=1.4)
            t1 = ax.text(0, z["rpm_low"], f"{z['rpm_low']:.0f}", color="red", fontsize=6,
                         va="bottom", ha="left", zorder=1.6)
            t2 = ax.text(0, z["rpm_high"], f"{z['rpm_high']:.0f}", color="red", fontsize=6,
                         va="bottom", ha="left", zorder=1.6)
            rect = mpatches.Rectangle(
                (z["f_low"], z["rpm_low"]),
                z["f_high"] - z["f_low"],
                z["rpm_high"] - z["rpm_low"],
                facecolor=_CRITICAL_ZONE_COLOR, edgecolor="none", alpha=0.22, zorder=0.7,
            )
            ax.add_patch(rect)
            resonance_rpm_artists.extend([hl1, hl2, t1, t2, rect])
    if resonance_rpm_artists:
        category_artists["resonance_rpm"] = resonance_rpm_artists

    _x_fontsize = x_axis_fontsize if x_axis_fontsize else axis_label_fontsize
    _y_fontsize = y_axis_fontsize if y_axis_fontsize else axis_label_fontsize
    _x_tick_fontsize = x_axis_fontsize if x_axis_fontsize else axis_tick_fontsize
    _y_tick_fontsize = y_axis_fontsize if y_axis_fontsize else axis_tick_fontsize
    _x_family = x_axis_font_family or axis_font_family
    _y_family = y_axis_font_family or axis_font_family
    _x_color = x_axis_color or "black"
    _y_color = y_axis_color or "black"

    _x_label_kwargs: dict = {"fontsize": _x_fontsize, "color": _x_color}
    _y_label_kwargs: dict = {"fontsize": _y_fontsize, "color": _y_color}
    if _x_family:
        _x_label_kwargs["fontfamily"] = _x_family
    if _y_family:
        _y_label_kwargs["fontfamily"] = _y_family

    ax.set_xlabel(x_axis_label, **_x_label_kwargs)
    ax.set_ylabel(y_axis_label, **_y_label_kwargs)
    ax.set_title(title)
    ax.set_ylim(rpm_min, rpm_max * 1.05)
    ax.set_xlim(left=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.tick_params(axis="x", labelsize=_x_tick_fontsize, colors=_x_color)
    ax.tick_params(axis="y", labelsize=_y_tick_fontsize, colors=_y_color)
    if _x_family:
        for _lbl in ax.get_xticklabels():
            _lbl.set_fontfamily(_x_family)
    if _y_family:
        for _lbl in ax.get_yticklabels():
            _lbl.set_fontfamily(_y_family)
    if y_tick_interval and y_tick_interval > 0:
        ax.yaxis.set_major_locator(MultipleLocator(y_tick_interval))

    # --- X ekseninde her mod frekansini ayrica tik/etiket olarak goster ---
    # (y_tick_interval icin yukarida ayarlanan locator burada etkilenmez;
    # x_tick_interval verilmisse, mod frekanslariyla BIRLIKTE esit araliklarla
    # yerlestirilmis tikler kullanilir.)
    _tick_kwargs: dict = {"fontsize": _x_tick_fontsize}
    if _x_family:
        _tick_kwargs["fontfamily"] = _x_family
    xmax_lim = ax.get_xlim()[1]
    if x_tick_interval and x_tick_interval > 0:
        base_ticks = list(np.arange(0, xmax_lim, x_tick_interval))
    else:
        base_ticks = [t for t in ax.get_xticks() if 0 <= t <= xmax_lim]
    if mode_freq_values:
        mode_ticks = sorted(set(round(f, 2) for f in mode_freq_values if 0 <= f <= xmax_lim))
        all_ticks = sorted(set(round(t, 2) for t in base_ticks) | set(mode_ticks))
        ax.set_xticks(all_ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in all_ticks], rotation=60, **_tick_kwargs)
    elif x_tick_interval and x_tick_interval > 0:
        ax.set_xticks(base_ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in base_ticks], rotation=60, **_tick_kwargs)

    # Eksen cift-tik duzenleyicisinden gelen (veya GUI'nin bir onceki
    # cizimden tasidigi) ozellestirmeleri, sonraki her yeniden cizimde de
    # KAYBOLMAYACAK sekilde bu figure'e de isaretle:
    if any(v is not None for v in (x_axis_color, x_axis_fontsize, x_axis_font_family, x_tick_interval)):
        fig._campbell_xaxis_override = {
            "label": x_axis_label, "color": _x_color, "fontsize": _x_fontsize,
            "font_family": _x_family, "tick_interval": x_tick_interval,
        }
    if any(v is not None for v in (y_axis_color, y_axis_fontsize, y_axis_font_family, y_tick_interval)):
        fig._campbell_yaxis_override = {
            "label": y_axis_label, "color": _y_color, "fontsize": _y_fontsize,
            "font_family": _y_family, "tick_interval": y_tick_interval,
        }

    # --- Order cizgilerine "magnetic" (mikntis) kilitlenme ---
    # Fare bir order cizgisine veya bir rezonans kesisim noktasina (kirmizi
    # daire) yeterince yaklastiginda, imlec o noktaya/cizgiye kilitlenmis gibi
    # davranir: tam noktada bir isaretci ve o noktanin hassas Frekans/RPM
    # degerlerini gosteren bir etiket belirir; ayrica alt arac cubugundaki
    # (NavigationToolbar2Tk) okuma da kilitli degerleri gosterecek sekilde
    # guncellenir. Kesisim noktalari, order cizgilerinden ONCELIKLIDIR (daha
    # spesifik/onemli oldugu icin ikisi de menzildeyse kesisime kilitlenir).
    _snap_marker, = ax.plot([], [], marker="o", markersize=7, markerfacecolor="#FFEB3B",
                             markeredgecolor="#333333", markeredgewidth=1.2, linestyle="None",
                             zorder=10, visible=False)
    _snap_text = ax.text(0, 0, "", fontsize=7.5, color="#222222", zorder=11, visible=False,
                          va="bottom", ha="left",
                          bbox=dict(boxstyle="round", facecolor="#FFEB3B", alpha=0.9,
                                    edgecolor="#333333", linewidth=0.8))

    def _find_nearest_crossing(freq_cursor: float, rpm_cursor: float):
        """Imlece piksel-mesafe olarak en yakin rezonans kesisim noktasini
        (mode_freq_hz, rpm_kritik) bir tolerans icindeyse dondurur; aksi
        halde None. Order-cizgisi kilitlenmesinden ONCELIKLIDIR."""
        if crossings is None or crossings.empty or freq_cursor is None or rpm_cursor is None:
            return None
        try:
            p0 = ax.transData.transform((freq_cursor, rpm_cursor))
        except Exception:
            return None
        best = None
        best_dist_px = None
        for _, row in crossings.iterrows():
            cf = row.get("mode_freq_hz")
            cr = row.get("rpm_kritik")
            if cf is None or cr is None or pd.isna(cf) or pd.isna(cr):
                continue
            try:
                p1 = ax.transData.transform((cf, cr))
            except Exception:
                continue
            dist_px = ((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2) ** 0.5
            if dist_px <= 16 and (best_dist_px is None or dist_px < best_dist_px):
                best_dist_px = dist_px
                best = (float(cf), float(cr), row.get("order"), row.get("mode_no"))
        return best

    def _find_nearest_order(freq_cursor: float, rpm_cursor: float):
        """Imlecin bulundugu RPM'deki her order cizgisinin frekansini analitik
        olarak hesaplayip (freq = order * rpm/60), imlecin frekansina en yakin
        olani piksel-bazli bir tolerans icindeyse dondurur; aksi halde None."""
        if not order_lines or freq_cursor is None or rpm_cursor is None:
            return None
        try:
            p0 = ax.transData.transform((freq_cursor, rpm_cursor))
            p1 = ax.transData.inverted().transform((p0[0] + 14, p0[1]))
            freq_tol = abs(p1[0] - freq_cursor)
        except Exception:
            xlim = ax.get_xlim()
            freq_tol = (xlim[1] - xlim[0]) * 0.012
        if freq_tol <= 0:
            return None

        best_order = None
        best_dist = None
        for order in order_lines.keys():
            freq_line = order * rpm_cursor / 60.0
            dist = abs(freq_cursor - freq_line)
            if dist <= freq_tol and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_order = order
        if best_order is None:
            return None
        return best_order, best_order * rpm_cursor / 60.0

    def _hide_snap() -> None:
        if _snap_marker.get_visible():
            _snap_marker.set_visible(False)
            _snap_text.set_visible(False)
            fig.canvas.draw_idle()

    def _on_motion(event) -> None:
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            _hide_snap()
            return

        crossing_hit = _find_nearest_crossing(event.xdata, event.ydata)
        if crossing_hit is not None:
            snap_freq, snap_rpm, order, mode_no = crossing_hit
            _snap_marker.set_data([snap_freq], [snap_rpm])
            _snap_marker.set_visible(True)
            _snap_text.set_position((snap_freq, snap_rpm))
            order_txt = f"{order}X" if order is not None else "?"
            mode_txt = f"M{int(mode_no)}" if mode_no is not None else "?"
            _snap_text.set_text(f" Kesisim ({mode_txt}, {order_txt})\n Frekans={snap_freq:.3f} Hz\n RPM={snap_rpm:.2f}")
            _snap_text.set_visible(True)
            fig.canvas.draw_idle()
            return

        hit = _find_nearest_order(event.xdata, event.ydata)
        if hit is None:
            _hide_snap()
            return
        order, snap_freq = hit
        snap_rpm = event.ydata
        _snap_marker.set_data([snap_freq], [snap_rpm])
        _snap_marker.set_visible(True)
        _snap_text.set_position((snap_freq, snap_rpm))
        _snap_text.set_text(f" {order}X\n Frekans={snap_freq:.3f} Hz\n RPM={snap_rpm:.2f}")
        _snap_text.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", _on_motion)

    # --- Fare hover ile Frekans/RPM okunmasi (NavigationToolbar2Tk alt cubugu) ---
    # Bir rezonans kesisimine veya order cizgisine yeterince yakinsa, alt
    # cubuktaki okuma da kilitli (hassas) degerleri gosterir (kesisim onceliklidir).
    def _format_coord(x: float, y: float) -> str:
        crossing_hit = _find_nearest_crossing(x, y)
        if crossing_hit is not None:
            snap_freq, snap_rpm, order, mode_no = crossing_hit
            order_txt = f"{order}X" if order is not None else "?"
            mode_txt = f"M{int(mode_no)}" if mode_no is not None else "?"
            return (f"[Kesisim {mode_txt}/{order_txt} kilitli] "
                    f"Frekans = {snap_freq:.3f} Hz    |    RPM = {snap_rpm:.2f}")
        hit = _find_nearest_order(x, y)
        if hit is not None:
            order, snap_freq = hit
            return f"[{order}X kilitli] Frekans = {snap_freq:.3f} Hz    |    RPM = {y:.2f}"
        return f"Frekans = {x:.2f} Hz    |    RPM = {y:.1f}"
    ax.format_coord = _format_coord

    # --- Eksene CIFT TIKLAYINCA acilan duzenleme penceresi (X ve Y icin
    #     BAGIMSIZ) — renk, font boyutu, yazi tipi, bolme araligi ---
    def _axis_region_at(event) -> Optional[str]:
        if event.x is None or event.y is None:
            return None
        bbox = ax.get_window_extent()
        if event.x < bbox.x0 and bbox.y0 <= event.y <= bbox.y1:
            return "y"
        if event.y < bbox.y0 and bbox.x0 <= event.x <= bbox.x1:
            return "x"
        return None

    def _open_axis_style_dialog(which: str) -> None:
        try:
            parent = fig.canvas.get_tk_widget()
        except Exception:
            return  # Tk tabanli olmayan bir baglamda (orn. betik ici kullanim) — sessizce atla

        import tkinter as _tk
        from tkinter import ttk as _ttk, colorchooser as _colorchooser

        is_x = which == "x"
        current_label = ax.get_xlabel() if is_x else ax.get_ylabel()
        current_color = (x_axis_color or "black") if is_x else (y_axis_color or "black")
        current_fontsize = _x_fontsize if is_x else _y_fontsize
        current_family = (_x_family or "DejaVu Sans") if is_x else (_y_family or "DejaVu Sans")
        current_interval = x_tick_interval if is_x else y_tick_interval

        win = _tk.Toplevel(parent)
        win.title(f"{'X (Frekans)' if is_x else 'Y (RPM)'} Ekseni Duzenle")
        win.resizable(False, False)
        win.attributes("-topmost", True)

        pad = {"padx": 8, "pady": 4}
        row = 0
        _ttk.Label(win, text="Eksen basligi:").grid(row=row, column=0, sticky="w", **pad)
        label_var = _tk.StringVar(value=current_label)
        _ttk.Entry(win, textvariable=label_var, width=22).grid(row=row, column=1, **pad)

        row += 1
        _ttk.Label(win, text="Renk:").grid(row=row, column=0, sticky="w", **pad)
        color_var = _tk.StringVar(value=current_color)
        color_btn = _tk.Button(win, width=4, bg=current_color)
        color_btn.grid(row=row, column=1, sticky="w", **pad)

        def _pick_color() -> None:
            result = _colorchooser.askcolor(color=color_var.get(), title="Eksen rengi sec")
            if result and result[1]:
                color_var.set(result[1])
                color_btn.configure(bg=result[1])
        color_btn.configure(command=_pick_color)

        row += 1
        _ttk.Label(win, text="Font boyutu:").grid(row=row, column=0, sticky="w", **pad)
        fontsize_var = _tk.StringVar(value=str(current_fontsize))
        _ttk.Entry(win, textvariable=fontsize_var, width=10).grid(row=row, column=1, sticky="w", **pad)

        row += 1
        _ttk.Label(win, text="Yazi tipi:").grid(row=row, column=0, sticky="w", **pad)
        family_var = _tk.StringVar(value=current_family)
        _ttk.Combobox(win, textvariable=family_var, state="readonly", width=18,
                       values=["DejaVu Sans", "Arial", "Times New Roman", "Courier New",
                               "Verdana", "Calibri", "Comic Sans MS"]).grid(row=row, column=1, **pad)

        row += 1
        _ttk.Label(win, text="Bolme araligi (bos = otomatik):").grid(row=row, column=0, sticky="w", **pad)
        interval_var = _tk.StringVar(value="" if not current_interval else str(current_interval))
        _ttk.Entry(win, textvariable=interval_var, width=10).grid(row=row, column=1, sticky="w", **pad)

        status_var = _tk.StringVar(value="")
        row += 1
        _ttk.Label(win, textvariable=status_var, foreground="#B00020").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=8)

        def _apply() -> None:
            try:
                fs = float(fontsize_var.get().strip().replace(",", "."))
                if fs <= 0:
                    raise ValueError
            except ValueError:
                status_var.set("Font boyutu gecerli bir sayi olmali.")
                return
            interval_raw = interval_var.get().strip()
            interval_val: Optional[float] = None
            if interval_raw:
                try:
                    interval_val = float(interval_raw.replace(",", "."))
                    if interval_val <= 0:
                        raise ValueError
                except ValueError:
                    status_var.set("Bolme araligi gecerli bir sayi olmali (veya bos birakin).")
                    return

            new_label = label_var.get().strip() or current_label
            new_color = color_var.get()
            new_family = family_var.get()

            # Bu figur uzerinde ANINDA uygula (canli onizleme):
            if is_x:
                ax.set_xlabel(new_label, fontsize=fs, color=new_color, fontfamily=new_family)
                ax.tick_params(axis="x", labelsize=fs, colors=new_color)
                for _lbl in ax.get_xticklabels():
                    _lbl.set_fontfamily(new_family)
                if interval_val:
                    _xmax = ax.get_xlim()[1]
                    _base = list(np.arange(0, _xmax, interval_val))
                    _all = sorted(set(round(t, 2) for t in _base) |
                                  set(round(f, 2) for f in mode_freq_values if 0 <= f <= _xmax))
                    ax.set_xticks(_all)
                    ax.set_xticklabels([f"{t:.1f}" for t in _all], rotation=60,
                                        fontsize=fs, fontfamily=new_family)
                fig._campbell_xaxis_override = {
                    "label": new_label, "color": new_color, "fontsize": fs,
                    "font_family": new_family, "tick_interval": interval_val,
                }
            else:
                ax.set_ylabel(new_label, fontsize=fs, color=new_color, fontfamily=new_family)
                ax.tick_params(axis="y", labelsize=fs, colors=new_color)
                for _lbl in ax.get_yticklabels():
                    _lbl.set_fontfamily(new_family)
                if interval_val:
                    ax.yaxis.set_major_locator(MultipleLocator(interval_val))
                fig._campbell_yaxis_override = {
                    "label": new_label, "color": new_color, "fontsize": fs,
                    "font_family": new_family, "tick_interval": interval_val,
                }

            fig.canvas.draw_idle()
            win.destroy()

        row += 1
        btn_row = _ttk.Frame(win)
        btn_row.grid(row=row, column=0, columnspan=2, pady=(6, 8))
        _ttk.Button(btn_row, text="Uygula", command=_apply).pack(side="left", padx=4)
        _ttk.Button(btn_row, text="Kapat", command=win.destroy).pack(side="left", padx=4)

    def _on_axis_dblclick(event) -> None:
        if not getattr(event, "dblclick", False):
            return
        region = _axis_region_at(event)
        if region is not None:
            _open_axis_style_dialog(region)

    fig.canvas.mpl_connect("button_press_event", _on_axis_dblclick)

    # --- Efektif Kutle/Atalet Yakalama Orani kutusu: surukleyip yeri
    #     degistirilebilir VE legend uzerinden gizlenebilir/gosterilebilir ---
    if capture_ratio_df is not None:
        summary_txt = "\n".join(
            f"{r['yon']}: {r['oran_%']}% [{r['durum']}]" for _, r in capture_ratio_df.iterrows()
        )
        _capture_xy = capture_box_xy if capture_box_xy is not None else (0.75, 0.02)
        capture_annotation = ax.annotate(
            "Efektif Kutle/Atalet Yakalama Orani (%):\n" + summary_txt,
            xy=_capture_xy, xycoords="axes fraction", fontsize=7, family="monospace",
            va="bottom", ha="left", zorder=6,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#999999"),
        )
        capture_annotation.draggable(True)  # fare ile surukleyip konumu degistirilebilir
        category_artists["capture_box"] = [capture_annotation]
        # GUI'nin bir sonraki cizimde konumu geri yukleyebilmesi icin referansi etiketle
        ax._campbell_capture_annotation = capture_annotation

    # --- Legend: elemanlari kategoriyle eslestirilmis sirada olustur ---
    legend_elems = []
    legend_keys = []
    if "mod" in category_artists:
        _st = _resolved_styles["mode"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"],
                                     linestyle=_st["linestyle"], label="Dogal mod frekansi"))
        legend_keys.append("mod")
    for _tag in file_tags_present:
        _mkey = f"mod_{_tag}"
        if _mkey in category_artists:
            _st = _resolved_styles["mode"]
            _custom_name = mode_display_name_by_tag.get(_tag)
            if _custom_name:
                _label = _custom_name
            else:
                _fname = file_tag_labels.get(_tag)
                _label = f"{_tag} Dogal mod ({_fname})" if _fname else f"{_tag} Dogal mod"
            legend_elems.append(Line2D([0], [0], color=mode_color_by_tag.get(_tag, _st["color"]),
                                        lw=_st["linewidth"], linestyle=_st["linestyle"], label=_label))
            legend_keys.append(_mkey)
    if "order" in category_artists:
        _st = _resolved_styles["order"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"],
                                     linestyle=_st["linestyle"], label="Order (harmonik) cizgisi"))
        legend_keys.append("order")
    if "safety" in category_artists:
        _st = _resolved_styles["safety"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"], linestyle=_st["linestyle"],
                                     label=f"Safety margin sinirlari (±{safety_factor * 100:.0f}%)"))
        legend_keys.append("safety")
    if "critical" in category_artists:
        legend_elems.append(mpatches.Patch(color=_CRITICAL_ZONE_COLOR, alpha=0.22,
                                            label="Kritik bolge"))
        legend_keys.append("critical")
    if "critical_rpm" in category_artists:
        _st = _resolved_styles["critical_rpm"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"], linestyle=_st["linestyle"],
                                     label="Kritik RPM sinirlari"))
        legend_keys.append("critical_rpm")
    if "resonance_rpm" in category_artists:
        legend_elems.append(mpatches.Patch(color=_CRITICAL_ZONE_COLOR, alpha=0.22,
                                            label=f"Rezonans RPM marji (±{resonance_rpm_margin_pct:.0f}%)"))
        legend_keys.append("resonance_rpm")
    if "gmf" in category_artists:
        _st = _resolved_styles["gmf"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"], linestyle=_st["linestyle"],
                                     label="GMF (dis kacinma frekansi)"))
        legend_keys.append("gmf")
    if "shaft_sidebands" in category_artists:
        _st = _resolved_styles["shaft_sideband"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"], linestyle=_st["linestyle"],
                                     label="GMF yan bantlari (saft/dis asinmasi)"))
        legend_keys.append("shaft_sidebands")
    for _bname in _BEARING_COLORS.keys():
        _bkey = f"bearing_{_bname}"
        if _bkey in category_artists:
            _st = _resolved_styles[_bname]
            legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"],
                                        linestyle=_st["linestyle"], label=_bname))
            legend_keys.append(_bkey)
    if "bearing_sidebands" in category_artists:
        _st = _resolved_styles["bearing_sideband"]
        legend_elems.append(Line2D([0], [0], color=_st["color"], lw=_st["linewidth"], linestyle=_st["linestyle"],
                                     label="GMF yan bantlari (rulman kaynakli)"))
        legend_keys.append("bearing_sidebands")
    if "crossing" in category_artists:
        _crossing_legend_color = _resolved_styles["crossing"].get("color") or _resolved_styles["mode"]["color"]
        legend_elems.append(Line2D([0], [0], marker="o", color=_crossing_legend_color,
                                    linestyle="None", markerfacecolor="none",
                                    label="Rezonans kesisimi (dogal mod rengiyle eslesir)", markersize=8))
        legend_keys.append("crossing")
    if "capture_box" in category_artists:
        legend_elems.append(mpatches.Patch(facecolor="white", edgecolor="#999999",
                                            label="Yakalama Orani kutusu (surukle/gizle)"))
        legend_keys.append("capture_box")


    legend = ax.legend(handles=legend_elems, loc="upper left", fontsize=7)
    if legend_bbox_to_anchor is not None:
        # Onceki cizimde kullanici legend'i suruklemisse, ayni konumu geri yukle
        # (fare ile tasidiginiz yer, CALISTIR/Grafigi Guncelle sonrasi da korunur).
        legend.set_bbox_to_anchor(legend_bbox_to_anchor, transform=ax.transAxes)
    legend.set_draggable(True)  # legend fare ile surukleyip konumu degistirilebilir
    ax._campbell_legend = legend  # GUI'nin bir sonraki cizimde konumu okuyabilmesi icin

    # Legend elemanina tiklayinca ilgili kategoriyi goster/gizle
    legend_handles = getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", [])
    legend_texts = legend.get_texts()
    for handle, text, key in zip(legend_handles, legend_texts, legend_keys):
        handle.set_picker(8)
        text.set_picker(8)
        handle._campbell_key = key
        text._campbell_key = key

    def _on_legend_pick(event) -> None:
        key = getattr(event.artist, "_campbell_key", None)
        if key is None or key not in category_artists:
            return
        artists = category_artists[key]
        if not artists:
            return
        new_visible = not artists[0].get_visible()
        for art in artists:
            art.set_visible(new_visible)
        alpha = 1.0 if new_visible else 0.2
        for handle, text, k in zip(legend_handles, legend_texts, legend_keys):
            if k == key:
                handle.set_alpha(alpha)
                text.set_alpha(alpha)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", _on_legend_pick)

    fig.tight_layout()
    if save_path_png:
        fig.savefig(save_path_png, dpi=300, bbox_inches="tight")
    if save_path_pdf:
        fig.savefig(save_path_pdf, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ============================================================================
# 11. ORNEK KULLANIM / DEMO
# ============================================================================

def _generate_dummy_dat(path: str) -> None:
    """Test/demo amacli sahte bir .dat dosyasi uretir.

    Bicim, GERCEK Abaqus v2021 .dat ciktisiyla birebir ayni yerlesimdedir:
      * EIGENVALUE OUTPUT basligi iki satirli, FREQUENCY tek baslik altinda
        (RAD/TIME) ve (CYCLES/TIME) alt sutunlarina bolunmus,
      * araya PARTICIPATION FACTORS tablosu giriyor,
      * EFFECTIVE MASS tablosunda FREQUENCY sutunu ve 'TOTAL EFFECTIVE MASS'
        satiri YOK; sutun adlari X-COMPONENT ... Z-ROTATION,
      * kutle/atalet bilgisi 'TOTAL MASS OF MODEL' ve 'MOMENTS OF INERTIA
        ABOUT THE ORIGIN' bloklarinda, deger bir SONRAKI satirda.
    """
    content = """
              TOTAL MASS OF MODEL

               1.8500E+01

              LOCATION OF THE CENTER OF MASS OF THE MODEL

              -89.94078       115.8517       45.47664

              MOMENTS OF INERTIA ABOUT THE ORIGIN
                 I(XX)          I(YY)          I(ZZ)

               3.2000E+00     4.1000E+00     1.2000E+00

              PRODUCTS OF INERTIA ABOUT THE ORIGIN
                 I(XY)          I(XZ)          I(YZ)

               144.2232       157.6475      -38.51613

              MOMENTS OF INERTIA ABOUT THE CENTER OF MASS
                 I(XX)          I(YY)          I(ZZ)

               286.7011       582.4992       457.4073


                          E I G E N V A L U E    O U T P U T

    MODE NO      EIGENVALUE               FREQUENCY          GENERALIZED MASS   COMPOSITE MODAL DAMPING
                                  (RAD/TIME)   (CYCLES/TIME)

         1      3.49877E+04         187.05         29.770         1.0000            0.0000
         2      8.20193E+04         286.39         45.580         1.0000            0.0000
         3      1.96045E+05         442.77         70.470         1.0000            0.0000
         4      3.10082E+05         556.85         88.620         1.0000            0.0000
         5      5.40225E+05         735.00        116.970         1.0000            0.0000


                          P A R T I C I P A T I O N    F A C T O R S

    MODE NO    X-COMPONENT    Y-COMPONENT    Z-COMPONENT    X-ROTATION     Y-ROTATION     Z-ROTATION

         1    -6.66923E-02   -1.43749E-02   -1.60159E-02    -4.0726         3.5445         12.926
         2     5.22161E-02    2.81821E-04    3.41028E-03    -0.19875        4.0012        -8.6961
         3     1.58341E-02   -2.60912E-02   -6.33147E-02   -13.966         -0.28226       -3.6359
         4     1.21175E-02    4.99110E-03    1.33889E-02     1.7555         -1.4973        -1.4012
         5     1.38881E-02   -2.88241E-02   -3.89706E-03    -6.5833          1.1585        -2.6455


                          E F F E C T I V E   M A S S

    MODE NO    X-COMPONENT    Y-COMPONENT    Z-COMPONENT    X-ROTATION     Y-ROTATION     Z-ROTATION

         1     1.2000E+01     0.0000E+00     0.0000E+00     0.0000E+00     3.4000E+00     0.0000E+00
         2     0.0000E+00     8.5000E+00     0.0000E+00     2.1000E+00     0.0000E+00     0.0000E+00
         3     3.0000E+00     0.0000E+00     6.2000E+00     0.0000E+00     0.0000E+00     1.1000E+00
         4     0.0000E+00     4.5000E+00     0.0000E+00     0.8000E+00     0.0000E+00     0.0000E+00
         5     1.4000E+00     0.0000E+00     2.0000E+00     0.0000E+00     0.5000E+00     0.0000E+00


                          M E M O R Y   E S T I M A T E

 PROCESS      FLOATING PT       MINIMUM MEMORY      MEMORY TO
              OPERATIONS        REQUIRED            MINIMIZE I/O
              PER ITERATION     (MB)                (MB)

       1      7.44E+12          3710                56294
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def _generate_dummy_dat_variant2(path: str) -> None:
    """Ilk demo dosyasindan (FARKLI frekanslar, efektif kutle dagilimi ve
    model kutle/atalet degerleriyle) BAGIMSIZ ikinci bir sahte .dat dosyasi
    uretir. Amac: 'Tum dosyalari TEK grafikte birlestir' ozelligini iki
    farkli veri kumesiyle gosterebilmek (demo modunda otomatik kullanilir).

    Bicim yine gercek Abaqus .dat yerlesimidir (bkz. _generate_dummy_dat)."""
    content = """
              TOTAL MASS OF MODEL

               2.2000E+01

              MOMENTS OF INERTIA ABOUT THE ORIGIN
                 I(XX)          I(YY)          I(ZZ)

               3.7000E+00     4.9000E+00     1.5000E+00

              MOMENTS OF INERTIA ABOUT THE CENTER OF MASS
                 I(XX)          I(YY)          I(ZZ)

               286.7011       582.4992       457.4073


                          E I G E N V A L U E    O U T P U T

    MODE NO      EIGENVALUE               FREQUENCY          GENERALIZED MASS   COMPOSITE MODAL DAMPING
                                  (RAD/TIME)   (CYCLES/TIME)

         1      6.47549E+04         254.47         40.500         1.0000            0.0000
         2      1.51757E+05         389.56         62.000         1.0000            0.0000
         3      3.60108E+05         600.09         95.500         1.0000            0.0000
         4      5.68486E+05         753.98        120.000         1.0000            0.0000
         5      9.91817E+05         995.90        158.500         1.0000            0.0000


                          P A R T I C I P A T I O N    F A C T O R S

    MODE NO    X-COMPONENT    Y-COMPONENT    Z-COMPONENT    X-ROTATION     Y-ROTATION     Z-ROTATION

         1    -5.12340E-02   -1.10021E-02   -1.22087E-02    -3.1140         2.7009         9.8712
         2     4.01118E-02    2.14502E-04    2.60912E-03    -0.15201        3.0644        -6.6410
         3     1.20834E-02   -1.98871E-02   -4.82160E-02   -10.660         -0.21422       -2.7702
         4     9.27013E-03    3.80811E-03    1.02011E-02     1.3402         -1.1409        -1.0704
         5     1.06012E-02   -2.19813E-02   -2.97012E-03    -5.0104          0.8801        -2.0202


                          E F F E C T I V E   M A S S

    MODE NO    X-COMPONENT    Y-COMPONENT    Z-COMPONENT    X-ROTATION     Y-ROTATION     Z-ROTATION

         1     1.4200E+01     0.0000E+00     0.0000E+00     0.0000E+00     4.1000E+00     0.0000E+00
         2     0.0000E+00     9.8000E+00     0.0000E+00     2.6000E+00     0.0000E+00     0.0000E+00
         3     3.6000E+00     0.0000E+00     7.4000E+00     0.0000E+00     0.0000E+00     1.3000E+00
         4     0.0000E+00     5.4000E+00     0.0000E+00     9.0000E-01     0.0000E+00     0.0000E+00
         5     1.9000E+00     0.0000E+00     2.3000E+00     0.0000E+00     6.0000E-01     0.0000E+00
"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


# ============================================================================
# 11. GUI — "python campbell_diagram_tool.py" dogrudan bir arayuz acar
# ============================================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, colorchooser

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class _HoverTooltip:
    """Bir widget'in uzerinde fare beklerken, verilen fonksiyonun dondurdugu
    TAM metni (orn. kisaltilmis gorunen bir Combobox/Entry'nin tam icerigi)
    kucuk bir tooltip penceresinde gosterir. Genel amacli, herhangi bir
    tkinter widget'ina baglanabilir."""

    def __init__(self, widget, text_func, delay_ms: int = 400) -> None:
        self.widget = widget
        self.text_func = text_func
        self.delay_ms = delay_ms
        self._tipwindow: Optional[tk.Toplevel] = None
        self._after_id: Optional[str] = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self) -> None:
        text = self.text_func()
        if not text:
            return
        self._hide()
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        try:
            tw.wm_attributes("-topmost", True)
        except Exception:
            pass
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=text, justify="left", background="#FFFFE0",
                 relief="solid", borderwidth=1, font=("TkDefaultFont", 8),
                 wraplength=520).pack(ipadx=4, ipady=2)

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tipwindow is not None:
            self._tipwindow.destroy()
            self._tipwindow = None


class CampbellDiagramApp:
    """
    Butun kullanici girdilerini (dosya secimi, RPM tanimi, order listesi,
    sicaklik katsayisi, tolerans, capture-ratio esigi) kutucuklar uzerinden
    alan masaustu arayuzu. Terminalde deger girmeye gerek yok.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Campbell Diyagrami Araci — TEI")
        self.root.geometry("1360x820")

        self.dat_paths: list[str] = []
        self.analysis_outputs: list[dict] = []  # her .dat/step icin hesaplanmis veri
        self.canvas: Optional[FigureCanvasTkAgg] = None
        self.toolbar: Optional[NavigationToolbar2Tk] = None
        self._default_export_png: Optional[str] = None
        self._default_export_pdf: Optional[str] = None
        self.mode_file_name_vars: dict = {}
        self.comparison_df: Optional[pd.DataFrame] = None

        self._build_layout()

    # ------------------------------------------------------------------
    # ARAYUZ KURULUMU
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)

        # --- Sol panel: kaydirilabilir (scrollable) kontrol paneli -----------
        # Butun 1)...8) bolumleri asagida oldugu gibi "left" Frame'ine
        # paketlenmeye devam ediyor; "left" artik bir Canvas icine gomulu
        # kaydirilabilir bir ic frame. Boylece pencere kucuk olsa da tum
        # bolumlere dikey scrollbar (veya fare tekerlegi / trackpad) ile
        # erisilebiliyor.
        #
        # ONEMLI: Scrollbar'in HER ZAMAN gorunur olmasi icin (bazi ttk
        # temalarinda ince/gizli kalabiliyordu) burada:
        #  1) Sabit genislikli, acikca renklendirilmis bir tk.Scrollbar
        #     kullaniliyor (ttk.Scrollbar yerine — tema bagimliligini azaltir),
        #  2) Scrollbar ONCE paketleniyor (kendi genisligini rezerve etsin),
        #     Canvas SONRA "fill=both, expand=True" ile kalan alani dolduruyor
        #     (aksi sirada Canvas'in expand=True'su tum genisligi once
        #     kapabiliyordu ve scrollbar'a yer kalmiyordu).
        left_container = ttk.Frame(main, width=400)
        left_container.pack(side="left", fill="y", padx=(0, 8))
        left_container.pack_propagate(False)

        left_scrollbar = tk.Scrollbar(
            left_container, orient="vertical", width=18,
            troughcolor="#d9d9d9", bg="#b0b0b0", activebackground="#8a8a8a",
        )
        left_scrollbar.pack(side="right", fill="y")

        left_canvas = tk.Canvas(left_container, borderwidth=0, highlightthickness=0)
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        left_scrollbar.configure(command=left_canvas.yview)
        left_canvas.pack(side="left", fill="both", expand=True)

        left = ttk.Frame(left_canvas)
        left_window_id = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(_event=None) -> None:
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        left.bind("<Configure>", _on_left_configure)

        def _on_canvas_configure(event) -> None:
            # Ic frame genisligini canvas genisligine esitle (yatay tasma olmasin)
            left_canvas.itemconfigure(left_window_id, width=event.width)
        left_canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event) -> None:
            if event.num == 4:          # Linux tekerlek yukari
                left_canvas.yview_scroll(-1, "units")
            elif event.num == 5:        # Linux tekerlek asagi
                left_canvas.yview_scroll(1, "units")
            else:                       # Windows / macOS
                left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_mousewheel(_event=None) -> None:
            left_canvas.bind_all("<MouseWheel>", _on_mousewheel)
            left_canvas.bind_all("<Button-4>", _on_mousewheel)
            left_canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_mousewheel(_event=None) -> None:
            left_canvas.unbind_all("<MouseWheel>")
            left_canvas.unbind_all("<Button-4>")
            left_canvas.unbind_all("<Button-5>")

        # Fare imleci sol panelin uzerindeyken tekerlek/trackpad ile kaydir;
        # panelden cikinca (sagdaki grafik uzerindeyken) tekerlegi normal
        # matplotlib/diger widget davranisina birak.
        left_canvas.bind("<Enter>", _bind_mousewheel)
        left_canvas.bind("<Leave>", _unbind_mousewheel)

        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True)

        # --- Dosya secimi -------------------------------------------------
        file_frame = self._make_collapsible(left, "1) .dat Dosyasi / Dosyalari")

        self.file_label_var = tk.StringVar(value="Secilmedi (bos birakilirsa DEMO verisi kullanilir)")
        ttk.Label(file_frame, textvariable=self.file_label_var, wraplength=340,
                  foreground="#555").pack(anchor="w")
        btn_row = ttk.Frame(file_frame)
        btn_row.pack(fill="x", pady=(6, 0))
        ttk.Button(btn_row, text="Dosya Ekle...", command=self._browse_files).pack(side="left")
        ttk.Button(btn_row, text="Temizle", command=self._clear_files).pack(side="left", padx=(6, 0))
        ttk.Label(file_frame, text="\"Dosya Ekle...\" secilen yeni dosyalari mevcut listeye ekler; "
                                    "onceki secimlerinizi kaybetmezsiniz.",
                  foreground="#777", font=("TkDefaultFont", 8), wraplength=340,
                  justify="left").pack(anchor="w", pady=(3, 0))

        self.use_demo_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(file_frame, text="Dahili ornek (demo) veriyle calistir",
                         variable=self.use_demo_var,
                         command=self._on_demo_toggle).pack(anchor="w", pady=(6, 0))

        self.combine_files_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(file_frame, text="Tum dosyalarin mod cizgilerini TEK grafikte birlestir",
                         variable=self.combine_files_var).pack(anchor="w", pady=(4, 0))
        ttk.Label(file_frame,
                  text="Isaretlenirse, birden fazla .dat dosyasi/step'i yuklendiginde hepsinin "
                       "dogal mod cizgileri ayni Campbell diyagraminda (mod etiketleri dosya "
                       "kisaltmasiyla, orn. 'demo_modal-M1') gosterilir.",
                  foreground="#777", font=("TkDefaultFont", 8), wraplength=340,
                  justify="left").pack(anchor="w", pady=(2, 0))

        # --- RPM Tanimi -----------------------------------------------------
        rpm_frame = self._make_collapsible(left, "2) RPM Tanimi")

        self.rpm_min_var = tk.StringVar(value="1680")
        self.rpm_max_var = tk.StringVar(value="3900")
        self.rpm_step_var = tk.StringVar(value="1")
        self._labeled_entry(rpm_frame, "RPM min:", self.rpm_min_var, row=0)
        self._labeled_entry(rpm_frame, "RPM max:", self.rpm_max_var, row=1)
        self._labeled_entry(rpm_frame, "RPM step:", self.rpm_step_var, row=2)

        # --- Order listesi ----------------------------------------------
        order_frame = self._make_collapsible(left, "3) Order (Harmonik) Listesi")
        self.orders_var = tk.StringVar(value="1,2,4,6,8")
        ttk.Label(order_frame, text="Virgulle ayrilmis liste:").pack(anchor="w")
        ttk.Entry(order_frame, textvariable=self.orders_var).pack(fill="x", pady=(2, 0))

        # --- Sicaklik etkisi ----------------------------------------------
        temp_frame = self._make_collapsible(left, "4) Sicaklik Etkisi")
        self.temp_coeff_var = tk.StringVar(value="1.0")
        ttk.Label(temp_frame, text="Olcekleme katsayisi (f_scaled = f * katsayi):").pack(anchor="w")
        ttk.Entry(temp_frame, textvariable=self.temp_coeff_var).pack(fill="x", pady=(2, 0))
        ttk.Label(temp_frame, text="(1.0 = etkisiz, <1.0 = frekans dususu, >1.0 = artis)",
                  foreground="#777", font=("TkDefaultFont", 8)).pack(anchor="w")

        # --- Tolerans / esik ------------------------------------------------
        tol_frame = self._make_collapsible(left, "5) Tolerans ve Esik Degerleri")
        self.tolerance_var = tk.StringVar(value="1")
        self.threshold_var = tk.StringVar(value="90.0")
        self._labeled_entry(tol_frame, "Rezonans kesisim tolerans (%):", self.tolerance_var, row=0, wide=True)
        self._labeled_entry(tol_frame, "Capture ratio esigi (%):", self.threshold_var, row=1, wide=True)

        # --- Gorsellestirme ayarlari (baslik, mod sayisi, safety factor) -----
        viz_frame = self._make_collapsible(left, "6) Gorsellestirme Ayarlari")

        self.title_var = tk.StringVar(value="Campbell Diyagrami")
        ttk.Label(viz_frame, text="Grafik basligi:").pack(anchor="w")
        ttk.Entry(viz_frame, textvariable=self.title_var).pack(fill="x", pady=(2, 6))

        ttk.Separator(viz_frame, orient="horizontal").pack(fill="x", pady=(2, 6))
        ttk.Label(viz_frame, text="Eksen Etiketleri ve Fontlar:",
                  font=("TkDefaultFont", 8, "bold")).pack(anchor="w")

        self.xlabel_var = tk.StringVar(value="Frekans [Hz]")
        self.ylabel_var = tk.StringVar(value="RPM")
        self._labeled_entry(viz_frame, "X ekseni basligi:", self.xlabel_var, row=0, wide=True)
        self._labeled_entry(viz_frame, "Y ekseni basligi:", self.ylabel_var, row=1, wide=True)

        self.axis_label_fontsize_var = tk.StringVar(value="11")
        self.axis_tick_fontsize_var = tk.StringVar(value="9")
        self._labeled_entry(viz_frame, "Eksen basligi font boyutu:", self.axis_label_fontsize_var,
                             row=2, wide=True)
        self._labeled_entry(viz_frame, "Eksen sayilari font boyutu:", self.axis_tick_fontsize_var,
                             row=3, wide=True)

        font_row = ttk.Frame(viz_frame)
        font_row.pack(fill="x", pady=2)
        ttk.Label(font_row, text="Yazi tipi (font ailesi):", width=26).pack(side="left")
        self.axis_font_family_var = tk.StringVar(value="DejaVu Sans")
        ttk.Combobox(
            font_row, textvariable=self.axis_font_family_var, state="readonly",
            values=["DejaVu Sans", "Arial", "Times New Roman", "Courier New",
                    "Verdana", "Calibri", "Comic Sans MS"],
            width=18,
        ).pack(side="left", fill="x", expand=True)
        ttk.Label(
            viz_frame,
            text="Secilen yazi tipi sisteminizde kurulu degilse, matplotlib\n"
                 "otomatik olarak en yakin/varsayilan fontu kullanir.",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(2, 6))

        self.n_modes_var = tk.StringVar(value="")
        ttk.Label(viz_frame, text="Gosterilecek dogal mod sayisi (bos = tumu):").pack(anchor="w")
        ttk.Entry(viz_frame, textvariable=self.n_modes_var).pack(fill="x", pady=(2, 6))

        self.safety_enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            viz_frame, text="Safety factor (hayali frekans bandi) goster",
            variable=self.safety_enabled_var, command=self._on_safety_toggle,
        ).pack(anchor="w")

        self.safety_factor_frame = ttk.Frame(viz_frame)
        self.safety_factor_frame.pack(fill="x", pady=(4, 0))
        ttk.Label(self.safety_factor_frame, text="Safety factor katsayisi x (orn. 0.15 = ±%15):").pack(anchor="w")
        self.safety_factor_var = tk.StringVar(value="0.15")
        self.safety_factor_entry = ttk.Entry(self.safety_factor_frame, textvariable=self.safety_factor_var)
        self.safety_factor_entry.pack(fill="x", pady=(2, 0))
        self._on_safety_toggle()  # baslangicta enable/disable durumunu ayarla

        ttk.Separator(viz_frame, orient="horizontal").pack(fill="x", pady=(8, 6))

        self.resonance_rpm_enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            viz_frame, text="Rezonans RPM marji goster (kesisimin RPM'i ± % )",
            variable=self.resonance_rpm_enabled_var, command=self._on_resonance_rpm_toggle,
        ).pack(anchor="w")

        self.resonance_rpm_frame = ttk.Frame(viz_frame)
        self.resonance_rpm_frame.pack(fill="x", pady=(4, 0))
        ttk.Label(self.resonance_rpm_frame, text="RPM marji (%) (orn. 15 = ±%15):").pack(anchor="w")
        self.resonance_rpm_pct_var = tk.StringVar(value="1")
        self.resonance_rpm_entry = ttk.Entry(self.resonance_rpm_frame, textvariable=self.resonance_rpm_pct_var)
        self.resonance_rpm_entry.pack(fill="x", pady=(2, 0))
        ttk.Label(
            viz_frame,
            text="Her rezonans kesisim noktasinin RPM'i etrafinda ayri bir hayali\n"
                 "RPM bandi cizer (bandin frekans genisligi icin yukaridaki safety\n"
                 "factor katsayisi kullanilir); aradaki bolge kirmizi saydam kutu\n"
                 "olarak isaretlenir.",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(4, 0))
        self._on_resonance_rpm_toggle()  # baslangicta enable/disable durumunu ayarla

        # --- Kritik RPM Araligi (operasyonel/kritik bolge penceresi) ---------
        crit_frame = self._make_collapsible(left, "7) Kritik RPM Araligi", start_expanded=False)

        self.critical_rpm_enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            crit_frame, text="Kritik RPM araligi tanimla (yatay sinir cizgileri)",
            variable=self.critical_rpm_enabled_var, command=self._on_critical_rpm_toggle,
        ).pack(anchor="w")

        self.critical_rpm_frame = ttk.Frame(crit_frame)
        self.critical_rpm_frame.pack(fill="x", pady=(4, 0))
        self.critical_rpm_min_var = tk.StringVar(value="")
        self.critical_rpm_max_var = tk.StringVar(value="")
        self._labeled_entry(self.critical_rpm_frame, "Kritik RPM min:", self.critical_rpm_min_var, row=0)
        self._labeled_entry(self.critical_rpm_frame, "Kritik RPM max:", self.critical_rpm_max_var, row=1)
        ttk.Label(
            crit_frame,
            text="Safety factor de acikken, kritik bolge (kirmizi dikdortgen) artik\n"
                 "tum RPM Tanimi araligi yerine sadece bu kritik RPM penceresiyle\n"
                 "sinirlanir.",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(4, 0))
        self._on_critical_rpm_toggle()  # baslangicta enable/disable durumunu ayarla

        # --- Modulasyon Analizi (GMF + saft/rulman kaynakli yan bantlar) -----
        mod_frame = self._make_collapsible(left, "8) Disli/Rulman Modulasyon Analizi", start_expanded=False)

        self.modulation_enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            mod_frame, text="Modulasyon analizini goster (GMF + yan bantlar)",
            variable=self.modulation_enabled_var, command=self._on_modulation_toggle,
        ).pack(anchor="w")

        self.modulation_frame = ttk.Frame(mod_frame)
        self.modulation_frame.pack(fill="x", pady=(4, 0))

        self.gear_teeth_var = tk.StringVar(value="")
        self._labeled_entry(self.modulation_frame, "Dis sayisi (Z):", self.gear_teeth_var, row=0, wide=True)
        self.shaft_sideband_count_var = tk.StringVar(value="3")
        self._labeled_entry(self.modulation_frame, "Saft yan bant sayisi (n):",
                             self.shaft_sideband_count_var, row=1, wide=True)
        ttk.Label(
            mod_frame,
            text="GMF = Z x (RPM/60); saft/dis-asinmasi yan bantlari GMF±n×fr\n"
                 "olarak cizilir (mil hizalama bozuklugu, eksantriklik vb.).",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(2, 0))

        ttk.Separator(mod_frame, orient="horizontal").pack(fill="x", pady=(6, 6))

        self.bearing_enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            mod_frame, text="Rulman ariza frekanslarini dahil et (BPFO/BPFI/BSF/FTF)",
            variable=self.bearing_enabled_var, command=self._on_bearing_toggle,
        ).pack(anchor="w")

        self.bearing_frame = ttk.Frame(mod_frame)
        self.bearing_frame.pack(fill="x", pady=(4, 0))
        self.bearing_num_balls_var = tk.StringVar(value="")
        self.bearing_ball_dia_var = tk.StringVar(value="")
        self.bearing_pitch_dia_var = tk.StringVar(value="")
        self.bearing_contact_angle_var = tk.StringVar(value="0")
        self.bearing_sideband_count_var = tk.StringVar(value="2")
        self._labeled_entry(self.bearing_frame, "Bilye sayisi (Nb):", self.bearing_num_balls_var, row=0, wide=True)
        self._labeled_entry(self.bearing_frame, "Bilye capi (Bd, mm):", self.bearing_ball_dia_var, row=1, wide=True)
        self._labeled_entry(self.bearing_frame, "Kafes (pitch) capi (Pd, mm):",
                             self.bearing_pitch_dia_var, row=2, wide=True)
        self._labeled_entry(self.bearing_frame, "Temas acisi (derece):",
                             self.bearing_contact_angle_var, row=3, wide=True)
        self._labeled_entry(self.bearing_frame, "Rulman yan bant sayisi (n):",
                             self.bearing_sideband_count_var, row=4, wide=True)
        ttk.Label(
            mod_frame,
            text="Bd/Pd ayni birimde olmalidir. Rulman yan bant sayisi 0 ise,\n"
                 "rulman frekanslari GMF etrafinda yan bant olarak degil, sadece\n"
                 "kendi basina cizgi olarak gosterilir.",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(2, 0))

        self._on_modulation_toggle()  # baslangicta enable/disable durumunu ayarla
        self._on_bearing_toggle()

        # --- Cizgi Gorunumu: her kategori icin renk ve tip ozellestirme -----
        style_frame = self._make_collapsible(left, "9) Cizgi Gorunumu (Renk/Tip)", start_expanded=False)
        ttk.Label(
            style_frame,
            text="Her kategori icin renk, cizgi tipini ve kalinligini\n"
                 "degistirebilirsiniz (varsayilanlar dokunmadiginizda aynen korunur).",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(0, 4))

        self.line_style_vars: dict[str, dict[str, tk.StringVar]] = {}
        self._color_buttons: dict[str, tk.Button] = {}
        self._color_manually_set: dict[str, bool] = {}
        self._linewidth_options: dict[str, dict[str, float]] = {}

        header = ttk.Frame(style_frame)
        header.pack(fill="x")
        ttk.Label(header, text="Kategori", width=16).pack(side="left")
        ttk.Label(header, text="Renk", width=5).pack(side="left")
        ttk.Label(header, text="Tip", width=10).pack(side="left", padx=(4, 0))
        ttk.Label(header, text="Kalinlik").pack(side="left", padx=(4, 0))

        for key, disp_name, def_color, def_ls, def_lw in _STYLE_CATEGORIES:
            row = ttk.Frame(style_frame)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=disp_name, width=16).pack(side="left")

            color_var = tk.StringVar(value=def_color)
            btn = tk.Button(row, width=3, bg=def_color, relief="raised",
                             command=lambda k=key: self._pick_line_color(k))
            btn.pack(side="left", padx=(0, 4))
            self._color_buttons[key] = btn

            ls_var = tk.StringVar(value=_LINESTYLE_CODE_TO_LABEL.get(def_ls, "Duz"))
            if def_ls is not None:
                ls_combo = ttk.Combobox(row, textvariable=ls_var, state="readonly",
                                         values=list(_LINESTYLE_LABEL_TO_CODE.keys()), width=9)
                ls_combo.pack(side="left", padx=(0, 4))

            # Kalinlik: kategorinin KENDI varsayilanina gore olcekli 3 secenek
            # (Ince/Orta/Kalin) — "Orta" = ozgun varsayilan, dokunulmazsa
            # gorunum degismez.
            lw_options = {label: round(def_lw * scale, 2) for label, scale in _LINEWIDTH_SCALE.items()}
            self._linewidth_options[key] = lw_options
            lw_var = tk.StringVar(value="Orta")
            lw_combo = ttk.Combobox(row, textvariable=lw_var, state="readonly",
                                     values=_LINEWIDTH_LABELS, width=6)
            lw_combo.pack(side="left")

            self.line_style_vars[key] = {
                "color": color_var,
                "linestyle": ls_var if def_ls is not None else None,
                "linewidth": lw_var,
            }

        ttk.Separator(style_frame, orient="horizontal").pack(fill="x", pady=(8, 6))
        ttk.Label(
            style_frame,
            text="Dosya Bazli Dogal Mod Renkleri (birlestirilmis modda):",
            font=("TkDefaultFont", 8, "bold"),
        ).pack(anchor="w")
        self.mode_file_color_vars: dict[str, tk.StringVar] = {}
        self._mode_file_color_buttons: dict[str, tk.Button] = {}
        self.mode_file_color_frame = ttk.Frame(style_frame)
        self.mode_file_color_frame.pack(fill="x", pady=(2, 0))
        self._refresh_mode_file_color_pickers()  # baslangicta bilgi mesaji gosterir

        # --- Sonuc secimi (birden fazla step/dosya varsa) --------------------
        result_frame = self._make_collapsible(left, "10) Goruntulenecek Sonuc")
        self.result_selector_var = tk.StringVar()
        self.result_selector = ttk.Combobox(result_frame, textvariable=self.result_selector_var,
                                             state="readonly", values=[])
        self.result_selector.pack(fill="x")
        self.result_selector.bind("<<ComboboxSelected>>", self._on_result_selected)
        # Kutucuk kapaliyken kesilmis metni gostermek icin:
        _HoverTooltip(self.result_selector, lambda: self.result_selector_var.get())
        # Kutucuk ACIKKEN (acilir liste gorunurken), uzerine gelinen HER
        # SATIRIN tam metnini gostermek icin (asil istenen davranis budur):
        self._attach_combobox_dropdown_tooltip(self.result_selector)

        # --- Calistir --------------------------------------------------------
        run_frame = ttk.Frame(left)
        run_frame.pack(fill="x", pady=(4, 0))
        ttk.Button(run_frame, text="CALISTIR (dosyalari yeniden oku ve hesapla)",
                   command=self._run_analysis).pack(fill="x", ipady=6)
        ttk.Button(run_frame, text="Grafigi Guncelle (yalnizca gorsellestirmeyi yeniden ciz)",
                   command=self._redraw_current).pack(fill="x", ipady=4, pady=(4, 0))
        ttk.Button(run_frame, text="Grafigi Kaydet (PNG/PDF)...",
                   command=self._export_figure).pack(fill="x", ipady=4, pady=(4, 0))

        # --- Sag panel: grafik + log --------------------------------------
        plot_container = ttk.Frame(right)
        plot_container.pack(fill="both", expand=True)
        self.plot_container = plot_container

        placeholder = ttk.Label(plot_container, text="Grafik burada gorunecek — CALISTIR'a basin.",
                                 foreground="#888")
        placeholder.pack(expand=True)
        self._placeholder = placeholder

        log_frame = ttk.LabelFrame(right, text="Ozet / Log", padding=4)
        log_frame.pack(fill="both", expand=False, pady=(8, 0))
        self.log_text = scrolledtext.ScrolledText(log_frame, height=12, font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True)

    def _make_collapsible(self, parent, title: str, start_expanded: bool = True) -> ttk.Frame:
        """Ana bolum basliklarini acilir/kapanir (accordion) hale getirir; sol
        paneli daha kompakt tutmak icin kullanilir. LabelFrame'in yerini alir —
        donen 'content' Frame'ine, eskiden LabelFrame'e paketlenen tum ic
        widget'lar aynen paketlenir (cagiran kod tarafinda degisiklik gerekmez)."""
        outer = ttk.Frame(parent, relief="groove", borderwidth=1)
        outer.pack(fill="x", pady=(0, 6))

        header_var = tk.StringVar(value=("\u25BC  " if start_expanded else "\u25B6  ") + title)
        content = ttk.Frame(outer, padding=8)
        state = {"expanded": start_expanded}

        def _toggle() -> None:
            if state["expanded"]:
                content.pack_forget()
                header_var.set("\u25B6  " + title)
            else:
                content.pack(fill="x")
                header_var.set("\u25BC  " + title)
            state["expanded"] = not state["expanded"]
            # Ic cerceve buyuklugu degistigi icin kaydirma alanini guncelle
            outer.update_idletasks()

        header_btn = tk.Button(outer, textvariable=header_var, anchor="w", relief="flat",
                                bg="#DDE6F0", activebackground="#C7D6E8",
                                font=("TkDefaultFont", 9, "bold"), command=_toggle,
                                padx=6, pady=3, cursor="hand2")
        header_btn.pack(fill="x")

        if start_expanded:
            content.pack(fill="x")

        return content

    def _attach_combobox_dropdown_tooltip(self, combobox: ttk.Combobox) -> None:
        """Bir ttk.Combobox ACIKKEN (acilir liste gorunurken), fare hangi
        SATIRIN uzerindeyse o satirin TAM metnini (kutucuk dar oldugu icin
        gorunmeyen kismi dahil) bir tooltip'te gosterir. ttk::combobox'in
        dahili 'popdown' listbox penceresine dogrudan Motion/Leave olaylari
        baglanarak calisir (standart ttk::combobox'ta bu yapi sabittir:
        <popdown>.f.l)."""
        state: dict = {"win": None}

        def _hide(*_args) -> None:
            if state["win"] is not None:
                try:
                    state["win"].destroy()
                except Exception:
                    pass
                state["win"] = None

        def _show_at_pointer(text: str) -> None:
            _hide()
            if not text:
                return
            x = combobox.winfo_pointerx() + 14
            y = combobox.winfo_pointery() + 10
            tw = tk.Toplevel(combobox)
            tw.wm_overrideredirect(True)
            try:
                tw.wm_attributes("-topmost", True)
            except Exception:
                pass
            tw.wm_geometry(f"+{x}+{y}")
            tk.Label(tw, text=text, justify="left", background="#FFFFE0",
                     relief="solid", borderwidth=1, font=("TkDefaultFont", 8),
                     wraplength=520).pack(ipadx=4, ipady=2)
            state["win"] = tw

        def _on_motion(y_str: str) -> None:
            try:
                y = int(float(y_str))
                popdown = combobox.tk.call("ttk::combobox::PopdownWindow", combobox)
                listbox_path = f"{popdown}.f.l"
                idx = int(combobox.tk.call(listbox_path, "nearest", y))
                values = combobox.cget("values")
                if 0 <= idx < len(values):
                    _show_at_pointer(str(values[idx]))
                else:
                    _hide()
            except Exception:
                _hide()

        try:
            motion_cmd = combobox.register(_on_motion)
            hide_cmd = combobox.register(_hide)
            popdown = combobox.tk.call("ttk::combobox::PopdownWindow", combobox)
            listbox_path = f"{popdown}.f.l"
            combobox.tk.call("bind", listbox_path, "<Motion>", f"{motion_cmd} %y")
            combobox.tk.call("bind", listbox_path, "<Leave>", hide_cmd)
            combobox.tk.call("bind", listbox_path, "<ButtonPress>", hide_cmd)
        except Exception:
            pass  # bazi platform/tema kombinasyonlarinda dahili yapi farkli olabilir

    def _labeled_entry(self, parent, label: str, var: tk.StringVar, row: int, wide: bool = False) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=2)
        ttk.Label(frame, text=label, width=26 if wide else 10).pack(side="left")
        ttk.Entry(frame, textvariable=var).pack(side="left", fill="x", expand=True)

    # ------------------------------------------------------------------
    # DOSYA SECIMI
    # ------------------------------------------------------------------
    def _browse_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Abaqus .dat dosyalarini secin (mevcut secime eklenir)",
            filetypes=[("Abaqus .dat dosyalari", "*.dat"), ("Tum dosyalar", "*.*")],
        )
        if paths:
            # Yeni secilen dosyalari MEVCUT listeye ekle (uzerine yazma) —
            # ayni dosya tekrar secilirse yinelenmesin diye sirali dedupe.
            for p in paths:
                if p not in self.dat_paths:
                    self.dat_paths.append(p)
            self.use_demo_var.set(False)
            names = ", ".join(p.split("/")[-1] for p in self.dat_paths)
            self.file_label_var.set(f"{len(self.dat_paths)} dosya secili: {names}")

    def _clear_files(self) -> None:
        self.dat_paths = []
        self.file_label_var.set("Secilmedi (bos birakilirsa DEMO verisi kullanilir)")

    def _on_demo_toggle(self) -> None:
        if self.use_demo_var.get():
            self.dat_paths = []
            self.file_label_var.set("DEMO modu aktif — secili dosyalar yok sayilacak")

    def _on_safety_toggle(self) -> None:
        state = "normal" if self.safety_enabled_var.get() else "disabled"
        self.safety_factor_entry.configure(state=state)

    def _on_resonance_rpm_toggle(self) -> None:
        state = "normal" if self.resonance_rpm_enabled_var.get() else "disabled"
        self.resonance_rpm_entry.configure(state=state)

    def _on_critical_rpm_toggle(self) -> None:
        state = "normal" if self.critical_rpm_enabled_var.get() else "disabled"
        for child in self.critical_rpm_frame.winfo_children():
            for entry in child.winfo_children():
                if isinstance(entry, ttk.Entry):
                    entry.configure(state=state)

    def _on_modulation_toggle(self) -> None:
        state = "normal" if self.modulation_enabled_var.get() else "disabled"
        for child in self.modulation_frame.winfo_children():
            for entry in child.winfo_children():
                if isinstance(entry, ttk.Entry):
                    entry.configure(state=state)
        self._on_bearing_toggle()

    def _on_bearing_toggle(self) -> None:
        # Rulman alt-paneli, hem "Modulasyon analizini goster" hem de
        # "Rulman ariza frekanslarini dahil et" isaretliyse aktif olur.
        state = "normal" if (self.modulation_enabled_var.get() and self.bearing_enabled_var.get()) else "disabled"
        for child in self.bearing_frame.winfo_children():
            for entry in child.winfo_children():
                if isinstance(entry, ttk.Entry):
                    entry.configure(state=state)

    def _pick_line_color(self, key: str) -> None:
        """'Cizgi Gorunumu' panelindeki bir kategori icin renk secici acar ve
        secilen rengi hem degiskende hem de buton arka planinda gunceller."""
        current = self.line_style_vars[key]["color"].get()
        try:
            result = colorchooser.askcolor(color=current, title=f"{key} rengi sec")
        except Exception:
            result = (None, None)
        if result and result[1]:
            self.line_style_vars[key]["color"].set(result[1])
            self._color_buttons[key].configure(bg=result[1])
            self._color_manually_set[key] = True

    def _pick_mode_file_color(self, tag: str) -> None:
        """Birlestirilmis modda, belirli bir dosyanin (F1, F2, ...) dogal mod
        cizgi rengini degistirmek icin renk secici acar."""
        current = self.mode_file_color_vars[tag].get()
        try:
            result = colorchooser.askcolor(color=current, title=f"{tag} dogal mod rengi sec")
        except Exception:
            result = (None, None)
        if result and result[1]:
            self.mode_file_color_vars[tag].set(result[1])
            self._mode_file_color_buttons[tag].configure(bg=result[1])

    def _compute_file_tags(self) -> list[str]:
        """self.analysis_outputs ile AYNI SIRADA, her dosya/step icin
        JENERIK 'F1'/'F2' yerine GERCEK .dat DOSYA ADINDAN turetilmis
        benzersiz kisa etiketler uretir (orn. 'demo_modal', 'demo_modal_2').
        Ayni dosya adindan birden fazla step varsa step etiketiyle, o da
        yetmezse sayisal sonekle ayirt edilir."""
        used: set[str] = set()
        tags: list[str] = []
        for data_i in self.analysis_outputs:
            result = data_i["result"]
            base = re.sub(r"[^A-Za-z0-9_-]+", "_",
                           os.path.splitext(os.path.basename(result.source_file))[0])
            tag = base
            if tag in used:
                tag = f"{base}-{result.step_label}"
            n = 1
            original = tag
            while tag in used:
                n += 1
                tag = f"{original}_{n}"
            used.add(tag)
            tags.append(tag)
        return tags

    def _refresh_mode_file_color_pickers(self) -> None:
        """'Cizgi Gorunumu' panelindeki dosya-bazli mod rengi/isim listesini,
        o an yuklu olan analiz sonuclarina (dosya sayisina) gore yeniden
        olusturur. Birden fazla dosya YOKSA bilgilendirici bir mesaj gosterir.
        Daha once secilmis ozel renkler VE ozel isimler (ayni dosya etiketi
        icin) korunur."""
        for child in self.mode_file_color_frame.winfo_children():
            child.destroy()

        if len(self.analysis_outputs) <= 1:
            ttk.Label(
                self.mode_file_color_frame,
                text="Birden fazla dosya birlestirildiginde (bkz. Bolum 1)\n"
                     "burada dosya basina renk ve isim secimi gorunur.",
                foreground="#777", font=("TkDefaultFont", 8), justify="left",
            ).pack(anchor="w")
            return

        previous_colors = {tag: var.get() for tag, var in self.mode_file_color_vars.items()}
        previous_names = {tag: var.get() for tag, var in getattr(self, "mode_file_name_vars", {}).items()}
        self.mode_file_color_vars = {}
        self._mode_file_color_buttons = {}
        self.mode_file_name_vars = {}

        tags = self._compute_file_tags()
        for i, (tag, data_i) in enumerate(zip(tags, self.analysis_outputs)):
            default_color = previous_colors.get(tag, _MODE_FILE_PALETTE[i % len(_MODE_FILE_PALETTE)])
            default_name = previous_names.get(tag, tag)
            row = ttk.Frame(self.mode_file_color_frame)
            row.pack(fill="x", pady=1)
            color_var = tk.StringVar(value=default_color)
            btn = tk.Button(row, width=3, bg=default_color, relief="raised",
                             command=lambda t=tag: self._pick_mode_file_color(t))
            btn.pack(side="left", padx=(0, 4))
            name_var = tk.StringVar(value=default_name)
            name_entry = ttk.Entry(row, textvariable=name_var, width=20)
            name_entry.pack(side="left", fill="x", expand=True)
            _HoverTooltip(name_entry, lambda l=data_i['label']: f"Kaynak dosya: {l}")
            self.mode_file_color_vars[tag] = color_var
            self._mode_file_color_buttons[tag] = btn
            self.mode_file_name_vars[tag] = name_var
        ttk.Label(
            self.mode_file_color_frame,
            text="Isim kutusuna istediginiz adi yazabilirsiniz — bos birakilirsa\n"
                 "dosya adindan turetilen kisa etiket kullanilir.",
            foreground="#777", font=("TkDefaultFont", 8), justify="left",
        ).pack(anchor="w", pady=(4, 0))

    def _collect_line_styles(self) -> dict[str, dict]:
        """'Cizgi Gorunumu' panelindeki guncel renk/tip/kalinlik secimlerini
        plot_campbell_diagram'in bekledigi
        {"kategori": {"color":..,"linestyle":..,"linewidth":..}} formatina
        cevirir. Ayrica, birlestirilmis modda dosya-bazli mod renklerini
        "mode_by_file" anahtari altinda ekler.

        Ozel durum — "crossing" (rezonans kesisim isareti): kullanici bu
        rengi ELLE degistirmediyse "color" anahtari hic gonderilmez, boylece
        plot_campbell_diagram varsayilan davranisini (kesisimi, kesistigi
        dogal modun rengiyle boyama) uygular. Kullanici rengi degistirdiyse,
        o sabit renk tum kesisimler icin kullanilir (manuel gecersiz kilma)."""
        styles: dict[str, dict] = {}
        for key, vars_ in self.line_style_vars.items():
            entry: dict = {}
            if key == "crossing" and not self._color_manually_set.get("crossing", False):
                pass  # renk gonderilmiyor -> backend'de otomatik (mod rengiyle eslesen) davranis
            else:
                entry["color"] = vars_["color"].get()
            if vars_["linestyle"] is not None:
                label = vars_["linestyle"].get()
                entry["linestyle"] = _LINESTYLE_LABEL_TO_CODE.get(label, "-")
            if vars_.get("linewidth") is not None:
                lw_label = vars_["linewidth"].get()
                entry["linewidth"] = self._linewidth_options.get(key, {}).get(lw_label)
            styles[key] = entry
        if getattr(self, "mode_file_color_vars", None):
            styles["mode_by_file"] = {tag: var.get() for tag, var in self.mode_file_color_vars.items()}
        if getattr(self, "mode_file_name_vars", None):
            styles["mode_display_names"] = {
                tag: var.get().strip() for tag, var in self.mode_file_name_vars.items()
                if var.get().strip()
            }
        return styles

    def _redraw_current(self) -> None:
        """Dosyalari yeniden okumadan, sadece mevcut analiz sonuclarini guncel
        gorsellestirme ayarlariyla (baslik, mod sayisi, safety factor) yeniden
        cizer."""
        if not self.analysis_outputs:
            messagebox.showinfo("Bilgi", "Once CALISTIR ile bir analiz calistirmalisiniz.")
            return
        idx = self.result_selector.current()
        if idx < 0:
            idx = 0
        self._render_result(idx)

    def _export_figure(self) -> None:
        """Su anda ekranda gorunen grafigi, kullanicinin sectigi konuma PNG
        (300 dpi) olarak kaydeder ve ayni ad koku ile bir PDF kopyasi da
        uretir. Otomatik degildir — sadece bu butona basildiginda calisir."""
        if self.canvas is None or not self.canvas.figure.axes:
            messagebox.showinfo("Bilgi", "Kaydedilecek bir grafik yok — once CALISTIR ile bir analiz calistirin.")
            return

        default_name = self._default_export_png or "campbell_diagram.png"
        png_path = filedialog.asksaveasfilename(
            title="Grafigi PNG olarak kaydet",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG resmi", "*.png"), ("Tum dosyalar", "*.*")],
        )
        if not png_path:
            return  # kullanici iptal etti

        pdf_path = re.sub(r"\.png$", "", png_path, flags=re.IGNORECASE) + ".pdf"
        try:
            self.canvas.figure.savefig(png_path, dpi=300, bbox_inches="tight")
            self.canvas.figure.savefig(pdf_path, bbox_inches="tight")
        except Exception as exc:
            messagebox.showerror("Kaydetme Hatasi", f"Grafik kaydedilemedi: {exc}")
            return

        self._log(f"\nGrafik kaydedildi: {png_path} , {pdf_path}")
        messagebox.showinfo("Kaydedildi", f"PNG ve PDF kaydedildi:\n{png_path}\n{pdf_path}")

    # ------------------------------------------------------------------
    # GIRDI OKUMA / VALIDASYON
    # ------------------------------------------------------------------
    def _read_float(self, var: tk.StringVar, label: str) -> float:
        raw = var.get().strip().replace(",", ".")
        try:
            return float(raw)
        except ValueError:
            raise ValueError(f"'{label}' alani gecerli bir sayi degil: {raw!r}")

    def _read_order_list(self) -> list[float]:
        raw = self.orders_var.get().strip()
        if not raw:
            raise ValueError("Order listesi bos olamaz.")
        try:
            return [float(x.strip().replace(",", ".")) for x in raw.split(",") if x.strip() != ""]
        except ValueError:
            raise ValueError(f"Order listesi gecersiz format icin: {raw!r} (ornek: 1,2,3,4,0.5)")

    # ------------------------------------------------------------------
    # ANALIZ CALISTIRMA
    # ------------------------------------------------------------------
    def _run_analysis(self) -> None:
        self.log_text.delete("1.0", tk.END)
        try:
            rpm_min = self._read_float(self.rpm_min_var, "RPM min")
            rpm_max = self._read_float(self.rpm_max_var, "RPM max")
            rpm_step = self._read_float(self.rpm_step_var, "RPM step")
            if rpm_step <= 0:
                raise ValueError("RPM step sifirdan buyuk olmalidir.")
            if rpm_max <= rpm_min:
                raise ValueError("RPM max, RPM min'den buyuk olmalidir.")

            order_list = self._read_order_list()
            temp_coefficient = self._read_float(self.temp_coeff_var, "Sicaklik katsayisi")
            tolerance_pct = self._read_float(self.tolerance_var, "Rezonans tolerans (%)")
            threshold_pct = self._read_float(self.threshold_var, "Capture ratio esigi (%)")
        except ValueError as exc:
            messagebox.showerror("Girdi Hatasi", str(exc))
            return

        # --- Dosyalari parse et (veya demo uret) ---
        try:
            if self.use_demo_var.get() or not self.dat_paths:
                demo_path = "demo_modal.dat"
                _generate_dummy_dat(demo_path)
                demo_paths = [demo_path]
                if self.combine_files_var.get():
                    # 'Tum dosyalari birlestir' isaretliyse, demo modunda da
                    # FARKLI frekans/kutle degerlerine sahip ikinci bir sahte
                    # dosya uretilir; boylece birlestirme ozelligi demo
                    # verisiyle de anlamli sekilde gosterilebilir.
                    demo_path2 = "demo_modal_2.dat"
                    _generate_dummy_dat_variant2(demo_path2)
                    demo_paths.append(demo_path2)
                results = parse_dat_batch(demo_paths)
                self._log(f"[DEMO MODU] Dahili ornek veri kullanildi: {', '.join(demo_paths)}\n")
            else:
                results = parse_dat_batch(self.dat_paths)
        except ParseError as exc:
            messagebox.showerror("Parse Hatasi", str(exc))
            return

        order_lines = generate_order_lines(rpm_min, rpm_max, rpm_step, order_list)

        self.analysis_outputs = []
        selector_labels = []

        for result in results:
            capture_df = compute_capture_ratios(result, threshold_pct=threshold_pct)
            eff_ratio_df = compute_effective_mass_ratio(result)
            scaled_df = apply_temperature_scaling(eff_ratio_df, temp_coefficient)
            crossings = find_resonance_crossings(
                scaled_df, order_lines, freq_col="freq_hz_scaled", tolerance_pct=tolerance_pct
            )

            label = f"{result.source_file} / {result.step_label}"
            selector_labels.append(label)

            self.analysis_outputs.append({
                "label": label,
                "result": result,
                "capture_df": capture_df,
                "scaled_df": scaled_df,
                "crossings": crossings,
                "order_lines": order_lines,
                "rpm_min": rpm_min,
                "rpm_max": rpm_max,
                "rpm_step": rpm_step,
                "temp_coefficient": temp_coefficient,
            })

            self._log(f"\n{'='*66}\n{label}\n{'='*66}")
            self._log("Efektif Kutle/Atalet Yakalama Orani (%):")
            self._log(capture_df.to_string(index=False))
            self._log("\nRezonans Kesisim Noktalari:")
            self._log(crossings.to_string(index=False) if not crossings.empty else "  (kesisim bulunamadi)")

        self._refresh_mode_file_color_pickers()

        # --- Karsilastirma (diff) modu: TAM OLARAK 2 dosya/sonuc yuklendiginde
        #     otomatik olarak devreye girer — hangi modun ne kadar kaydigini
        #     gosteren bir tablo uretir (tasarim degisikligi oncesi/sonrasi
        #     gibi iki .dat dosyasini karsilastirmak icin). ---
        self.comparison_df = None
        if len(self.analysis_outputs) == 2:
            tags = self._compute_file_tags()
            df1 = self.analysis_outputs[0]["scaled_df"]
            df2 = self.analysis_outputs[1]["scaled_df"]
            comparison_df = compute_mode_comparison(
                df1, df2, freq_col="freq_hz_scaled", label_1=tags[0], label_2=tags[1]
            )
            self.comparison_df = comparison_df
            self._log(f"\n{'='*70}\nKARSILASTIRMA MODU: {tags[0]}  vs  {tags[1]}\n{'='*70}")
            self._log(comparison_df.to_string(index=False))
            self._log(
                "\nNot: Eslestirme mode_no sirasina goredir (1. dosyanin 1. modu, "
                "2. dosyanin 1. moduyla karsilastirilir). Tasarim degisikligi "
                "modlarin sirasini fiilen degistirdiyse bu eslestirme yaniltici "
                "olabilir — sonuclari yorumlarken dikkate alin."
            )

        self.result_selector["values"] = selector_labels
        if selector_labels:
            self.result_selector.current(0)
            self._render_result(0)

        self._log(f"\nTamamlandi — {len(self.analysis_outputs)} sonuc hesaplandi.")

    def _on_result_selected(self, _event=None) -> None:
        idx = self.result_selector.current()
        if idx >= 0:
            self._render_result(idx)

    # ------------------------------------------------------------------
    # GRAFIK GOMME (embed) VE DOSYAYA KAYDETME
    # ------------------------------------------------------------------
    def _render_result(self, idx: int) -> None:
        combined_mode = bool(self.combine_files_var.get()) and len(self.analysis_outputs) > 1

        if combined_mode:
            (full_scaled_df, full_crossings, capture_df, order_lines,
             rpm_min, rpm_max, rpm_step, plot_label, safe_stem_base) = self._build_combined_dataset()
        else:
            data = self.analysis_outputs[idx]
            result: DatFileModalResult = data["result"]
            full_scaled_df = data["scaled_df"]
            full_crossings = data["crossings"]
            capture_df = data["capture_df"]
            order_lines = data["order_lines"]
            rpm_min = data["rpm_min"]
            rpm_max = data["rpm_max"]
            rpm_step = data.get("rpm_step", (rpm_max - rpm_min) / 100 or 1.0)
            plot_label = data["label"]
            safe_stem_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{result.source_file}_{result.step_label}")

        # --- Gosterilecek dogal mod sayisi (bos = tumu; birlestirilmis modda
        #     HER DOSYA icin ayri ayri uygulanir) ---
        n_modes_raw = self.n_modes_var.get().strip()
        if n_modes_raw:
            try:
                n_modes = max(1, int(float(n_modes_raw.replace(",", "."))))
            except ValueError:
                messagebox.showwarning(
                    "Gecersiz Deger",
                    f"'Gosterilecek dogal mod sayisi' gecerli bir tam sayi degil: {n_modes_raw!r}. "
                    f"Tum modlar gosterilecek."
                )
                n_modes = len(full_scaled_df)
        else:
            n_modes = len(full_scaled_df)

        if "source_label" in full_scaled_df.columns:
            shown_df = (full_scaled_df.sort_values("mode_no")
                        .groupby("source_label", group_keys=False)
                        .head(n_modes)
                        .reset_index(drop=True))
            shown_keys = set(zip(shown_df["source_label"], shown_df["mode_no"]))
            if not full_crossings.empty and "source_label" in full_crossings.columns:
                shown_crossings = full_crossings[
                    full_crossings.apply(lambda r: (r["source_label"], r["mode_no"]) in shown_keys, axis=1)
                ].reset_index(drop=True)
            else:
                shown_crossings = full_crossings
        else:
            shown_df = full_scaled_df.sort_values("mode_no").head(n_modes).reset_index(drop=True)
            shown_mode_nos = set(shown_df["mode_no"])
            shown_crossings = (
                full_crossings[full_crossings["mode_no"].isin(shown_mode_nos)].reset_index(drop=True)
                if not full_crossings.empty else full_crossings
            )

        # --- Safety factor ayarlari ---
        safety_enabled = bool(self.safety_enabled_var.get())
        safety_factor = 0.15
        if safety_enabled:
            try:
                safety_factor = float(self.safety_factor_var.get().strip().replace(",", "."))
            except ValueError:
                messagebox.showwarning(
                    "Gecersiz Deger",
                    f"Safety factor katsayisi gecerli bir sayi degil: {self.safety_factor_var.get()!r}. "
                    f"Varsayilan 0.15 (±%15) kullanilacak."
                )
                safety_factor = 0.15

        # --- Grafik basligi (kullanici tanimli, serbestce duzenlenebilir) ---
        title = self.title_var.get().strip() or f"Campbell Diyagrami — {plot_label}"

        # --- Eksen etiketleri ve fontlar (kullanici tanimli) ---
        x_axis_label = self.xlabel_var.get().strip() or "Frekans [Hz]"
        y_axis_label = self.ylabel_var.get().strip() or "RPM"
        try:
            axis_label_fontsize = float(self.axis_label_fontsize_var.get().strip().replace(",", "."))
            if axis_label_fontsize <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "Gecersiz Deger",
                f"Eksen basligi font boyutu gecerli bir sayi degil: "
                f"{self.axis_label_fontsize_var.get()!r}. Varsayilan 11 kullanilacak."
            )
            axis_label_fontsize = 11.0
        try:
            axis_tick_fontsize = float(self.axis_tick_fontsize_var.get().strip().replace(",", "."))
            if axis_tick_fontsize <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "Gecersiz Deger",
                f"Eksen sayilari font boyutu gecerli bir sayi degil: "
                f"{self.axis_tick_fontsize_var.get()!r}. Varsayilan 9 kullanilacak."
            )
            axis_tick_fontsize = 9.0
        axis_font_family = self.axis_font_family_var.get().strip() or None

        # --- Kritik RPM araligi (opsiyonel) ---
        critical_rpm_range: Optional[tuple[float, float]] = None
        if self.critical_rpm_enabled_var.get():
            raw_min = self.critical_rpm_min_var.get().strip()
            raw_max = self.critical_rpm_max_var.get().strip()
            if raw_min and raw_max:
                try:
                    crit_min = float(raw_min.replace(",", "."))
                    crit_max = float(raw_max.replace(",", "."))
                    critical_rpm_range = (crit_min, crit_max)
                except ValueError:
                    messagebox.showwarning(
                        "Gecersiz Deger",
                        f"Kritik RPM min/max gecerli sayilar degil: {raw_min!r} / {raw_max!r}. "
                        f"Kritik RPM araligi bu cizimde uygulanmayacak."
                    )
            else:
                messagebox.showwarning(
                    "Eksik Deger",
                    "Kritik RPM araligi acik ama min/max bos birakilmis. "
                    "Bu cizimde kritik RPM araligi uygulanmayacak."
                )

        # --- Rezonans RPM marji (opsiyonel, kesisim-bazli) ---
        resonance_rpm_margin_enabled = bool(self.resonance_rpm_enabled_var.get())
        resonance_rpm_margin_pct = 15.0
        if resonance_rpm_margin_enabled:
            raw_pct = self.resonance_rpm_pct_var.get().strip()
            try:
                resonance_rpm_margin_pct = float(raw_pct.replace(",", "."))
            except ValueError:
                messagebox.showwarning(
                    "Gecersiz Deger",
                    f"Rezonans RPM marji (%) gecerli bir sayi degil: {raw_pct!r}. "
                    f"Varsayilan %15 kullanilacak."
                )
                resonance_rpm_margin_pct = 15.0

        # --- Disli/rulman modulasyon analizi (opsiyonel) ---
        modulation_lines: Optional[dict[str, pd.DataFrame]] = None
        if self.modulation_enabled_var.get():
            raw_teeth = self.gear_teeth_var.get().strip()
            raw_shaft_sb = self.shaft_sideband_count_var.get().strip()
            if not raw_teeth:
                messagebox.showwarning(
                    "Eksik Deger",
                    "Modulasyon analizi acik ama 'Dis sayisi (Z)' bos birakilmis. "
                    "Bu cizimde modulasyon analizi uygulanmayacak."
                )
            else:
                try:
                    num_teeth = int(float(raw_teeth.replace(",", ".")))
                    shaft_sb_count = int(float(raw_shaft_sb.replace(",", "."))) if raw_shaft_sb else 0
                    if num_teeth <= 0:
                        raise ValueError("Dis sayisi sifirdan buyuk olmalidir.")

                    bearing_orders = None
                    bearing_sb_count = 0
                    if self.bearing_enabled_var.get():
                        raw_nb = self.bearing_num_balls_var.get().strip()
                        raw_bd = self.bearing_ball_dia_var.get().strip()
                        raw_pd = self.bearing_pitch_dia_var.get().strip()
                        raw_angle = self.bearing_contact_angle_var.get().strip() or "0"
                        raw_bearing_sb = self.bearing_sideband_count_var.get().strip()
                        if not (raw_nb and raw_bd and raw_pd):
                            messagebox.showwarning(
                                "Eksik Deger",
                                "Rulman ariza frekanslari acik ama bilye sayisi/capi veya "
                                "kafes capi bos birakilmis. Bu cizimde rulman frekanslari "
                                "uygulanmayacak."
                            )
                        else:
                            num_balls = int(float(raw_nb.replace(",", ".")))
                            ball_dia = float(raw_bd.replace(",", "."))
                            pitch_dia = float(raw_pd.replace(",", "."))
                            contact_angle = float(raw_angle.replace(",", "."))
                            bearing_sb_count = int(float(raw_bearing_sb.replace(",", "."))) if raw_bearing_sb else 0
                            bearing_orders = compute_bearing_fault_orders(
                                num_balls, ball_dia, pitch_dia, contact_angle
                            )

                    modulation_lines = generate_modulation_lines(
                        rpm_min=rpm_min, rpm_max=rpm_max, rpm_step=rpm_step,
                        num_teeth=num_teeth, shaft_sideband_count=shaft_sb_count,
                        bearing_orders=bearing_orders, bearing_sideband_count=bearing_sb_count,
                    )

                    # Modulasyon cizgileriyle gosterilen modlar arasindaki kesisimleri
                    # de ana kesisim mekanizmasiyla (ayni tolerans, ayni gorsel
                    # isaret) tespit edip mevcut kesisim tablosuna ekle.
                    tol_raw = self.tolerance_var.get().strip()
                    try:
                        tol_pct = float(tol_raw.replace(",", ".")) if tol_raw else 1.0
                    except ValueError:
                        tol_pct = 1.0
                    modulation_crossings = find_resonance_crossings(
                        shown_df, modulation_lines, freq_col="freq_hz_scaled", tolerance_pct=tol_pct
                    )
                    if not modulation_crossings.empty:
                        self._log("\nModulasyon Kaynakli Kesisimler:")
                        self._log(modulation_crossings.to_string(index=False))
                        shown_crossings = pd.concat(
                            [shown_crossings, modulation_crossings], ignore_index=True
                        ) if not shown_crossings.empty else modulation_crossings
                except ValueError as exc:
                    messagebox.showwarning(
                        "Gecersiz Deger",
                        f"Modulasyon/rulman girdilerinde hata: {exc}. "
                        f"Bu cizimde modulasyon analizi uygulanmayacak."
                    )
                    modulation_lines = None

        safe_stem = safe_stem_base
        # Varsayilan dosya adlarini "Grafigi Kaydet" butonu icin sakla —
        # ARTIK her render'da otomatik diske YAZILMIYOR (kullanici istedigi
        # zaman butona basarak PNG/PDF uretir).
        self._default_export_png = f"{safe_stem}_campbell_diagram.png"
        self._default_export_pdf = f"{safe_stem}_campbell_diagram.pdf"

        # --- Legend/Yakalama-Orani kutusu konumunu VE eksen cift-tik
        #     duzenlemelerini bir onceki cizimden oku (kullanici
        #     suruklediyse/degistirdiyse, CALISTIR/Grafigi Guncelle bunu
        #     SIFIRLAMAZ — sadece degisen degerler yenilenir) ---
        legend_bbox_to_anchor = None
        capture_box_xy = None
        prev_x_override = None
        prev_y_override = None
        if self.canvas is not None and self.canvas.figure.axes:
            prev_fig = self.canvas.figure
            prev_ax = prev_fig.axes[0]
            prev_legend = getattr(prev_ax, "_campbell_legend", None) or prev_ax.get_legend()
            if prev_legend is not None:
                try:
                    bbox_px = prev_legend.get_window_extent()
                    bbox_axes = bbox_px.transformed(prev_ax.transAxes.inverted())
                    legend_bbox_to_anchor = (bbox_axes.x0, bbox_axes.y1)
                except Exception:
                    legend_bbox_to_anchor = None
            prev_capture_ann = getattr(prev_ax, "_campbell_capture_annotation", None)
            if prev_capture_ann is not None:
                try:
                    capture_box_xy = tuple(prev_capture_ann.xyann)
                except Exception:
                    capture_box_xy = None
            prev_x_override = getattr(prev_fig, "_campbell_xaxis_override", None)
            prev_y_override = getattr(prev_fig, "_campbell_yaxis_override", None)

        x_axis_label_final = (prev_x_override or {}).get("label", self.xlabel_var.get().strip() or "Frekans [Hz]")
        y_axis_label_final = (prev_y_override or {}).get("label", self.ylabel_var.get().strip() or "RPM")

        fig = plot_campbell_diagram(
            mode_freqs=shown_df,
            order_lines=order_lines,
            crossings=shown_crossings,
            rpm_min=rpm_min,
            rpm_max=rpm_max,
            capture_ratio_df=capture_df,
            title=title,
            safety_enabled=safety_enabled,
            safety_factor=safety_factor,
            critical_rpm_range=critical_rpm_range,
            resonance_rpm_margin_enabled=resonance_rpm_margin_enabled,
            resonance_rpm_margin_pct=resonance_rpm_margin_pct,
            modulation_lines=modulation_lines,
            line_styles=self._collect_line_styles(),
            legend_bbox_to_anchor=legend_bbox_to_anchor,
            capture_box_xy=capture_box_xy,
            x_axis_label=x_axis_label_final,
            y_axis_label=y_axis_label_final,
            axis_label_fontsize=axis_label_fontsize,
            axis_tick_fontsize=axis_tick_fontsize,
            axis_font_family=axis_font_family,
            x_axis_color=(prev_x_override or {}).get("color"),
            y_axis_color=(prev_y_override or {}).get("color"),
            x_axis_fontsize=(prev_x_override or {}).get("fontsize"),
            y_axis_fontsize=(prev_y_override or {}).get("fontsize"),
            x_axis_font_family=(prev_x_override or {}).get("font_family"),
            y_axis_font_family=(prev_y_override or {}).get("font_family"),
            x_tick_interval=(prev_x_override or {}).get("tick_interval"),
            y_tick_interval=(prev_y_override or {}).get("tick_interval"),
            save_path_png=None,   # otomatik kayit YOK — "Grafigi Kaydet" butonuyla istege bagli
            save_path_pdf=None,
            show=False,
        )

        # onceki canvas'i temizle
        if self._placeholder is not None:
            self._placeholder.destroy()
            self._placeholder = None
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        if self.toolbar is not None:
            self.toolbar.destroy()

        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_container)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        plt.close(fig)  # tkinter kendi canvas'inda tutuyor, pyplot referansini kapat

        self._log(f"\nGrafik guncellendi (gosterilen mod sayisi: {len(shown_df)}/{len(full_scaled_df)}, "
                  f"safety factor: {'acik ±%.0f%%' % (safety_factor*100) if safety_enabled else 'kapali'}). "
                  f"PNG/PDF olarak kaydetmek icin 'Grafigi Kaydet' butonunu kullanin.")


    def _build_combined_dataset(self):
        """Tum yuklu .dat dosyalarinin/step'lerinin mod verilerini TEK bir
        veri kumesinde birlestirir (mod etiketleri dosya kisaltmasiyla, orn.
        'demo_modal-M1', gercek dosya adindan turetilir); boylece hepsi ayni Campbell diyagraminda gosterilebilir.
        RPM Tanimi/order_lines tum dosyalar icin ortak (global) oldugundan
        ilk sonuctan alinir. Capture ratio kutusu, her dosyanin kendi
        yakalama oranini 'yon' sutununu dosya etiketiyle onekleyerek
        (orn. 'F1-X') AYNI cizim kodu degistirilmeden gosterir."""
        scaled_parts = []
        crossing_parts = []
        synthetic_capture_rows = []

        tags = self._compute_file_tags()
        for tag, data_i in zip(tags, self.analysis_outputs):
            df_i = data_i["scaled_df"].copy()
            df_i["source_label"] = data_i["label"]
            df_i["file_tag"] = tag
            scaled_parts.append(df_i)

            cr_i = data_i["crossings"]
            if not cr_i.empty:
                cr_i = cr_i.copy()
                cr_i["source_label"] = data_i["label"]
                crossing_parts.append(cr_i)

            for _, r in data_i["capture_df"].iterrows():
                synthetic_capture_rows.append({
                    "yon": f"{tag}-{r['yon']}",
                    "total_effective": r["total_effective"],
                    "referans_deger": r["referans_deger"],
                    "oran_%": r["oran_%"],
                    "durum": r["durum"],
                })

        full_scaled_df = pd.concat(scaled_parts, ignore_index=True) if scaled_parts else pd.DataFrame()
        full_crossings = (pd.concat(crossing_parts, ignore_index=True)
                          if crossing_parts else pd.DataFrame())
        capture_df = pd.DataFrame(synthetic_capture_rows) if synthetic_capture_rows else None

        first = self.analysis_outputs[0]
        order_lines = first["order_lines"]
        rpm_min = first["rpm_min"]
        rpm_max = first["rpm_max"]
        rpm_step = first.get("rpm_step", (rpm_max - rpm_min) / 100 or 1.0)
        plot_label = f"{len(self.analysis_outputs)} dosya birlestirildi"
        safe_stem_base = "combined"

        return (full_scaled_df, full_crossings, capture_df, order_lines,
                rpm_min, rpm_max, rpm_step, plot_label, safe_stem_base)

    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)



def main() -> None:
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except tk.TclError:
        pass
    app = CampbellDiagramApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
