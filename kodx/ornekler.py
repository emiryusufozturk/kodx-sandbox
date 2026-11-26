"""Görev metnindeki örnekleri teste çevirir.

Modelin yazdığı testler yanlış olabilir, görevin kendi örnekleri değil. O yüzden
ayrı ve güvenilir test sayılırlar. Doctest, `f(x) == y`, `f(x) -> y`, `f(x) returns y`
gibi biçimler tanınır. Hiçbir şey uydurulmaz, her örnek metinden birebir okunur.
"""

from __future__ import annotations

import ast
import doctest
import re
import textwrap

ORNEK_ON_EK = "test_ornek_"
_OK = r"(?:==>|=>|->|➞|➡|→|==|(?<![=!<>])=(?!=)|\s(?:should\s+)?returns?\b)"
_SATIR = re.compile(rf"^\s*(?:>>>\s*)?(?:[#*>-]\s*)?([A-Za-z_]\w*\(.*\))\s*{_OK}\s*(.+?)\s*$")

_YARDIMCI = '''
def _kodx_esit(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) <= 1e-6 * max(1.0, abs(b))
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_kodx_esit(x, y) for x, y in zip(a, b))
    return a == b
'''


# Örneğin dışını saran, değeri değiştirmeden biçimleyen güvenli yerleşikler:
#   >>> round(find_zero([1, 2]), 2)      >>> sorted(f(x))      >>> len(f(x))
GUVENLI = frozenset({"round", "abs", "len", "sorted", "list", "tuple", "set", "frozenset", "dict",
                     "min", "max", "sum", "str", "int", "float", "bool"})


def _gecerli(cagri: str, beklenen: str, tanimli: set[str]) -> bool:
    """Geçerli örnek: en dışta bir çağrı; içindeki çağrıların en az biri görevdeki bir fonksiyon,
    diğerleri güvenli yerleşik; serbest değişken, öznitelik, lambda yok (test kendi başına çalışmalı)."""
    try:
        agac = ast.parse(cagri, mode="eval")
        ast.literal_eval(beklenen)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    if not isinstance(agac.body, ast.Call):
        return False
    fonk_adlari: set[int] = set()
    hedefler: set[str] = set()
    for d in ast.walk(agac):
        if isinstance(d, ast.Call):
            if not isinstance(d.func, ast.Name):
                return False
            fonk_adlari.add(id(d.func))
            if d.func.id not in GUVENLI:
                hedefler.add(d.func.id)
        elif isinstance(d, (ast.Attribute, ast.Lambda, ast.NamedExpr, ast.Starred)):
            return False
    for d in ast.walk(agac):  # çağrı adı olmayan isim = tanımsız değişken (önceki doctest satırı vb.)
        if isinstance(d, ast.Name) and id(d) not in fonk_adlari:
            return False
    if not hedefler:
        return False
    return not tanimli or hedefler <= tanimli


def _esitlik_ayir(kaynak: str) -> tuple[str, str] | None:
    """'f(x) == y' kaynağını (çağrı, beklenen) çiftine ayırır."""
    try:
        agac = ast.parse(kaynak, mode="eval").body
    except SyntaxError:
        return None
    if (isinstance(agac, ast.Compare) and len(agac.ops) == 1 and isinstance(agac.ops[0], ast.Eq)
            and isinstance(agac.left, ast.Call)):
        return ast.unparse(agac.left), ast.unparse(agac.comparators[0])
    return None


def belirsiz_tek(beklenen: str) -> bool:
    """("Venus") gibi: parantezli tek değer: yazar muhtemelen tek elemanlı tuple kastetti."""
    b = beklenen.strip()
    if not (b.startswith("(") and b.endswith(")")):
        return False
    try:
        return not isinstance(ast.literal_eval(b), tuple)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def ornekleri_cikar(metin: str) -> list[tuple[str, str]]:
    """Görev metninden (çağrı, beklenen) çiftleri."""
    tanimli = set(re.findall(r"\bdef\s+([A-Za-z_]\w*)\s*\(", metin))
    adaylar: list[tuple[str, str]] = []
    # 1) Standart doctest ayrıştırıcı, her docstring ayrı denenir (biri bozuksa diğerleri etkilenmez)
    parser = doctest.DocTestParser()
    bloklar = re.findall(r'("""|\'\'\')(.*?)\1', metin, re.S) or [("", metin)]
    for _, blok in bloklar:
        try:
            for ex in parser.get_examples(textwrap.dedent(blok)):
                beklenen = ex.want.strip()
                if beklenen and not beklenen.startswith("Traceback"):
                    adaylar.append((ex.source.strip(), " ".join(beklenen.split())))
                elif not beklenen:  # >>> f(x) == y   (çıktı satırı yok, karşılaştırma kaynağın içinde)
                    ikili = _esitlik_ayir(ex.source.strip())
                    if ikili:
                        adaylar.append(ikili)
        except ValueError:
            pass
    # 2) Yedek: satır satır tarama (biçimi bozuk docstring'ler için)
    satirlar = metin.splitlines()
    for i, s in enumerate(satirlar):
        m = re.match(r"^(\s*)>>>\s?(.*)$", s)
        if not m or i + 1 >= len(satirlar):
            continue
        sonraki = satirlar[i + 1].strip()
        if not sonraki or sonraki.startswith(">>>") or sonraki.startswith("Traceback"):
            continue
        adaylar.append((m.group(2).strip(), sonraki))
    # Satır içi oklar: f(x) ➞ y  (">>> f(x) == y" doctest'te yakalandı ama bozuk girintide buradan da gelir)
    for s in satirlar:
        if s.lstrip().startswith("def "):
            continue
        m = _SATIR.match(s)
        if m:
            adaylar.append((m.group(1).strip(), m.group(2).strip().rstrip(".,;")))
    sonuc, gorulen = [], set()
    for cagri, beklenen in adaylar:
        if not _gecerli(cagri, beklenen, tanimli):
            continue
        anahtar = (ast.unparse(ast.parse(cagri, mode="eval")), repr(ast.literal_eval(beklenen)))
        if anahtar not in gorulen:  # doctest ve satır taraması aynı örneği iki kez bulabilir
            gorulen.add(anahtar)
            sonuc.append((cagri, beklenen))
    return sonuc[:20]


def ornek_test_kodu(metin: str) -> tuple[str, int]:
    """Örneklerden test dosyası parçası üretir. (kod, örnek sayısı)."""
    ornekler = ornekleri_cikar(metin)
    if not ornekler:
        return "", 0
    govde = ["from solution import *", _YARDIMCI]
    for n, (cagri, beklenen) in enumerate(ornekler, 1):
        # Çok satırlı çağrıyı tek satıra indir; metinde geçen tırnak/süslü parantez
        # test dosyasının sözdizimini bozmasın diye mesaj repr ile verilir.
        cagri = ast.unparse(ast.parse(cagri, mode="eval"))
        iki_okuma = belirsiz_tek(beklenen)
        beklenen = repr(ast.literal_eval(beklenen))
        kosul = ("_kodx_esit(gelen, beklenen) or _kodx_esit(gelen, (beklenen,))" if iki_okuma
                 else "_kodx_esit(gelen, beklenen)")
        govde.append(
            f"def {ORNEK_ON_EK}{n}():\n"
            f"    gelen = {cagri}\n"
            f"    beklenen = {beklenen}\n"
            f"    assert {kosul}, \"%s: gelen=%r beklenen=%r\" % ({cagri!r}, gelen, beklenen)\n")
    return "\n".join(govde), len(ornekler)


def ornek_mi(test_adi: str) -> bool:
    return test_adi.startswith(ORNEK_ON_EK)

