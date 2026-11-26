"""RAG indeksi: parçalama, bağlam başlıkları, sembol grafiği, BM25, vektörler.

Kod sembol sembol parçalanır (Python'da ast, diğer dillerde imza + parantez eşleme).
Her parçaya bağlam başlığı eklenir. İndeks artımlı.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

KOD_UZANTI = {".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".c", ".h", ".cpp", ".hpp", ".cc",
              ".java", ".kt", ".go", ".rs", ".cs", ".php", ".rb", ".sh", ".lua", ".swift", ".dart"}
METIN_UZANTI = {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".html", ".css", ".ipynb"}
ATLA_KLASOR = {".git", "node_modules", "__pycache__", "venv", ".venv", "env", "dist",
               "build", ".idea", ".vscode", ".mypy_cache", ".pytest_cache", "site-packages",
               "calismalar", ".kodx"}
MAKS_DOSYA = 800_000
PENCERE, ORTUSME = 60, 15
BUYUK_BLOK = 120

_DUR = {"the", "and", "for", "with", "this", "that", "from", "import", "return", "def",
        "self", "none", "true", "false", "class", "not", "are", "was", "bir", "ve", "ile",
        "bu", "için", "de", "da", "file", "function"}

Embedder = Callable[[list[str]], list[list[float]]]


def tokenize(metin: str) -> list[str]:
    """Kod dostu tokenizer: parse_config -> parse_config, parse, config;
    parseConfig -> parseconfig, parse, config."""
    cikti = []
    for kelime in re.findall(r"[A-Za-z_ÇĞİÖŞÜçğıöşü][\wÇĞİÖŞÜçğıöşü]*|\d+", metin):
        kucuk = kelime.lower()
        parcalar = re.findall(r"[A-ZÇĞİÖŞÜ]?[a-zçğıöşü]+|[A-ZÇĞİÖŞÜ]+(?![a-zçğıöşü])|\d+",
                              kelime.replace("_", " "))
        parcalar = [p.lower() for p in parcalar]
        if len(parcalar) > 1 and len(kucuk) > 2:
            cikti.append(kucuk)  # tam tanımlayıcı da token: kesin eşleşme ödülü
        cikti.extend(p for p in parcalar if len(p) > 1)
    return [t for t in cikti if t not in _DUR]


@dataclass
class Parca:
    path: str
    start: int
    end: int
    text: str
    tur: str = "pencere"        # fonksiyon|sinif|metot|modul|pencere|bolum|paragraf
    sembol: str = ""            # "Sinif.metot" ya da "fonk"
    imza: str = ""
    baglam: str = ""            # sezgisel başlık
    llm_baglam: str = ""        # LLM'in yazdığı bağlam (opsiyonel)
    cagrilar: list[str] = field(default_factory=list)
    id: str = ""

    def __post_init__(self):
        if not self.id:
            h = hashlib.sha1(f"{self.path}:{self.start}:{self.text}".encode()).hexdigest()
            self.id = h[:14]

    def baslik(self) -> str:
        s = f"{self.path}:{self.start}-{self.end}"
        return f"{s} ({self.sembol})" if self.sembol else s

    def arama_metni(self) -> str:
        return "\n".join(x for x in (self.baglam, self.llm_baglam, self.path, self.text) if x)

    def icerik_hash(self) -> str:
        return hashlib.sha1((self.arama_metni()).encode()).hexdigest()[:16]


# ======================================================================
# Parçalama
# ======================================================================
def _pencere(yol, satirlar, ofset=0, baglam="") -> list[Parca]:
    parcalar, i = [], 0
    while i < len(satirlar):
        j = min(i + PENCERE, len(satirlar))
        metin = "\n".join(satirlar[i:j]).strip()
        if metin:
            parcalar.append(Parca(yol, ofset + i + 1, ofset + j, metin, "pencere", baglam=baglam))
        if j == len(satirlar):
            break
        i = j - ORTUSME
    return parcalar


def _kalan_parcalar(yol: str, satirlar: list[str], kapsanan: set[int], baglam: str,
                    tur: str = "modul") -> list[Parca]:
    """Hiçbir sembol parçasına girmeyen satırları (1-tabanlı `kapsanan` dışı)
    bitişik gruplar halinde, doğru satır numaralarıyla parçalar."""
    parcalar, grup_bas = [], None
    for no in range(1, len(satirlar) + 2):
        icinde = no <= len(satirlar) and no not in kapsanan
        if icinde and grup_bas is None:
            grup_bas = no
        elif not icinde and grup_bas is not None:
            grup = satirlar[grup_bas - 1:no - 1]
            dolu = [x for x in grup if x.strip() and x.strip() not in ("}", "};", "{")]
            if dolu:
                # baştaki/sondaki boş satırları kırp
                while grup and not grup[0].strip():
                    grup, grup_bas = grup[1:], grup_bas + 1
                while grup and not grup[-1].strip():
                    grup = grup[:-1]
                for pp in _pencere(yol, grup, ofset=grup_bas - 1, baglam=baglam):
                    pp.tur = tur
                    parcalar.append(pp)
            grup_bas = None
    return parcalar


def _doc_ilk(dugum) -> str:
    try:
        d = ast.get_docstring(dugum) or ""
    except TypeError:
        return ""
    return d.strip().splitlines()[0][:150] if d.strip() else ""


def _cagrilar(dugum) -> list[str]:
    adlar = set()
    for d in ast.walk(dugum):
        if isinstance(d, ast.Call):
            f = d.func
            if isinstance(f, ast.Name):
                adlar.add(f.id)
            elif isinstance(f, ast.Attribute):
                adlar.add(f.attr)
    return sorted(adlar)


def _python_parcala(yol: str, kaynak: str) -> list[Parca]:
    satirlar = kaynak.splitlines()
    try:
        agac = ast.parse(kaynak)
    except SyntaxError:
        return _pencere(yol, satirlar, baglam=f"File: {yol}")
    modul_doc = _doc_ilk(agac)
    dosya_bas = f"File: {yol}" + (f" - {modul_doc}" if modul_doc else "")
    parcalar, kapsanan = [], set()

    def blok(d):
        bas = min([d.lineno] + [x.lineno for x in getattr(d, "decorator_list", [])])
        return bas, d.end_lineno or d.lineno

    def fonk_parca(d, sinif=None, sinif_doc=""):
        bas, son = blok(d)
        sembol = f"{sinif}.{d.name}" if sinif else d.name
        imza = satirlar[d.lineno - 1].strip()
        doc = _doc_ilk(d)
        b = dosya_bas
        if sinif:
            b += f" | Class {sinif}" + (f" - {sinif_doc}" if sinif_doc else "")
        b += f" | {'Method' if sinif else 'Function'} {imza}" + (f" - {doc}" if doc else "")
        govde = satirlar[bas - 1:son]
        if len(govde) > BUYUK_BLOK * 2:
            return [Parca(yol, p.start, p.end, p.text, "pencere", sembol, imza, b, cagrilar=_cagrilar(d))
                    for p in _pencere(yol, govde, ofset=bas - 1)]
        return [Parca(yol, bas, son, "\n".join(govde), "metot" if sinif else "fonksiyon",
                      sembol, imza, b, cagrilar=_cagrilar(d))]

    for d in agac.body:
        if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parcalar += fonk_parca(d)
            kapsanan.update(range(blok(d)[0], blok(d)[1] + 1))
        elif isinstance(d, ast.ClassDef):
            bas, son = blok(d)
            kapsanan.update(range(bas, son + 1))
            doc = _doc_ilk(d)
            imza = satirlar[d.lineno - 1].strip()
            if son - bas + 1 <= BUYUK_BLOK:
                parcalar.append(Parca(yol, bas, son, "\n".join(satirlar[bas - 1:son]), "sinif",
                                      d.name, imza, f"{dosya_bas} | Class {imza}" + (f" - {doc}" if doc else ""),
                                      cagrilar=_cagrilar(d)))
                continue
            # Büyük sınıf: başlık + metotlar ayrı
            metotlar = [m for m in d.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            ilk_metot = min((blok(m)[0] for m in metotlar), default=son + 1)
            parcalar.append(Parca(yol, bas, ilk_metot - 1, "\n".join(satirlar[bas - 1:ilk_metot - 1]),
                                  "sinif", d.name, imza,
                                  f"{dosya_bas} | Class {imza}" + (f" - {doc}" if doc else "")
                                  + " | methods: " + ", ".join(m.name for m in metotlar)))
            for m in metotlar:
                parcalar += fonk_parca(m, d.name, doc)

    parcalar += _kalan_parcalar(yol, satirlar, kapsanan,
                                dosya_bas + " | module level (imports, constants)")
    return parcalar


# Süslü parantezli diller için fonksiyon/sınıf başlangıç kalıpları
_SUSLU_KALIPLAR = [
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)\s*\("),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>"),
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?(\w+)\s*\("),
    re.compile(r"^\s*(?:(?:public|private|protected|internal|override|open|suspend|inline)\s+)*fun\s+(?:<[^>]+>\s*)?(?:\w+\.)?(\w+)\s*\("),
    re.compile(r"^\s*(?:(?:public|private|protected|static)\s+)*function\s+(\w+)\s*\("),
    re.compile(r"^\s*(?:(?:public|private|protected|static|final|virtual|override|async|internal|"
               r"abstract|sealed|extern|inline|constexpr|unsafe)\s+)*"
               r"[\w:<>\[\],\*&\s]+?\s+[\*&]*(\w+)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>]+\s*)?\{?\s*$"),
]
_SINIF_KALIP = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|abstract\s+|final\s+|data\s+|pub\s+)*"
                          r"(?:class|struct|interface|enum|impl|trait|object)\s+(\w+)")
_ANAHTAR = {"if", "for", "while", "switch", "catch", "return", "else", "do", "sizeof", "new", "using"}


def _kapanis_bul(satirlar: list[str], bas: int) -> int | None:
    """bas satırından itibaren ilk '{'ı bulup eşleşen '}' satırını döndürür."""
    derinlik, acildi = 0, False
    for i in range(bas, min(len(satirlar), bas + 2000)):
        satir = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*$', "", satirlar[i])
        for ch in satir:
            if ch == "{":
                derinlik += 1
                acildi = True
            elif ch == "}":
                derinlik -= 1
                if acildi and derinlik == 0:
                    return i
        if not acildi and i - bas >= 3:
            return None
    return None


def _suslu_parcala(yol: str, kaynak: str) -> list[Parca]:
    satirlar = kaynak.splitlines()
    dosya_bas = f"File: {yol}"
    siniflar = []  # (bas, son, ad)
    for i, s in enumerate(satirlar):
        m = _SINIF_KALIP.match(s)
        if m:
            son = _kapanis_bul(satirlar, i)
            if son is not None:
                siniflar.append((i, son, m.group(1)))
    adaylar = []
    for i, s in enumerate(satirlar):
        if len(s) > 300 or s.rstrip().endswith(";"):
            continue
        for kalip in _SUSLU_KALIPLAR:
            m = kalip.match(s)
            if m and m.group(1) not in _ANAHTAR:
                son = _kapanis_bul(satirlar, i)
                if son is not None and son > i:
                    adaylar.append((i, son, m.group(1)))
                break
    parcalar, kapsanan = [], set()
    for bas, son, ad in sorted(adaylar):
        if bas in kapsanan:
            continue  # dış fonksiyon zaten aldı
        sinif = next((c for c in siniflar if c[0] < bas <= c[1]), None)
        sembol = f"{sinif[2]}.{ad}" if sinif else ad
        imza = satirlar[bas].strip()
        b = dosya_bas + (f" | Class {sinif[2]}" if sinif else "") + f" | Function {imza[:150]}"
        govde = satirlar[bas:son + 1]
        cagri = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", "\n".join(govde[1:]))) - _ANAHTAR)
        if len(govde) > BUYUK_BLOK * 2:
            parcalar += [Parca(yol, p.start, p.end, p.text, "pencere", sembol, imza, b, cagrilar=cagri)
                         for p in _pencere(yol, govde, ofset=bas)]
        else:
            parcalar.append(Parca(yol, bas + 1, son + 1, "\n".join(govde),
                                  "metot" if sinif else "fonksiyon", sembol, imza, b, cagrilar=cagri))
        kapsanan.update(range(bas, son + 1))
    parcalar += _kalan_parcalar(yol, satirlar, {i + 1 for i in kapsanan},
                                dosya_bas + " | top level", tur="pencere")
    return parcalar


def _markdown_parcala(yol: str, kaynak: str, maks: int = 1800) -> list[Parca]:
    satirlar = kaynak.splitlines()
    bolumler, yol_basliklar, bas, tampon = [], [], 1, []

    def kapat(son):
        metin = "\n".join(tampon).strip()
        if metin:
            bolumler.append((bas, son, " > ".join(yol_basliklar), metin))

    for i, s in enumerate(satirlar, 1):
        m = re.match(r"^(#{1,6})\s+(.*)", s)
        if m:
            kapat(i - 1)
            seviye = len(m.group(1))
            yol_basliklar = yol_basliklar[:seviye - 1] + [m.group(2).strip()]
            bas, tampon = i, [s]
        else:
            tampon.append(s)
    kapat(len(satirlar))
    parcalar = []
    for b, s, baslik, metin in bolumler:
        baglam = f"File: {yol}" + (f" | Section: {baslik}" if baslik else "")
        if len(metin) <= maks:
            parcalar.append(Parca(yol, b, s, metin, "bolum", baslik, baglam=baglam))
        else:
            for p in _paragraf_parcala(yol, metin, maks):
                parcalar.append(Parca(yol, b + p.start - 1, b + p.end - 1, p.text, "bolum",
                                      baslik, baglam=baglam))
    return parcalar


def _paragraf_parcala(yol: str, kaynak: str, maks: int = 1500) -> list[Parca]:
    parcalar, tampon, bas, satir_no = [], [], 1, 1
    for paragraf in re.split(r"\n\s*\n", kaynak):
        n = paragraf.count("\n") + 2
        if tampon and sum(map(len, tampon)) + len(paragraf) > maks:
            parcalar.append(Parca(yol, bas, satir_no - 1, "\n\n".join(tampon), "paragraf",
                                  baglam=f"File: {yol}"))
            tampon, bas = [], satir_no
        tampon.append(paragraf[:maks * 2])
        satir_no += n
    if tampon:
        parcalar.append(Parca(yol, bas, satir_no - 1, "\n\n".join(tampon), "paragraf",
                              baglam=f"File: {yol}"))
    return [p for p in parcalar if p.text.strip()]


def _notebook_metni(kaynak: str) -> str:
    try:
        nb = json.loads(kaynak)
        return "\n\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
    except (json.JSONDecodeError, AttributeError):
        return ""


def dosya_parcala(yol: str, kaynak: str) -> list[Parca]:
    uz = os.path.splitext(yol)[1].lower()
    if uz == ".py":
        return _python_parcala(yol, kaynak)
    if uz == ".ipynb":
        return _python_parcala(yol, _notebook_metni(kaynak))
    if uz in (".md", ".rst"):
        return _markdown_parcala(yol, kaynak)
    if uz in KOD_UZANTI and uz not in (".sh", ".lua", ".rb"):
        return _suslu_parcala(yol, kaynak)
    if uz in KOD_UZANTI:
        return _pencere(yol, kaynak.splitlines(), baglam=f"File: {yol}")
    return _paragraf_parcala(yol, kaynak)


def dosyalari_bul(kok: str) -> list[tuple[str, Path]]:
    kok_p = Path(kok)
    if kok_p.is_file():
        return [(kok_p.name, kok_p)]
    sonuc = []
    for dizin, klasorler, dosyalar in os.walk(kok_p):
        klasorler[:] = sorted(k for k in klasorler if k not in ATLA_KLASOR and not k.startswith("."))
        for d in sorted(dosyalar):
            if d.startswith("kodx_") and d.endswith(".json"):
                continue  # kendi indeks/kayıt dosyalarımız
            p = Path(dizin) / d
            if p.suffix.lower() in KOD_UZANTI | METIN_UZANTI:
                try:
                    if p.stat().st_size <= MAKS_DOSYA:
                        sonuc.append((str(p.relative_to(kok_p)), p))
                except OSError:
                    pass
    return sonuc


# ======================================================================
# İndeks
# ======================================================================
class Index:
    def __init__(self, parcalar: list[Parca], vektorler: dict[str, list[float]] | None = None,
                 embed_model: str | None = None, imzalar: dict | None = None, kok: str = "",
                 k1: float = 1.5, b: float = 0.75):
        self.parcalar = parcalar
        self.vektorler = vektorler or {}
        self.embed_model = embed_model
        self.imzalar = imzalar or {}       # path -> [mtime, boyut]
        self.kok = kok
        self.k1, self.b = k1, b
        self._hazirla()

    def _hazirla(self):
        self._belgeler = [Counter(tokenize(p.arama_metni())) for p in self.parcalar]
        self._uzunluk = [sum(c.values()) for c in self._belgeler]
        self._ort = (sum(self._uzunluk) / len(self._uzunluk)) if self._uzunluk else 0.0
        df = Counter()
        for c in self._belgeler:
            df.update(c.keys())
        n = len(self._belgeler)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._tanim: dict[str, list[int]] = {}
        for i, p in enumerate(self.parcalar):
            if p.sembol and p.tur in ("fonksiyon", "metot", "sinif"):
                self._tanim.setdefault(p.sembol.split(".")[-1], []).append(i)
        self._id_index = {p.id: i for i, p in enumerate(self.parcalar)}

    # --- kurulum --------------------------------------------------------
    @classmethod
    def build(cls, kok: str, embedder: Embedder | None = None, embed_model: str | None = None,
              baglam_llm=None, baglam_prompt: str | None = None, onceki: "Index | None" = None,
              ilerleme: Callable[[str, int, int], None] | None = None) -> "Index":
        ilerleme = ilerleme or (lambda *_: None)
        onceki_dosya: dict[str, list[Parca]] = {}
        if onceki is not None:
            for p in onceki.parcalar:
                onceki_dosya.setdefault(p.path, []).append(p)
        parcalar: list[Parca] = []
        imzalar: dict[str, list] = {}
        dosyalar = dosyalari_bul(kok)
        kaynaklar: dict[str, str] = {}
        for n, (yol, p) in enumerate(dosyalar):
            st = p.stat()
            imza = [int(st.st_mtime), st.st_size]
            imzalar[yol] = imza
            if onceki is not None and onceki.imzalar.get(yol) == imza and yol in onceki_dosya:
                parcalar += onceki_dosya[yol]
                continue
            try:
                kaynak = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            kaynaklar[yol] = kaynak
            parcalar += dosya_parcala(yol, kaynak)
            ilerleme("parcala", n + 1, len(dosyalar))

        # LLM bağlamı (contextual retrieval): sadece yeni/değişen parçalar
        if baglam_llm is not None and baglam_prompt:
            eksik = [p for p in parcalar if not p.llm_baglam and p.path in kaynaklar]
            for n, p in enumerate(eksik):
                kaynak = kaynaklar[p.path]
                pencere = _cevre(kaynak, p.start, p.end, 6000)
                try:
                    p.llm_baglam = baglam_llm.ask(
                        baglam_prompt,
                        f"<document path=\"{p.path}\">\n{pencere}\n</document>\n\n"
                        f"<chunk>\n{p.text[:3000]}\n</chunk>", temperature=0.0, max_tokens=200)[:400]
                except Exception:
                    p.llm_baglam = ""
                ilerleme("baglam", n + 1, len(eksik))

        vektorler: dict[str, list[float]] = {}
        if embedder is not None:
            eski = (onceki.vektorler if onceki is not None and onceki.embed_model == embed_model else {})
            eksik = []
            for p in parcalar:
                h = p.icerik_hash()
                if h in eski:
                    vektorler[h] = eski[h]
                else:
                    eksik.append(p)
            for i in range(0, len(eksik), 32):
                grup = eksik[i:i + 32]
                for p, v in zip(grup, embedder([p.arama_metni()[:4000] for p in grup])):
                    vektorler[p.icerik_hash()] = [round(x, 6) for x in v]
                ilerleme("embedding", min(i + 32, len(eksik)), len(eksik))
        return cls(parcalar, vektorler, embed_model, imzalar, str(kok))

    # --- arama ilkelleri ------------------------------------------------
    def bm25(self, sorgu: str, n: int = 50) -> list[tuple[float, int]]:
        terimler = tokenize(sorgu)
        if not terimler:
            return []
        skorlar = []
        for i, (c, uz) in enumerate(zip(self._belgeler, self._uzunluk)):
            s = 0.0
            for t in terimler:
                f = c.get(t)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * uz / (self._ort or 1)))
            if s > 0:
                skorlar.append((s, i))
        skorlar.sort(reverse=True)
        return skorlar[:n]

    def vektor(self, i: int) -> list[float] | None:
        return self.vektorler.get(self.parcalar[i].icerik_hash())

    def dense(self, sorgu_vek: list[float], n: int = 50) -> list[tuple[float, int]]:
        if not self.vektorler:
            return []
        skorlar = []
        for i in range(len(self.parcalar)):
            v = self.vektor(i)
            if v is not None:
                skorlar.append((kosinus(sorgu_vek, v), i))
        skorlar.sort(reverse=True)
        return skorlar[:n]

    def tanimlar(self, ad: str) -> list[int]:
        return self._tanim.get(ad, [])

    def search(self, sorgu: str, k: int = 5, embedder: Embedder | None = None) -> list[tuple[float, Parca]]:
        """Basit arama (v1 uyumluluğu). Tam boru hattı için Retriever kullan."""
        bm = self.bm25(sorgu)
        if not (embedder and self.vektorler):
            return [(s, self.parcalar[i]) for s, i in bm[:k]]
        vek = self.dense(embedder([sorgu])[0])
        return [(s, self.parcalar[i]) for i, s in rrf([[i for _, i in bm], [i for _, i in vek]])[:k]]

    # --- kalıcılık ------------------------------------------------------
    def save(self, yol: str) -> None:
        veri = {"surum": 2, "kok": self.kok, "embed_model": self.embed_model,
                "imzalar": self.imzalar, "parcalar": [asdict(p) for p in self.parcalar],
                "vektorler": self.vektorler}
        Path(yol).write_text(json.dumps(veri, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, yol: str) -> "Index":
        veri = json.loads(Path(yol).read_text(encoding="utf-8"))
        gecerli = {f.name for f in fields(Parca)}
        parcalar = [Parca(**{k: v for k, v in p.items() if k in gecerli}) for p in veri["parcalar"]]
        vek = veri.get("vektorler") or {}
        if isinstance(vek, list):  # v1 biçimi
            vek = {p.icerik_hash(): v for p, v in zip(parcalar, vek)}
        return cls(parcalar, vek, veri.get("embed_model"), veri.get("imzalar"), veri.get("kok", ""))

    def __len__(self):
        return len(self.parcalar)


def _cevre(kaynak: str, bas: int, son: int, maks: int) -> str:
    """Parçanın etrafındaki dosya metni (büyük dosyalarda tamamı sığmaz)."""
    if len(kaynak) <= maks:
        return kaynak
    satirlar = kaynak.splitlines()
    orta = (bas + son) // 2
    yari = 60
    while True:
        a, b = max(0, orta - yari), min(len(satirlar), orta + yari)
        metin = "\n".join(satirlar[a:b])
        if len(metin) > maks or (a == 0 and b == len(satirlar)):
            return metin[:maks]
        yari += 40


def kosinus(a: list[float], b: list[float]) -> float:
    ab = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return ab / (na * nb)


def rrf(listeler: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: farklı sıralamaları ölçek bağımsız birleştirir."""
    skor: dict[int, float] = {}
    for liste in listeler:
        for sira, i in enumerate(liste):
            skor[i] = skor.get(i, 0.0) + 1.0 / (k + sira + 1)
    return sorted(skor.items(), key=lambda x: -x[1])


def load_or_build(kaynak: str, **kw) -> Index:
    """`.json` verilirse yükler, klasör/dosya verilirse anında indeksler."""
    if kaynak.endswith(".json") and os.path.isfile(kaynak):
        return Index.load(kaynak)
    return Index.build(kaynak, **kw)
