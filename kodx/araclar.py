"""Ajanın araçları ve güvenli çalışma alanı.

Yollar kökün dışına çıkamaz, .git'e yazılamaz. Düzenleme tam metin eşleşmesiyle
yapılır (küçük modellerde satır numarası kayıyor, diff bozuluyor).
"""

from __future__ import annotations

import difflib
import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .rag import ATLA_KLASOR

MAKS_GOZLEM = 8000
MAKS_OKUMA_SATIR = 400


class AracHatasi(Exception):
    pass


class CalismaAlani:
    def __init__(self, kok: str):
        self.kok = Path(kok).resolve()
        self.orijinaller: dict[str, str | None] = {}   # ilk değişiklikten önceki hal
        self.kirli = False                              # RAG indeksi tazelenmeli mi

    def yol(self, goreli: str, yazma: bool = False) -> Path:
        goreli = (goreli or ".").strip()
        p = (self.kok / goreli).resolve()
        try:
            parcalar = p.relative_to(self.kok).parts
        except ValueError:
            raise AracHatasi(f"Çalışma alanı dışına erişim reddedildi: {goreli}")
        if yazma and ".git" in parcalar:
            raise AracHatasi(".git klasörüne yazılamaz")
        return p

    def goreli(self, p: Path) -> str:
        return str(p.relative_to(self.kok)) or "."

    def _yedekle(self, p: Path):
        anahtar = self.goreli(p)
        if anahtar not in self.orijinaller:
            self.orijinaller[anahtar] = p.read_text(encoding="utf-8") if p.exists() else None

    def yaz(self, goreli: str, icerik: str) -> Path:
        p = self.yol(goreli, yazma=True)
        if p.is_dir():
            raise AracHatasi(f"{goreli} bir klasör")
        self._yedekle(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(icerik, encoding="utf-8")
        self.kirli = True
        return p

    def diff(self) -> str:
        parcalar = []
        for yol, eski in sorted(self.orijinaller.items()):
            p = self.kok / yol
            yeni = p.read_text(encoding="utf-8") if p.exists() else ""
            if eski == yeni:
                continue
            parcalar.append("".join(difflib.unified_diff(
                (eski or "").splitlines(keepends=True), yeni.splitlines(keepends=True),
                fromfile=f"a/{yol}" if eski is not None else "/dev/null", tofile=f"b/{yol}")))
        return "\n".join(parcalar)

    def degisenler(self) -> list[str]:
        sonuc = []
        for yol, eski in self.orijinaller.items():
            p = self.kok / yol
            if (p.read_text(encoding="utf-8") if p.exists() else None) != eski:
                sonuc.append(yol)
        return sorted(sonuc)


@dataclass
class Arac:
    ad: str
    aciklama: str
    parametreler: dict                     # JSON schema "properties"
    zorunlu: list[str]
    fonk: Callable[..., str]

    def sema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.ad, "description": self.aciklama,
            "parameters": {"type": "object", "properties": self.parametreler, "required": self.zorunlu}}}

    def metin_imza(self) -> str:
        ps = ", ".join(f"{k}{'' if k in self.zorunlu else '?'}: {v.get('type', 'string')}"
                       for k, v in self.parametreler.items())
        return f"- {self.ad}({ps}): {self.aciklama}"


@dataclass
class AracSeti:
    alan: CalismaAlani
    sandbox: object
    retriever_fabrika: Callable[[], object] | None = None   # tembel RAG
    cozucu: Callable[[str, str], str] | None = None         # solve_function
    araclar: dict[str, Arac] = field(default_factory=dict)
    _retriever: object = None

    def __post_init__(self):
        s = lambda t, d: {"type": t, "description": d}  # noqa: E731
        tanim = [
            Arac("list_files", "List files and folders (tree) under a path.",
                 {"path": s("string", "folder, default '.'"), "depth": s("integer", "default 2")}, [],
                 self.list_files),
            Arac("read_file", f"Read a file with line numbers (max {MAKS_OKUMA_SATIR} lines per call).",
                 {"path": s("string", "file path"), "start_line": s("integer", "1-based, default 1"),
                  "end_line": s("integer", "inclusive")}, ["path"], self.read_file),
            Arac("search_code", "Semantic + keyword search over the workspace. Returns relevant code chunks.",
                 {"query": s("string", "what you are looking for"), "k": s("integer", "default 6")},
                 ["query"], self.search_code),
            Arac("grep", "Find lines containing a text (or regex) in files.",
                 {"pattern": s("string", "text or regex"), "path": s("string", "default '.'"),
                  "regex": s("boolean", "default false")}, ["pattern"], self.grep),
            Arac("write_file", "Create a file or overwrite it completely.",
                 {"path": s("string", "file path"), "content": s("string", "full file content")},
                 ["path", "content"], self.write_file),
            Arac("edit_file", "Replace an exact, unique piece of text in a file.",
                 {"path": s("string", "file path"), "old_text": s("string", "exact existing text"),
                  "new_text": s("string", "replacement text")}, ["path", "old_text", "new_text"],
                 self.edit_file),
            Arac("run_tests", "Run the project's tests in a sandbox copy (pytest if available, else unittest).",
                 {"target": s("string", "test file/dir or pytest node id, optional")}, [], self.run_tests),
            Arac("run_python", "Run a Python snippet in a sandbox copy of the workspace (cwd = workspace root).",
                 {"code": s("string", "python code")}, ["code"], self.run_python),
            Arac("finish", "Finish the task. Call only after verifying your changes.",
                 {"summary": s("string", "what you changed and how you verified it")}, ["summary"],
                 lambda summary="": summary),
        ]
        if self.cozucu is not None:
            tanim.insert(-1, Arac(
                "solve_function", "Delegate a single self-contained Python function to the KOD-X "
                "solver (plans, tests, debugs in a sandbox). Returns verified code; you still write it to a file.",
                {"task": s("string", "precise spec incl. function name and signature"),
                 "tests": s("string", "optional test code: from solution import *; def test_...")},
                ["task"], self.solve_function))
        self.araclar = {a.ad: a for a in tanim}

    # ------------------------------------------------------------------
    def calistir(self, ad: str, argumanlar: dict) -> str:
        if ad not in self.araclar:
            return f"HATA: bilinmeyen araç '{ad}'. Mevcut: {', '.join(self.araclar)}"
        if not isinstance(argumanlar, dict):
            return "HATA: arguments bir JSON nesnesi olmalı"
        try:
            sonuc = self.araclar[ad].fonk(**argumanlar)
        except TypeError as e:
            return f"HATA: yanlış argümanlar: {e}. İmza: {self.araclar[ad].metin_imza()}"
        except AracHatasi as e:
            return f"HATA: {e}"
        except Exception as e:  # araç hatası ajanı düşürmesin
            return f"HATA: {type(e).__name__}: {e}"
        sonuc = str(sonuc)
        if len(sonuc) > MAKS_GOZLEM:
            sonuc = sonuc[:MAKS_GOZLEM // 2] + "\n...[kısaltıldı]...\n" + sonuc[-MAKS_GOZLEM // 2:]
        return sonuc

    # --- araçlar --------------------------------------------------------
    def list_files(self, path: str = ".", depth: int = 2) -> str:
        kok = self.alan.yol(path)
        if not kok.is_dir():
            raise AracHatasi(f"Klasör değil: {path}")
        satirlar, sayac = [], 0
        for dizin, klasorler, dosyalar in os.walk(kok):
            seviye = len(Path(dizin).relative_to(kok).parts)
            klasorler[:] = sorted(k for k in klasorler if k not in ATLA_KLASOR and not k.startswith("."))
            if seviye >= int(depth):
                klasorler[:] = []
            girinti = "  " * seviye
            if seviye:
                satirlar.append(f"{girinti[:-2]}{Path(dizin).name}/")
            for d in sorted(dosyalar):
                if d.endswith((".pyc",)):
                    continue
                boyut = (Path(dizin) / d).stat().st_size
                satirlar.append(f"{girinti}{d}  ({boyut} B)")
                sayac += 1
                if sayac >= 300:
                    satirlar.append("... (300 girdi sınırı)")
                    return "\n".join(satirlar)
        return "\n".join(satirlar) or "(boş)"

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        p = self.alan.yol(path)
        if not p.is_file():
            raise AracHatasi(f"Dosya yok: {path}")
        satirlar = p.read_text(encoding="utf-8", errors="replace").splitlines()
        bas = max(1, int(start_line))
        son = min(len(satirlar), int(end_line) if end_line else bas + MAKS_OKUMA_SATIR - 1,
                  bas + MAKS_OKUMA_SATIR - 1)
        govde = "\n".join(f"{i:>5}| {satirlar[i - 1]}" for i in range(bas, son + 1))
        ek = f"\n[{son}/{len(satirlar)} satır gösterildi; devamı için start_line={son + 1}]" if son < len(satirlar) else ""
        return f"{path} ({len(satirlar)} satır)\n{govde}{ek}"

    def search_code(self, query: str, k: int = 6) -> str:
        if self.retriever_fabrika is None:
            return "RAG kapalı; grep kullan."
        if self._retriever is None or self.alan.kirli:
            self._retriever = self.retriever_fabrika(self._retriever)
            self.alan.kirli = False
        bulunan = self._retriever.ara(query, k=int(k))
        return self._retriever.paketle(bulunan, 7000) or "(sonuç yok)"

    def grep(self, pattern: str, path: str = ".", regex: bool = False) -> str:
        kok = self.alan.yol(path)
        try:
            desen = re.compile(pattern if regex else re.escape(pattern), re.IGNORECASE)
        except re.error as e:
            raise AracHatasi(f"Geçersiz regex: {e}")
        dosyalar = [kok] if kok.is_file() else [
            Path(d) / f for d, ks, fs in os.walk(kok)
            for f in fs if not (set(Path(d).relative_to(kok).parts) & ATLA_KLASOR)]
        bulunan = []
        for f in sorted(dosyalar):
            try:
                if f.stat().st_size > 1_000_000:
                    continue
                for no, satir in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if desen.search(satir):
                        bulunan.append(f"{self.alan.goreli(f)}:{no}: {satir.strip()[:200]}")
                        if len(bulunan) >= 100:
                            return "\n".join(bulunan) + "\n... (100 eşleşme sınırı)"
            except (UnicodeDecodeError, OSError):
                continue
        return "\n".join(bulunan) or "(eşleşme yok)"

    def write_file(self, path: str, content: str) -> str:
        p = self.alan.yaz(path, content)
        return f"Yazıldı: {self.alan.goreli(p)} ({content.count(chr(10)) + 1} satır)"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        p = self.alan.yol(path, yazma=True)
        if not p.is_file():
            raise AracHatasi(f"Dosya yok: {path}. Yeni dosya için write_file kullan.")
        metin = p.read_text(encoding="utf-8")
        adet = metin.count(old_text) if old_text else 0
        if adet == 1:
            yeni = metin.replace(old_text, new_text, 1)
            self.alan.yaz(path, yeni)
            satir = metin[:metin.index(old_text)].count("\n") + 1
            return f"Düzenlendi: {path} (satır {satir} civarı, -{old_text.count(chr(10)) + 1} +{new_text.count(chr(10)) + 1} satır)"
        if adet > 1:
            raise AracHatasi(f"old_text {adet} kez geçiyor; benzersiz olacak kadar çevre satır ekle.")
        # Bulunamadı: boşlukları normalize ederek tek eşleşme ara
        norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
        satirlar = metin.splitlines(keepends=True)
        n = max(1, old_text.count("\n") + 1)
        adaylar = []
        for i in range(len(satirlar) - n + 1):
            pencere = "".join(satirlar[i:i + n])
            if norm(pencere) == norm(old_text):
                adaylar.append((i, pencere))
        if len(adaylar) == 1:
            i, pencere = adaylar[0]
            self.alan.yaz(path, metin.replace(pencere, _girinti_uyarla(pencere, new_text), 1))
            return f"Düzenlendi (boşluk farkı tolere edildi): {path} satır {i + 1}"
        # En yakın pencereyi göster
        en, en_oran = None, 0.0
        for i in range(max(1, len(satirlar) - n + 1)):
            pencere = "".join(satirlar[i:i + n])
            oran = difflib.SequenceMatcher(None, pencere, old_text).quick_ratio()
            if oran > en_oran:
                en, en_oran = (i, pencere), oran
        ipucu = ""
        if en and en_oran > 0.5:
            ipucu = f"\nEn yakın metin (satır {en[0] + 1}, benzerlik {en_oran:.0%}):\n{en[1]}"
        raise AracHatasi(f"old_text dosyada bulunamadı. Önce read_file ile güncel hali oku.{ipucu}")

    def run_tests(self, target: str = "") -> str:
        hedef = []
        if target:
            yol_kismi = target.split("::")[0]
            self.alan.yol(yol_kismi)  # alan dışına çıkmasın
            hedef = [target]
        if importlib.util.find_spec("pytest") is not None:
            argv = ["-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", *hedef]
        else:
            argv = ["-m", "unittest", "discover", "-v"] if not hedef else ["-m", "unittest", "-v", *hedef]
        return self.sandbox.run_project(str(self.alan.kok), argv).ozet()

    def run_python(self, code: str) -> str:
        return self.sandbox.run_project(str(self.alan.kok), ["-c", code]).ozet()

    def solve_function(self, task: str, tests: str = "") -> str:
        return self.cozucu(task, tests or None)


def _girinti_uyarla(eski: str, yeni: str) -> str:
    """Model girintiyi kaydırdıysa yeni metni eski metnin girintisine taşır."""
    eski_g = len(eski) - len(eski.lstrip(" "))
    yeni_g = len(yeni) - len(yeni.lstrip(" "))
    fark = eski_g - yeni_g
    if fark <= 0:
        return yeni
    return "\n".join((" " * fark + s) if s.strip() else s for s in yeni.split("\n"))


def arac_cagrisi_ozeti(ad: str, arg: dict) -> str:
    kisa = {}
    for k, v in (arg or {}).items():
        v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        kisa[k] = (v[:80] + "…") if len(v) > 80 else v
    return f"{ad}({', '.join(f'{k}={v!r}' for k, v in kisa.items())})"
