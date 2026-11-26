"""Eklenti sistemi.

Hook'lar: on_task(ctx), check_code(kod, ctx), after_run(kod, sonuc, ctx), on_result(cozum, ctx).
Kendi modülün için Modul'dan türet; config'te "paket.dosya:Sinif" olarak ver.
"""

from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass, field

MODULLER: dict[str, type["Modul"]] = {}


def kaydet(cls):
    MODULLER[cls.ad] = cls
    return cls


@dataclass
class Bulgu:
    engelleyici: bool   # True ise kod çalıştırılmaz, doğrudan debugger'a gider
    mesaj: str


class Modul:
    ad = "temel"

    def on_task(self, ctx) -> None: ...

    def check_code(self, kod: str, ctx) -> list[Bulgu]:
        return []

    def after_run(self, kod: str, sonuc, ctx) -> None: ...

    def on_result(self, cozum, ctx) -> None: ...


# ----------------------------------------------------------------------
# Yerleşik modüller
# ----------------------------------------------------------------------
@kaydet
class Sozdizimi(Modul):
    """Sözdizimi hatasını sandbox'a hiç gitmeden yakalar (ucuz ve hızlı)."""
    ad = "sozdizimi"

    def check_code(self, kod, ctx):
        if not kod.strip():
            return [Bulgu(True, "Model hiç kod üretmedi. Tek bir ```python bloğu içinde tam çözüm yaz.")]
        try:
            ast.parse(kod)
        except SyntaxError as e:
            satir = (e.text or "").rstrip()
            return [Bulgu(True, f"SyntaxError satır {e.lineno}: {e.msg}\n    {satir}")]
        return []


@kaydet
class Tehlikeli(Modul):
    """Tehlikeli çağrıları işaretler. Varsayılan sadece uyarır, `engelle=True` ile hiç çalıştırmaz."""
    ad = "tehlikeli"
    CAGRILAR = {"os.system", "os.popen", "os.remove", "os.rmdir", "os.unlink",
                "shutil.rmtree", "subprocess.run", "subprocess.Popen", "subprocess.call",
                "subprocess.check_output", "eval", "exec", "__import__"}
    MODULLER = {"socket", "ctypes", "requests", "urllib.request", "http.client",
                "ftplib", "smtplib", "telnetlib"}

    def __init__(self, engelle: bool = False):
        self.engelle = engelle

    def check_code(self, kod, ctx):
        try:
            agac = ast.parse(kod)
        except SyntaxError:
            return []
        bulunan = set()
        for d in ast.walk(agac):
            if isinstance(d, ast.Call):
                ad = _cagri_adi(d.func)
                if ad in self.CAGRILAR:
                    bulunan.add(ad + "()")
            elif isinstance(d, (ast.Import, ast.ImportFrom)):
                adlar = [a.name for a in d.names] if isinstance(d, ast.Import) else [d.module or ""]
                bulunan.update(a for a in adlar if any(
                    a == m or a.startswith(m + ".") for m in self.MODULLER))
        if not bulunan:
            return []
        mesaj = ("Kod görevle alakasız olabilecek riskli çağrılar içeriyor: "
                 + ", ".join(sorted(bulunan)) + ". Gerekmiyorsa kaldır.")
        return [Bulgu(self.engelle, mesaj)]


@kaydet
class Zamanlayici(Modul):
    """En yavaş testleri kaydeder; performans sorunlarını görünür kılar."""
    ad = "zamanlayici"

    def after_run(self, kod, sonuc, ctx):
        if sonuc.tests:
            en_yavas = max(sonuc.tests, key=lambda t: t.time)
            ctx.metrics.setdefault("en_yavas_testler", []).append(
                {"test": en_yavas.name, "sn": en_yavas.time})


def _cagri_adi(f) -> str:
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f"{_cagri_adi(f.value)}.{f.attr}"
    return ""


def yukle(adlar: list[str]) -> list[Modul]:
    """'sozdizimi', 'tehlikeli:engelle' veya 'paketim.dosya:Sinif' biçimlerini yükler."""
    sonuc: list[Modul] = []
    for ad in adlar:
        if ad in MODULLER:
            sonuc.append(MODULLER[ad]())
        elif ad == "tehlikeli:engelle":
            sonuc.append(Tehlikeli(engelle=True))
        elif ":" in ad:
            yol, sinif = ad.split(":", 1)
            sonuc.append(getattr(importlib.import_module(yol), sinif)())
        else:
            raise ValueError(f"Bilinmeyen modül: {ad}. Mevcut: {sorted(MODULLER)}")
    return sonuc


@dataclass
class ModulYoneticisi:
    """Hook'ları sırayla çağırır. Hatalı bir eklenti tüm çalışmayı düşürmez."""
    moduller: list[Modul] = field(default_factory=list)
    hatalar: list[str] = field(default_factory=list)

    def _guvenli(self, m: Modul, hook: str, *args, varsayilan=None):
        try:
            return getattr(m, hook)(*args)
        except Exception as e:  # eklenti hatası
            self.hatalar.append(f"{m.ad}.{hook}: {type(e).__name__}: {e}")
            return varsayilan

    def on_task(self, ctx):
        for m in self.moduller:
            self._guvenli(m, "on_task", ctx)

    def check_code(self, kod, ctx) -> list[Bulgu]:
        bulgular: list[Bulgu] = []
        for m in self.moduller:
            bulgular += self._guvenli(m, "check_code", kod, ctx, varsayilan=[]) or []
        return bulgular

    def after_run(self, kod, sonuc, ctx):
        for m in self.moduller:
            self._guvenli(m, "after_run", kod, sonuc, ctx)

    def on_result(self, cozum, ctx):
        for m in self.moduller:
            self._guvenli(m, "on_result", cozum, ctx)
