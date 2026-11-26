"""Çözücü: tek bir görevi modelin sınırına kadar zorlar.

Sıra: araştırma, netleştirme + plan, testler, aday havuzu, şüpheli test eleme,
saf çapa, debug, seçim (davranışsal kümeleme), doğrulama. Her adım ayarlardan
kapatılabilir.
"""

from __future__ import annotations

import dataclasses
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import Ayarlar
from .extract import extract_code, extract_json
from .llm import LLM, Iptal, strip_think
from .modules import Bulgu, ModulYoneticisi, yukle as modulleri_yukle
from . import program as programlar
from .ornekler import ornek_mi, ornek_test_kodu
from .prompts import load_prompts
from .research import research
from .retriever import Retriever
from .sandbox import RunResult, Sandbox
from .secim import SecimSonucu, davranissal_secim

Olay = Callable[[str, dict], None]

# Aday havuzu (n >= 2): sıra -> yaklaşım. Fazlası "standart".
#   saf        plan/netleştirme/akıl yürütme talimatı yok: ham modelin cevabı (plan yanlışsa sigorta)
#   standart   plan + netleştirme
#   basit      plan yok, netleştirme var + "en doğrudan / stdlib çözüm"
#   alternatif plan gösterilir + "plandan farklı bir algoritma"
HAVUZ = ("saf", "standart", "standart", "basit", "basit", "alternatif")


@dataclass
class Surum:
    kod: str
    sonuc: RunResult
    skor: float
    kaynak: str            # uret | debug | dogrulama
    kok_neden: str = ""


@dataclass
class Aday:
    no: int
    sicaklik: float
    kip: str = "standart"  # saf | standart | basit | alternatif
    surumler: list[Surum] = field(default_factory=list)

    @property
    def en_iyi(self) -> Surum:
        # Eşitlikte en erken sürüm: debug'la karmaşıklaşmış değil, en az değişmiş olan
        return max(self.surumler, key=lambda s: s.skor)


@dataclass
class Baglam:
    gorev: str
    testler: str | None = None
    test_kaynagi: str = "yok"          # kullanici | model | ornek | yok
    ornek_sayisi: int = 0              # görev metninden çıkarılan güvenilir örnek test
    plan: str = ""
    netlesme: str = ""
    arastirma: str = ""
    extra_context: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    supheli: set[str] = field(default_factory=set)   # skordan ve debug'dan düşülen testler
    gorev_turu: str = "fonksiyon"                    # fonksiyon | program (stdin/stdout)
    rekabet: bool = False                            # yarışma görevi: karmaşıklık önemli
    cagri_hedefi: tuple[str, str] | None = None      # (sınıf, metod): LeetCode tarzı
    ek_dosyalar: dict[str, str] = field(default_factory=dict)  # testlerin okuduğu dosyalar


@dataclass
class Cozum:
    kod: str
    skor: float
    gecen: int
    toplam: int
    test_kaynagi: str
    supheli_testler: list[str]
    dogrulama: dict
    secim: dict
    adaylar: list[Aday]
    sure: float
    kullanim: dict
    testler: str | None = None
    plan: str = ""
    arastirma: str = ""
    netlesme: str = ""

    @property
    def basarili(self) -> bool:
        return self.skor >= 1.0

    @property
    def llm_cagrisi(self) -> int:
        return self.kullanim.get("cagri", 0)

    def ozet(self) -> dict:
        return {
            "skor": round(self.skor, 3), "gecen": self.gecen, "toplam": self.toplam,
            "test_kaynagi": self.test_kaynagi, "supheli_testler": self.supheli_testler,
            "dogrulama": self.dogrulama, "secim": self.secim, "aday_sayisi": len(self.adaylar),
            "toplam_surum": sum(len(a.surumler) for a in self.adaylar),
            "sure_sn": round(self.sure, 1), **self.kullanim,
        }


class KodX:
    def __init__(self, ayar: Ayarlar, llm: LLM, retriever: Retriever | None = None,
                 on_event: Olay | None = None, dusunuyor: bool | None = None,
                 iptal: threading.Event | None = None,
                 kod_hazirla: Callable[[str], str] | None = None):
        """kod_hazirla: modelin kodunu sandbox'ta çalışacak hale getirir (ör. görevin verdiği
        importlar ve yardımcı fonksiyonlar başa eklenir). Sürümlerde modelin kendi kodu saklanır."""
        self.ayar = ayar
        self.llm = llm
        self.retriever = retriever
        self.prompts = load_prompts(ayar.prompts_file)
        self.sandbox = Sandbox(backend=ayar.sandbox_backend, test_timeout=ayar.test_timeout,
                               total_timeout=ayar.total_timeout, memory_mb=ayar.memory_mb)
        self.moduller = ModulYoneticisi(modulleri_yukle(ayar.modules))
        self.kod_hazirla = kod_hazirla
        self._olay = on_event or (lambda *_: None)
        self._olay_kilidi = threading.Lock()
        self.iptal = iptal or threading.Event()
        self.llm.iptal = self.iptal
        if dusunuyor is None:
            dusunuyor = ayar.dusunme == "var"
        self.dusunuyor = dusunuyor
        self._cozuldu = threading.Event()
        self._kume_onbellek: dict[tuple, SecimSonucu | None] = {}

    def olay(self, tip: str, veri: dict):
        with self._olay_kilidi:
            self._olay(tip, veri)

    def _kontrol(self):
        if self.iptal.is_set():
            raise Iptal()

    def _hazirla(self, kod: str) -> str:
        if self.kod_hazirla is None:
            return kod
        try:
            return self.kod_hazirla(kod)
        except Exception:
            return kod

    # ==================================================================
    def coz(self, gorev: str, testler: str | None = None, *, ornekler: str | None = None,
            gorev_turu: str = "fonksiyon", cagri_hedefi: tuple[str, str] | None = None,
            zorlama_ornegi: str | None = None, rekabet: bool = False) -> Cozum:
        """testler: kullanıcının testleri. ornekler: görevin kendi örneklerinden test kodu.
        gorev_turu="program": stdin/stdout programı. zorlama_ornegi: verilirse model büyük
        girdi üreticisi yazar. cagri_hedefi: ("Solution", "metod")."""
        t0 = time.time()
        k0 = self.llm.kullanim()
        ctx = Baglam(gorev=gorev.strip(), gorev_turu=gorev_turu, rekabet=rekabet, cagri_hedefi=cagri_hedefi)
        self.moduller.on_task(ctx)
        self._cozuldu.clear()
        self._kume_onbellek.clear()

        # 1. Araştırma
        if self.retriever is not None and len(self.retriever.index) and self.ayar.research_rounds > 0:
            ar = research(ctx.gorev, self.llm, self.retriever, self.prompts,
                          rounds=self.ayar.research_rounds, on_event=self.olay)
            ctx.arastirma = ar.context(self.retriever, self.ayar.rag_butce)
            self.olay("arastirma_bitti", {"not": len(ar.notes), "parca": len(ar.bulunanlar),
                                          "parcalar": [b.parca.baslik() for b in ar.bulunanlar[:12]]})
        self._kontrol()

        # 2a. Belirsizlik çözme: yorum farklarını örneklere bakarak baştan karara bağla
        if self.ayar.netlestir:
            n = self.llm.ask(self.prompts["clarifier"], self._gorev_metni(ctx, plan=False), temperature=0.0)
            if n.strip() and "none" not in n.strip().lower()[-12:]:
                ctx.netlesme = n.strip()[:2000]
            self.olay("netlestirme", {"metin": ctx.netlesme or "(belirsizlik yok)"})
        self._kontrol()

        # 2b. Plan
        if self.ayar.plan:
            ctx.plan = self.llm.ask(self.prompts["planner"], self._gorev_metni(ctx, plan=False))
            self.olay("plan", {"plan": ctx.plan})
        self._kontrol()

        # 3. Testler
        if testler and testler.strip():
            ctx.testler, ctx.test_kaynagi = testler, "kullanici"
        elif self.ayar.generate_tests and gorev_turu != "program":  # model program testi yazamaz
            ctx.testler = self._test_uret(ctx)
            ctx.test_kaynagi = "model" if ctx.testler else "yok"
        # Görevin örnekleri: güvenilir test sınıfı (modelin yanlış testine karşı çapa). Hazır
        # verildiyse onlar, yoksa görev metninden çıkarılır.
        if ornekler and ornekler.strip():
            ornek_kodu, ctx.ornek_sayisi = ornekler, len(re.findall(r"^def test_ornek_", ornekler, re.M))
        elif self.ayar.ornek_testler:
            ornek_kodu, ctx.ornek_sayisi = ornek_test_kodu(ctx.gorev)
        else:
            ornek_kodu = ""
        if ctx.ornek_sayisi:
            ctx.testler = ornek_kodu + ("\n\n" + ctx.testler if ctx.testler else "")
            if ctx.test_kaynagi == "yok":
                ctx.test_kaynagi = "ornek"
        # 3b. Zorlama: maksimum boyutlu girdi üreticisi (hız/çökme testi, beklenen çıktı yok)
        if self.ayar.zorlama and zorlama_ornegi:
            self._zorlama_kur(ctx, zorlama_ornegi)
        self._kontrol()
        self.olay("testler", {"kaynak": ctx.test_kaynagi, "testler": ctx.testler or "",
                              "ornek": ctx.ornek_sayisi,
                              "adet": len(re.findall(r"^def test", ctx.testler or "", re.M))})

        # 4. Faz 1: tüm adayların sadece ilk üretimi
        adaylar = self._ilk_turlar(ctx)
        if not adaylar:
            raise Iptal()

        # 5. Şüpheli testler: debug'dan önce, bağımsız ilk sürümlere bakarak
        self._supheli_guncelle(ctx, adaylar)

        # 5b. Saf çapa: plansız cevap örnekleri geçiyorsa cevap odur. Planı gören adayların
        #     hataları birbirine benzer, çoğunlukları bağımsız kanıt sayılmaz.
        capa = self._saf_capa(ctx, adaylar)
        if capa is None:
            # 6. Faz 2: sadece tam geçemeyenler, temiz testlerle debug
            if not self._debug_gereksiz(ctx, adaylar):
                self._debug_fazi(ctx, adaylar)
                self._supheli_guncelle(ctx, adaylar)

            # 6b. Uyarlanabilir hesap: hâlâ hiçbir aday tam geçemediyse, teşhislerle ek aday
            if self.ayar.ek_aday > 0 and self._en_iyi_skor(adaylar) < 1.0:
                adaylar += self._ek_adaylar(ctx, adaylar)

        supheli = set(ctx.supheli)

        # 7. Seçim
        if capa is not None:
            secilen_aday, en_iyi = capa, capa.surumler[0]
            secim_kaydi = {"yontem": "saf_capa", "havuz": len(adaylar), "destek": 1,
                           "gerekce": "saf aday görevin tüm örneklerini geçti"}
        else:
            secilen_aday, en_iyi, secim_kaydi = self._sec(ctx, adaylar)
        self.olay("secim", {"aday": secilen_aday.no, "skor": en_iyi.skor, **secim_kaydi})
        self._kontrol()

        # 8. Self-verification (birden çok bağımsız aday uzlaştıysa eleştirmen tek başına bozamaz)
        dogrulama: dict = {}
        if self.ayar.verify and capa is not None:
            dogrulama = {"karar": "ATLANDI", "sorunlar": [], "duzeltildi": False, "neden": "saf çapa"}
        elif self.ayar.verify:
            if self._uzlasildi(ctx, en_iyi, secim_kaydi):
                dogrulama = {"karar": "ATLANDI", "sorunlar": [], "duzeltildi": False,
                             "neden": f"{secim_kaydi.get('destek')} aday aynı davranışta uzlaştı"}
                self.olay("dogrulama", dogrulama)
            else:
                en_iyi, dogrulama = self._dogrula(ctx, en_iyi, supheli, secilen_aday)

        gecen, toplam = _gecen_toplam(en_iyi.sonuc, supheli)
        k1 = self.llm.kullanim()
        cozum = Cozum(
            kod=en_iyi.kod, skor=en_iyi.skor, gecen=gecen, toplam=toplam,
            test_kaynagi=ctx.test_kaynagi, supheli_testler=sorted(supheli),
            dogrulama=dogrulama, secim=secim_kaydi, adaylar=adaylar, sure=time.time() - t0,
            kullanim={k: k1[k] - k0[k] for k in k1}, testler=ctx.testler, plan=ctx.plan,
            arastirma=ctx.arastirma, netlesme=ctx.netlesme)
        self.moduller.on_result(cozum, ctx)
        self.olay("bitti", {**cozum.ozet(), "kod": cozum.kod})
        return cozum

    # ==================================================================
    # Mesajlar
    # ==================================================================
    def _gorev_metni(self, ctx: Baglam, plan: bool = True, testleri_goster: bool = True,
                     netlesme: bool = True) -> str:
        parca = [f"TASK:\n{ctx.gorev}"]
        if netlesme and ctx.netlesme:
            parca.append(ctx.netlesme if ctx.netlesme.upper().startswith("CLARIFIED")
                         else f"CLARIFIED REQUIREMENTS:\n{ctx.netlesme}")
        if plan and ctx.plan:
            parca.append(f"PLAN:\n{ctx.plan[:4000]}")
        if ctx.arastirma:
            parca.append(f"CONTEXT FROM THE USER'S CODEBASE:\n{ctx.arastirma}")
        if ctx.extra_context:
            parca.append("ADDITIONAL CONTEXT:\n" + "\n".join(ctx.extra_context))
        # Kullanıcı testleri şartnamedir, gösterilir. Model testleri gösterilmez:
        # yanlış bir test varsa bütün adaylar ona uyar ve hata gizlenir.
        if testleri_goster and ctx.test_kaynagi == "kullanici" and ctx.testler:
            parca.append("THE SOLUTION MUST PASS THESE TESTS (module name `solution`):\n"
                         f"```python\n{ctx.testler[:4000]}\n```")
        return "\n\n".join(parca)

    def _coder_temel(self, ctx: Baglam) -> str:
        s = self.prompts["coder_program"] if ctx.gorev_turu == "program" else self.prompts["coder"]
        if ctx.rekabet:
            s += "\n\n" + self.prompts["rekabet_notu"]
        return s

    def _coder_sistem(self, ctx: Baglam) -> str:
        s = self._coder_temel(ctx)
        if not self.dusunuyor:
            s += "\n\n" + self.prompts["coder_reason"]
        return s

    def _kip(self, ctx: Baglam, no: int, n: int) -> str:
        if not self.ayar.aday_havuzu or n < 2:
            return "standart"
        kip = HAVUZ[no] if no < len(HAVUZ) else "standart"
        if kip == "alternatif" and not ctx.plan:  # karşı çıkılacak plan yok
            kip = "basit"
        return kip

    def _uretim_mesaji(self, ctx: Baglam, kip: str, ek_not: str = "") -> tuple[str, str]:
        if kip == "saf":
            return self._coder_temel(ctx), self._gorev_metni(ctx, plan=False, netlesme=False)
        if kip == "basit":  # yarışmada kaba kuvvet süre aşar: karmaşıklık odaklı yaklaşım
            not_ = self.prompts["aday_karmasiklik" if ctx.rekabet else "aday_basit"]
            return self._coder_sistem(ctx), self._gorev_metni(ctx, plan=False) + "\n\n" + not_
        if kip == "alternatif":
            return self._coder_sistem(ctx), self._gorev_metni(ctx) + "\n\n" + self.prompts["aday_alternatif"]
        return self._coder_sistem(ctx), self._gorev_metni(ctx) + (f"\n\n{ek_not}" if ek_not else "")

    def _debug_metni(self, ctx: Baglam, kip: str) -> str:
        """Debug, adayın kendi yaklaşımının bağlamında yapılır (saf aday plana çekilmez)."""
        if kip == "saf":
            return self._gorev_metni(ctx, plan=False, netlesme=False)
        if kip in ("basit", "alternatif"):
            return self._gorev_metni(ctx, plan=False)
        return self._gorev_metni(ctx)

    def _zorlama_kur(self, ctx: Baglam, ornek_girdi: str):
        """Model büyük girdi üreticisi yazar. Çalışmazsa bir kez düzelttirilir, yine olmazsa atlanır."""
        cagri = ctx.gorev_turu != "program"
        if cagri and not ctx.cagri_hedefi:
            return
        bicim = ("The input is the function's ARGUMENTS: print each argument as ONE JSON value per "
                 "line, in order, exactly like the example input." if cagri else
                 "The input is what the program reads from standard input.")
        mesaj = (f"PROBLEM:\n{ctx.gorev}\n\nEXAMPLE INPUT:\n```\n{ornek_girdi[:2000]}\n```\n\n{bicim}")
        dogrulama = programlar.YARDIMCI + (
            "\n\ndef test_uretici():\n    m = _kodx_zorlama_girdisi()\n"
            + ("    [_json.loads(s) for s in m.split('\\n') if s.strip()]\n" if cagri else ""))
        for deneme in range(2):
            kod = extract_code(self.llm.ask(self.prompts["zorlama_uretici"], mesaj, temperature=0.2))
            if not kod.strip():
                continue
            r = self.sandbox.run("", dogrulama, program=True, ek_dosyalar={"_kodx_zorlama.py": kod})
            if r.ok:
                ctx.ek_dosyalar["_kodx_zorlama.py"] = kod
                if "_kodx_kos" not in (ctx.testler or ""):
                    ctx.testler = ("from solution import *\n" if cagri else "") + programlar.YARDIMCI + (
                        "\n\n" + ctx.testler if ctx.testler else "")
                sinif, metod = ctx.cagri_hedefi or ("Solution", "")
                ctx.testler += "\n\n" + programlar.zorlama_testi(
                    "cagri" if cagri else "program", self.ayar.test_timeout, metod, sinif)
                ctx.test_kaynagi = "model"  # model üretimi test: şüpheli eleme kuralları geçerli
                self.olay("zorlama", {"durum": "hazır", "deneme": deneme + 1, "kod": kod})
                return
            hata = (r.import_error or (r.tests[0].message if r.tests else r.stderr) or "")[-800:]
            mesaj += f"\n\nYour previous generator failed:\n{hata}\nFix it."
        self.olay("zorlama", {"durum": "atlandı", "neden": "üretici çalışmadı"})

    def _test_uret(self, ctx: Baglam) -> str | None:
        mesaj = self._gorev_metni(ctx, plan=True, testleri_goster=False)
        for _ in range(2):
            kod = extract_code(self.llm.ask(self.prompts["test_writer"], mesaj, temperature=0.2))
            try:
                compile(kod, "test_solution.py", "exec")
            except SyntaxError as e:
                mesaj += f"\n\nYour previous test file had a SyntaxError ({e.msg}, line {e.lineno}). Rewrite it."
                continue
            if "def test" not in kod:
                mesaj += "\n\nYour previous answer had no test_ functions. Rewrite it."
                continue
            if "from solution import" not in kod and "import solution" not in kod:
                kod = "from solution import *\n" + kod
            return kod
        return None

    # ==================================================================
    # Faz 1: ilk üretimler
    # ==================================================================
    def _ilk_turlar(self, ctx: Baglam) -> list[Aday]:
        n = max(1, self.ayar.n_candidates)
        T = self.ayar.temperatures or [0.0]
        planlar = [(i, T[i % len(T)], self._kip(ctx, i, n)) for i in range(n)]
        self.olay("faz", {"faz": 1, "adaylar": [{"aday": i, "sicaklik": t, "kip": k} for i, t, k in planlar]})
        if self.ayar.paralel > 1 and n > 1:
            with ThreadPoolExecutor(max_workers=min(self.ayar.paralel, n)) as havuz:
                isler = [havuz.submit(self._ilk_guvenli, ctx, i, t, k) for i, t, k in planlar]
                sonuclar = [f.result() for f in isler]
            if self.iptal.is_set():
                raise Iptal()
            return [a for a in sonuclar if a is not None and a.surumler]
        adaylar = []
        for i, t, k in planlar:
            self._kontrol()
            adaylar.append(self._aday_uret(ctx, i, t, k))
            if self.ayar.early_stop and adaylar[-1].en_iyi.skor >= 1.0:
                self.olay("erken_durdu", {"aday": i})
                break
        return adaylar

    def _ilk_guvenli(self, ctx, no, sic, kip):
        if self.ayar.early_stop and self._cozuldu.is_set():
            return None
        try:
            return self._aday_uret(ctx, no, sic, kip)
        except Iptal:
            return None

    def _aday_uret(self, ctx: Baglam, no: int, sicaklik: float, kip: str, ek_not: str = "") -> Aday:
        aday = Aday(no=no, sicaklik=sicaklik, kip=kip)
        self.olay("aday_basla", {"aday": no, "sicaklik": sicaklik, "kip": kip, "ek": bool(ek_not)})
        sistem, kullanici = self._uretim_mesaji(ctx, kip, ek_not)
        ham = self.llm.chat([{"role": "system", "content": sistem},
                             {"role": "user", "content": kullanici}], temperature=sicaklik)
        kod = extract_code(ham)
        sonuc = self._calistir(kod, ctx)
        surum = Surum(kod, sonuc, self._skor(sonuc, ctx), "uret")
        aday.surumler.append(surum)
        self.olay("calistirma", {"aday": no, "tur": 0, "skor": surum.skor, "gecen": sonuc.passed,
                                 "toplam": sonuc.total, "kod": kod, "kaynak": "uret", "kip": kip,
                                 **_kalan_ozeti(sonuc)})
        if surum.skor >= 1.0:
            self._cozuldu.set()
        return aday

    # ==================================================================
    # Faz 2: debug
    # ==================================================================
    def _debug_gereksiz(self, ctx: Baglam, adaylar: list[Aday]) -> bool:
        """En az iki bağımsız ilk sürüm tüm (güvenilir) testleri geçip aynı davranışta
        buluşuyorsa debug'a gerek yok; debug sadece testlere uydurulmuş oy üretir."""
        tam = [a for a in adaylar if a.en_iyi.skor >= 1.0]
        if not tam:
            return False
        if self.ayar.early_stop:
            self.olay("erken_durdu", {"aday": tam[0].no})
            return True
        if len(tam) < 2:
            return False
        _, _, farkli, agirlik, _ = self._havuz(ctx, tam, genis=False)
        if len(farkli) == 1:
            self.olay("uzlasi", {"aday": len(tam), "neden": "aynı kod"})
            return True
        if not self.ayar.kumeleme or ctx.gorev_turu == "program":
            return False
        sonuc = self._kumele(ctx, [s.kod for _, s in farkli], agirlik)
        if sonuc is not None and sonuc.yontem == "uzlasi":
            self.olay("uzlasi", {"aday": len(tam), "neden": "aynı davranış"})
            return True
        return False

    def _debug_fazi(self, ctx: Baglam, adaylar: list[Aday]):
        bekleyen = sorted((a for a in adaylar if a.en_iyi.skor < 1.0), key=lambda a: -a.en_iyi.skor)
        if not bekleyen or self.ayar.max_fix_rounds <= 0:
            return
        self.olay("faz", {"faz": 2, "adaylar": [a.no for a in bekleyen]})
        if self.ayar.paralel > 1 and len(bekleyen) > 1:
            with ThreadPoolExecutor(max_workers=min(self.ayar.paralel, len(bekleyen))) as havuz:
                for f in [havuz.submit(self._debug_guvenli, ctx, a) for a in bekleyen]:
                    f.result()
            if self.iptal.is_set():
                raise Iptal()
            return
        for a in bekleyen:
            self._kontrol()
            if self.ayar.early_stop and self._cozuldu.is_set():
                break
            self._aday_debug(ctx, a)

    def _debug_guvenli(self, ctx, aday):
        try:
            self._aday_debug(ctx, aday)
        except Iptal:
            pass

    def _aday_debug(self, ctx: Baglam, aday: Aday):
        gecmis = [s.kok_neden for s in aday.surumler if s.kok_neden]
        en_iyi_skor, ilerlemesiz, pivot = aday.en_iyi.skor, 0, False
        for tur in range(1, self.ayar.max_fix_rounds + 1):
            self._kontrol()
            if self.ayar.early_stop and self._cozuldu.is_set():
                self.olay("takildi", {"aday": aday.no, "neden": "başka aday çözdü"})
                break
            temel = aday.en_iyi
            ayni = {_normal(temel.kod), _normal(self._hazirla(temel.kod))}
            yeni, kok = self._debug(ctx, temel.kod, temel.sonuc, gecmis, kip=aday.kip, pivot=pivot)
            if _normal(yeni) in ayni:
                yeni, kok = self._debug(ctx, temel.kod, temel.sonuc, gecmis, kip=aday.kip, pivot=pivot,
                                        sicaklik=min(1.0, self.ayar.debug_temperature + 0.5))
                if _normal(yeni) in ayni:
                    self.olay("takildi", {"aday": aday.no, "neden": "model aynı kodu döndürüyor"})
                    break
            if kok:
                gecmis.append(kok)
            self.olay("debug", {"aday": aday.no, "tur": tur, "kok_neden": kok[:300], "pivot": pivot})
            sonuc = self._calistir(yeni, ctx)
            surum = Surum(yeni, sonuc, self._skor(sonuc, ctx), "debug", kok)
            aday.surumler.append(surum)
            self.olay("calistirma", {"aday": aday.no, "tur": tur, "skor": surum.skor, "gecen": sonuc.passed,
                                     "toplam": sonuc.total, "kod": yeni, "kaynak": "debug", "kip": aday.kip,
                                     **_kalan_ozeti(sonuc)})
            if surum.skor >= 1.0:
                self._cozuldu.set()
                break
            if surum.skor > en_iyi_skor:
                en_iyi_skor, ilerlemesiz, pivot = surum.skor, 0, False
            else:
                ilerlemesiz += 1
                pivot = self.ayar.pivot  # yama tutmadı: bir sonraki tur farklı algoritma
                if ilerlemesiz >= self.ayar.patience:
                    self.olay("takildi", {"aday": aday.no, "neden": f"{ilerlemesiz} turdur ilerleme yok"})
                    break

    def _en_iyi_skor(self, adaylar: list[Aday]) -> float:
        return max((s.skor for a in adaylar for s in a.surumler), default=0.0)

    def _ek_adaylar(self, ctx: Baglam, adaylar: list[Aday]) -> list[Aday]:
        """Zor görev: önceki adayların teşhisleriyle, farklı yaklaşım isteyerek ek aday üret."""
        nedenler = [s.kok_neden for a in adaylar for s in a.surumler if s.kok_neden]
        not_ = ("PREVIOUS ATTEMPTS FAILED. Their diagnoses:\n" + "\n".join(f"- {n[:250]}" for n in nedenler[-6:])
                + "\nRe-read the task and the examples. Consider a different interpretation or algorithm.")
        sicakliklar = [0.9, 1.0, 0.8, 0.95, 0.85, 1.0]
        ek, ilk_no = [], len(adaylar)
        self.olay("ek_aday", {"neden": "hiçbir aday testleri tam geçemedi", "en_fazla": self.ayar.ek_aday})
        for i in range(self.ayar.ek_aday):
            self._kontrol()
            aday = self._aday_uret(ctx, ilk_no + i, sicakliklar[i % len(sicakliklar)], "standart", ek_not=not_)
            ek.append(aday)
            self._supheli_guncelle(ctx, adaylar + ek)
            if aday.en_iyi.skor < 1.0:
                self._aday_debug(ctx, aday)
                self._supheli_guncelle(ctx, adaylar + ek)
            if self._en_iyi_skor(adaylar + ek) >= 1.0:
                break
        return ek

    # ==================================================================
    # Çalıştırma, debug
    # ==================================================================
    def _calistir(self, kod: str, ctx: Baglam) -> RunResult:
        if not kod.strip():
            bulgular = [Bulgu(True, "Model hiç kod üretmedi. Tek bir ```python bloğu içinde tam çözüm yaz.")]
            hazir = kod
        else:
            hazir = self._hazirla(kod)
            bulgular = self.moduller.check_code(hazir, ctx)
        engelleyici = [b.mesaj for b in bulgular if b.engelleyici]
        if engelleyici:
            sonuc = RunResult(import_error="STATİK KONTROL:\n" + "\n".join(engelleyici), backend="statik")
        else:
            sonuc = self.sandbox.run(hazir, ctx.testler, izle=self.ayar.izleme,
                                     program=ctx.gorev_turu == "program", ek_dosyalar=ctx.ek_dosyalar)
            uyarilar = [b.mesaj for b in bulgular]
            if uyarilar:
                sonuc.stderr = ("UYARI: " + " | ".join(uyarilar) + "\n" + sonuc.stderr).strip()
        self.moduller.after_run(kod, sonuc, ctx)
        return sonuc

    @staticmethod
    def _temiz(sonuc: RunResult, haric: set[str]) -> RunResult:
        """Şüpheli testleri debugger'ın göreceği sonuçtan çıkarır (yanlış teste kod uydurulmasın)."""
        if not haric:
            return sonuc
        iz = sonuc.trace if not (sonuc.trace and sonuc.trace.get("test") in haric) else None
        return dataclasses.replace(sonuc, tests=[t for t in sonuc.tests if t.name not in haric], trace=iz)

    def _debug(self, ctx: Baglam, kod: str, sonuc: RunResult, gecmis: list[str],
               sicaklik: float | None = None, kip: str = "standart", pivot: bool = False) -> tuple[str, str]:
        # Çalışan dosyanın kendisi gösterilir: hata satır numaraları ve çalışma izi onunla eşleşir
        mesaj = [self._debug_metni(ctx, kip), f"CURRENT CODE:\n```python\n{self._hazirla(kod)}\n```",
                 f"TEST RESULTS:\n{self._temiz(sonuc, ctx.supheli).feedback(etiket=self._etiket(ctx))}"]
        if gecmis:  # Reflexion: önceki denemelerin teşhisi, aynı hataya düşmesin
            mesaj.append("PREVIOUS FIX ATTEMPTS (did not fully work):\n"
                         + "\n".join(f"- {g[:300]}" for g in gecmis[-3:]))
        if pivot:
            mesaj.append(self.prompts["debug_pivot"])
        ham = self.llm.chat([{"role": "system", "content": self.prompts["debugger"]},
                             {"role": "user", "content": "\n\n".join(mesaj)}],
                            temperature=self.ayar.debug_temperature if sicaklik is None else sicaklik)
        temiz = strip_think(ham)
        m = re.search(r"#+\s*Root cause\s*\n(.*?)(?:```|\n#)", temiz, re.S | re.I)
        kok = m.group(1).strip() if m else ""
        return extract_code(temiz), kok

    # ------------------------------------------------------------------
    @staticmethod
    def _etiket(ctx: Baglam):
        def etiket(ad: str) -> str:
            if ornek_mi(ad):
                return "EXAMPLE from the task — authoritative"
            if ad.startswith("test_zorlama"):
                return "STRESS test: max-size generated input, checks only speed/crash (input may be invalid)"
            return "USER test — authoritative" if ctx.test_kaynagi == "kullanici" else "GENERATED — may be wrong"
        return etiket

    ORNEK_AGIRLIK = 3.0  # örnek testler skorda model testlerinden ağır basar

    def _skor(self, sonuc: RunResult, ctx: Baglam, haric: set[str] | frozenset | None = None) -> float:
        if haric is None:
            haric = ctx.supheli
        if sonuc.import_error or sonuc.timed_out:
            return 0.0
        if not ctx.testler:
            return 1.0  # test yok: yüklenebiliyorsa geçer; asıl kararı doğrulayıcı/kümeleme verir
        sayilan = [t for t in sonuc.tests if t.name not in haric]
        if not sayilan:
            return 0.0
        agirlik = [self.ORNEK_AGIRLIK if ornek_mi(t.name) else 1.0 for t in sayilan]
        gecen = sum(w for w, t in zip(agirlik, sayilan) if t.status == "pass")
        return gecen / sum(agirlik)

    # ==================================================================
    # Self-correction: şüpheli üretilmiş testler
    # ==================================================================
    def _supheli_guncelle(self, ctx: Baglam, adaylar: list[Aday]):
        if not self.ayar.supheli_eleme:
            return
        yeni = self._supheli_testler(ctx, adaylar) - ctx.supheli
        if not yeni:
            return
        ctx.supheli |= yeni
        self.olay("supheli_test", {"testler": sorted(ctx.supheli), "yeni": sorted(yeni)})
        for a in adaylar:
            for s in a.surumler:
                s.skor = self._skor(s.sonuc, ctx)

    def _supheli_testler(self, ctx: Baglam, adaylar: list[Aday]) -> set[str]:
        """Model testlerinden şüpheli olanları bulur (CodeT'den esinli).

        1) Görevin bütün örneklerini geçen ilk sürümlerin en fazla `supheli_oran` kadarının
           geçebildiği test muhtemelen yanlış. Debug sürümleri sayılmaz.
        2) Hiçbir sürümün geçemediği test, bir sürüm geri kalan her şeyi geçiyorsa.
        Testlerin yarısından fazlası şüpheli sayılmaz.
        """
        if ctx.test_kaynagi != "model":
            return set()
        surumler = [s for a in adaylar for s in a.surumler]
        ilkler = [a.surumler[0] for a in adaylar if a.surumler]
        tum_adlar: set[str] = set()
        gecenler: set[str] = set()
        for s in surumler:
            tum_adlar |= {t.name for t in s.sonuc.tests}
            gecenler |= s.sonuc.passed_names()
        ornek_adlar = {t for t in tum_adlar if ornek_mi(t)}
        model_adlar = tum_adlar - ornek_adlar   # örnek testler asla şüpheli sayılmaz
        zorlama = {t for t in model_adlar if t.startswith("test_zorlama")}
        supheli: set[str] = set()

        # Kural 1 zorlamaya uygulanmaz: saf çözümlerin çoğunun yavaş kalması zaten beklenen durum
        if ornek_adlar and model_adlar - zorlama:
            model_adlar_1 = model_adlar - zorlama
            guvenilir = [s for s in ilkler if ornek_adlar <= s.sonuc.passed_names()]
            if guvenilir:
                oran = self.ayar.supheli_oran
                aday = {t for t in model_adlar_1
                        if sum(t in s.sonuc.passed_names() for s in guvenilir) / len(guvenilir) <= oran}
                if aday and len(aday) <= max(1, len(model_adlar_1) // 2):
                    supheli |= aday

        kalan = (model_adlar - gecenler) - supheli
        # Zorlamada süre aşımı gerçek kanıttır (girdi çalışacak kadar geçerli): hepsi yavaşsa
        # test şüpheli değil; sadece herkes çöküyorsa/üretici bozuksa girdi geçersiz sayılır.
        for z in kalan & zorlama:
            if any(t.name == z and (t.status == "timeout" or "SÜRE SINIRI" in (t.message or ""))
                   for s in surumler for t in s.sonuc.tests):
                kalan = kalan - {z}
        if kalan and len(kalan) <= max(1, len(model_adlar) // 3):
            en_iyi = max((self._skor(s.sonuc, ctx, haric=supheli | kalan) for s in surumler), default=0.0)
            if en_iyi >= 0.99:
                supheli |= kalan
        return supheli

    # ==================================================================
    # Seçim
    # ==================================================================
    def _havuz(self, ctx: Baglam, adaylar: list[Aday], genis: bool = True):
        """(sirali, tepe, farkli, agirlik, destek) döner.

        tepe: kümelemeye girecek adaylar. genis=True ise en iyiye yakın olanlar ve bütün
        örnekleri geçenler de girer. agirlik: o kodu üreten adayların skor toplamı."""
        enler = [(a, a.en_iyi) for a in adaylar]
        imzalar = Counter(frozenset(s.sonuc.passed_names()) for _, s in enler)
        sirali = sorted(enler, key=lambda x: (x[1].skor, imzalar[frozenset(x[1].sonuc.passed_names())],
                                              -x[0].sicaklik), reverse=True)
        ust = sirali[0][1].skor
        if genis:
            ornek_adlar = {t.name for _, s in enler for t in s.sonuc.tests if ornek_mi(t.name)}

            def havuzda(s: Surum) -> bool:
                if s.skor == ust:
                    return True
                if s.sonuc.import_error or s.sonuc.timed_out or s.skor <= 0:
                    return False
                if s.skor >= ust - self.ayar.kumeleme_esik:
                    return True
                return bool(ornek_adlar) and ornek_adlar <= s.sonuc.passed_names()
            tepe = [x for x in sirali if havuzda(x[1])]
        else:
            tepe = [x for x in sirali if x[1].skor == ust]
        gruplar: dict[str, list] = {}
        for a, s in tepe:
            gruplar.setdefault(_normal(s.kod), []).append((a, s))
        farkli = [v[0] for v in gruplar.values()]
        agirlik = [round(sum(s.skor for _, s in v), 9) for v in gruplar.values()]
        destek = [len(v) for v in gruplar.values()]
        return sirali, tepe, farkli, agirlik, destek

    def _kumele(self, ctx: Baglam, kodlar: list[str], agirlik: list[float]) -> SecimSonucu | None:
        anahtar = tuple(_normal(k) for k in kodlar) + tuple(agirlik)
        if anahtar in self._kume_onbellek:
            return self._kume_onbellek[anahtar]
        try:
            sonuc = davranissal_secim(ctx.gorev, kodlar, self.llm, self.prompts, self.sandbox,
                                      mod=self.ayar.kumeleme_modu, on_event=self.olay,
                                      agirliklar=agirlik, kod_hazirla=self.kod_hazirla)
        except Iptal:
            raise
        except Exception as e:  # seçim başarısızsa skor sırası geçerli
            self.olay("kumeleme_hatasi", {"hata": str(e)[:200]})
            sonuc = None
        self._kume_onbellek[anahtar] = sonuc
        return sonuc

    def _sec(self, ctx: Baglam, adaylar: list[Aday]) -> tuple[Aday, Surum, dict]:
        sirali, tepe, farkli, agirlik, destek = self._havuz(ctx, adaylar, genis=True)
        kazanan = farkli[0]
        kayit = {"yontem": "skor", "havuz": len(tepe), "destek": destek[0]}
        if self.ayar.kumeleme and ctx.gorev_turu != "program" and len(farkli) >= 2:
            sonuc = self._kumele(ctx, [s.kod for _, s in farkli], agirlik)
            if sonuc is not None:
                kazanan = farkli[sonuc.secilen]
                kume = next((k for k in sonuc.kumeler if sonuc.secilen in k), [sonuc.secilen])
                kayit = {"yontem": sonuc.yontem, "kumeler": [len(k) for k in sonuc.kumeler],
                         "gerekce": sonuc.gerekce, "girdi_sayisi": len(sonuc.girdiler),
                         "havuz": len(tepe), "destek": sum(destek[i] for i in kume)}
        return kazanan[0], kazanan[1], kayit  # kümeleme yoksa: düz skor sırası (farkli[0] = sirali[0])

    def _saf_capa(self, ctx: Baglam, adaylar: list[Aday]) -> Aday | None:
        """Saf aday (ham cevap) güvenilir testlerin hepsini geçiyorsa o aday, değilse None.
        Güvenilir: kullanıcı testleri, yoksa görev metninin örnekleri. İkisi de yoksa çapa yok."""
        if not self.ayar.saf_capa:
            return None
        saf = next((a for a in adaylar if a.kip == "saf" and a.surumler), None)
        if saf is None:
            return None
        ilk = saf.surumler[0]
        if ilk.sonuc.import_error or ilk.sonuc.timed_out:
            return None
        if ctx.test_kaynagi == "kullanici":
            return saf if ilk.skor >= 1.0 else None
        if not ctx.ornek_sayisi:
            return None
        ornekler = {t.name for t in ilk.sonuc.tests if ornek_mi(t.name)}
        if len(ornekler) < ctx.ornek_sayisi or not ornekler <= ilk.sonuc.passed_names():
            return None
        zorlama = {t.name for t in ilk.sonuc.tests if t.name.startswith("test_zorlama")} - ctx.supheli
        if not zorlama <= ilk.sonuc.passed_names():  # örnekleri geçti ama büyük girdide yavaş/çöküyor
            return None
        self.olay("saf_capa", {"aday": saf.no, "ornek": len(ornekler)})
        return saf

    def _uzlasildi(self, ctx: Baglam, surum: Surum, kayit: dict) -> bool:
        """En az iki aday seçilen davranışta buluştu ve seçilen sürüm güvenilir testleri geçiyor."""
        if kayit.get("destek", 1) < 2 or kayit.get("yontem") not in ("uzlasi", "cogunluk", "skor"):
            return False
        if surum.skor >= 1.0:
            return True
        ornek_adlar = {t.name for t in surum.sonuc.tests if ornek_mi(t.name)}
        return bool(ornek_adlar) and ornek_adlar <= surum.sonuc.passed_names()

    def _dogrula(self, ctx: Baglam, surum: Surum, supheli: set[str], aday: Aday) -> tuple[Surum, dict]:
        ozet = self._temiz(surum.sonuc, supheli).feedback() if surum.sonuc.tests else "no tests were run"
        ham = self.llm.ask(
            self.prompts["verifier"],
            f"{self._gorev_metni(ctx, plan=False)}\n\nCODE:\n```python\n{self._hazirla(surum.kod)}\n```\n\n"
            f"TEST SUMMARY:\n{ozet}", temperature=0.0)
        cevap = extract_json(ham, {})
        if not isinstance(cevap, dict):
            cevap = {}
        karar = str(cevap.get("verdict", "")).upper()
        if karar not in ("PASS", "FAIL"):  # JSON bozuksa düz metinden
            m = re.search(r'"?verdict"?\s*[:=]\s*"?(PASS|FAIL)', strip_think(ham), re.I)
            karar = m.group(1).upper() if m else "?"
        sorunlar = [str(s) for s in (cevap.get("issues") or [])][:6]
        kayit = {"karar": karar, "sorunlar": sorunlar, "duzeltildi": False}
        if cevap.get("analysis"):
            kayit["analiz"] = str(cevap["analysis"])[:600]
        self.olay("dogrulama", kayit)
        if karar != "FAIL" or not sorunlar:
            return surum, kayit
        geri = RunResult(tests=[t for t in surum.sonuc.tests if t.name not in supheli],
                         stderr="REVIEWER FOUND THESE DEFECTS:\n" + "\n".join(f"- {s}" for s in sorunlar))
        yeni_kod, kok = self._debug(ctx, surum.kod, geri, [], kip=aday.kip)
        sonuc = self._calistir(yeni_kod, ctx)
        yeni = Surum(yeni_kod, sonuc, self._skor(sonuc, ctx, haric=supheli), "dogrulama", kok)
        aday.surumler.append(yeni)
        if yeni.skor >= surum.skor:  # gerileme yoksa kabul
            kayit["duzeltildi"] = True
            return yeni, kayit
        kayit["geri_alindi"] = f"düzeltme skoru düşürdü ({yeni.skor:.2f} < {surum.skor:.2f})"
        return surum, kayit


# ----------------------------------------------------------------------
def _kalan_ozeti(sonuc: RunResult) -> dict:
    """Canlı izleme için: geçemeyen testler ve ilkinin kısa nedeni."""
    if sonuc.import_error:
        return {"kalan": [], "neden": sonuc.import_error.strip().splitlines()[-1][:90]}
    kalan = [t for t in sonuc.tests if t.status != "pass"]
    neden = ""
    if kalan:
        satirlar = [x.strip() for x in (kalan[0].message or kalan[0].status).splitlines() if x.strip()]
        anlamli = [x for x in satirlar if x.startswith(("AssertionError:", "SÜRE", "ÇALIŞMA", "YANLIŞ", "ÜRETİCİ"))
                   or "Error" in x[:40]]
        neden = (anlamli or satirlar or [kalan[0].status])[0].replace("AssertionError: ", "")[:90]
    return {"kalan": [t.name for t in kalan][:6], "neden": neden}


def _normal(kod: str) -> str:
    return re.sub(r"\s+", " ", kod).strip()


def _gecen_toplam(sonuc: RunResult, haric: set[str]) -> tuple[int, int]:
    sayilan = [t for t in sonuc.tests if t.name not in haric]
    return sum(t.status == "pass" for t in sayilan), len(sayilan)


def kaydet(cozum: Cozum, ayar: Ayarlar, gorev: str) -> Path:
    """Çalışmanın tam kaydını (tüm adaylar/sürümler) JSON olarak saklar."""
    klasor = Path(ayar.runs_dir)
    klasor.mkdir(parents=True, exist_ok=True)
    ad = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    veri = {
        "gorev": gorev, "ayarlar": ayar.to_dict(), "ozet": cozum.ozet(), "plan": cozum.plan,
        "arastirma": cozum.arastirma, "testler": cozum.testler, "kod": cozum.kod,
        "adaylar": [{
            "no": a.no, "sicaklik": a.sicaklik, "kip": a.kip,
            "surumler": [{"kaynak": s.kaynak, "skor": s.skor, "kok_neden": s.kok_neden,
                          "kod": s.kod, "sonuc": s.sonuc.to_dict()} for s in a.surumler],
        } for a in cozum.adaylar],
    }
    yol = klasor / f"{ad}.json"
    yol.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    (klasor / f"{ad}_cozum.py").write_text(cozum.kod + "\n", encoding="utf-8")
    return yol
