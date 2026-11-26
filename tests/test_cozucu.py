"""Çözücü döngüsü: self-debug, izleme, şüpheli test, kümeleme, doğrulama, paralel, iptal."""
import os
import tempfile
import threading

import pytest

from kodx.config import Ayarlar
from kodx.cozucu import KodX
from kodx.llm import Iptal, ScriptedLLM
from kodx.modules import ModulYoneticisi, Modul, Tehlikeli
from kodx.sandbox import Sandbox
from sahte import BUGLI, DOGRU, DUZELTME, KULLANICI_TESTLERI, Beyin

CALISMA = os.path.join(tempfile.gettempdir(), "kodx_test_runs")

GOREV = "ebob(a, b) fonksiyonunu yaz: iki tam sayının en büyük ortak bölenini döndürsün."


def ayar(**kw):
    a = Ayarlar(model="sahte", runs_dir=CALISMA).efor_uygula("dengeli")
    a.test_timeout = 2.0
    return a.guncelle(**kw)


def test_self_debug_ve_calisma_izi_debuggera_gider():
    beyin = Beyin(coder=[BUGLI], debugger=[DUZELTME])
    c = KodX(ayar(), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert c.basarili and c.gecen == c.toplam == 3
    a = c.adaylar[0]
    assert [s.kaynak for s in a.surumler] == ["uret", "debug"] and "Öklid" in a.surumler[1].kok_neden
    # Faz 1: üç adayın ilk sürümü; faz 2: ilk aday çözünce diğerleri debug'a girmez (erken durdurma)
    assert len(c.adaylar) == 3 and [len(x.surumler) for x in c.adaylar] == [2, 1, 1]
    debug_mesaji = beyin.mesajlar["debugger"][0][1]["content"]
    assert "EXECUTION TRACE" in debug_mesaji and "call ebob(" in debug_mesaji
    # Kullanıcı testleri kodlayıcıya şartname olarak gösterilir
    assert "MUST PASS THESE TESTS" in beyin.mesajlar["coder"][0][1]["content"]


def test_dusunmeyen_modele_akil_yurutme_alani_acilir():
    beyin = Beyin(coder=[DOGRU])
    KodX(ayar(plan=False, verify=False, n_candidates=1), ScriptedLLM(beyin), dusunuyor=False).coz(GOREV, KULLANICI_TESTLERI)
    assert "Reasoning:" in beyin.mesajlar["coder"][0][0]["content"]
    beyin = Beyin(coder=[DOGRU])
    KodX(ayar(plan=False, verify=False, n_candidates=1), ScriptedLLM(beyin), dusunuyor=True).coz(GOREV, KULLANICI_TESTLERI)
    assert "Reasoning:" not in beyin.mesajlar["coder"][0][0]["content"]


def test_aday_havuzu_yaklasimlari():
    beyin = Beyin(coder=["```python\ndef ebob(a, b):\n    return 1\n```"], debugger=["## Root cause\nx\n" + DOGRU])
    c = KodX(ayar(n_candidates=6, early_stop=False, verify=False, kumeleme=False, max_fix_rounds=0, ek_aday=0),
             ScriptedLLM(beyin), dusunuyor=False).coz(GOREV, KULLANICI_TESTLERI)
    assert [a.kip for a in c.adaylar] == ["saf", "standart", "standart", "basit", "basit", "alternatif"]
    assert [a.sicaklik for a in c.adaylar] == [0.0, 0.0, 0.6, 0.7, 0.8, 0.9]
    m = beyin.mesajlar["coder"]
    sistem, kullanici = m[0][0]["content"], m[0][1]["content"]
    assert "Reasoning:" not in sistem and "PLAN:" not in kullanici          # saf aday: ham model
    assert "PLAN:" in m[1][1]["content"] and "Reasoning:" in m[1][0]["content"]
    assert "PLAN:" not in m[3][1]["content"] and "brute-force" in m[3][1]["content"]
    assert "PLAN:" in m[5][1]["content"] and "ALTERNATIVE" in m[5][1]["content"]
    assert "MUST PASS THESE TESTS" in kullanici                            # kullanıcı testi şartnamedir


def test_pivot_ilerlemeyen_debugda():
    s1 = "## Root cause\nx\n```python\ndef ebob(a, b):\n    return 1 + 0\n```"
    beyin = Beyin(coder=["```python\ndef ebob(a, b):\n    return 1\n```"], debugger=[s1, DUZELTME])
    c = KodX(ayar(max_fix_rounds=3, n_candidates=1, verify=False, patience=3), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert c.basarili
    d = beyin.mesajlar["debugger"]
    assert "did NOT improve" not in d[0][1]["content"] and "did NOT improve" in d[1][1]["content"]


def test_genis_havuz_cogunluk_tek_sans_eseriyi_eler():
    # Model testi yanlış: ikinci_buyuk([4, 4]) == 4 bekliyor. Tekrarları atmayan yanlış kod onu geçer
    # (skor 1.0), üç doğru aday geçemez (0.75). Eski seçim tek yanlış adayı alırdı.
    testler = ("```python\nfrom solution import *\n"
               "def test_a(): assert ikinci_buyuk([1, 3, 2]) == 2\n"
               "def test_b(): assert ikinci_buyuk([5, 1, 9]) == 5\n"
               "def test_c(): assert ikinci_buyuk([7, 3]) == 3\n"
               "def test_d(): assert ikinci_buyuk([4, 4, 1]) == 4\n```")
    beyin = Beyin(coder=[IKINCI_DOGRU, IKINCI_DOGRU2, IKINCI_YANLIS, IKINCI_DOGRU], tests=testler,
                  debugger=["## Root cause\nx\n" + IKINCI_DOGRU],
                  inputs="```python\nINPUTS = [([5, 5, 3],), ([1, 2],)]\n```")
    c = KodX(ayar(n_candidates=4, early_stop=False, verify=False, plan=False, max_fix_rounds=0,
                  ek_aday=0, supheli_eleme=False, kumeleme_esik=0.3), ScriptedLLM(beyin)).coz(IKINCI_GOREV)
    assert "set(" in c.kod and c.secim["yontem"] == "cogunluk" and c.secim["destek"] == 3


def test_uzlasida_dogrulayici_atlanir():
    beyin = Beyin(coder=[DOGRU], verifier=['{"verdict": "FAIL", "issues": ["hayali"]}'])
    c = KodX(ayar(n_candidates=3, early_stop=False), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert c.dogrulama["karar"] == "ATLANDI" and "verifier" not in beyin.mesajlar


def test_yanlis_model_testi_supheli_sayilir():
    beyin = Beyin(coder=[DOGRU], debugger=[DOGRU])
    c = KodX(ayar(max_fix_rounds=1, kumeleme=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.test_kaynagi == "model" and c.supheli_testler == ["test_yanlis"]
    assert c.basarili and c.toplam == 3 and len(c.adaylar) == 3
    assert all(len(a.surumler) == 1 for a in c.adaylar)  # aynı kod -> boşuna tur yok


def test_supheli_eleme_kapatilabilir():
    beyin = Beyin(coder=[DOGRU], debugger=[DOGRU])
    c = KodX(ayar(max_fix_rounds=0, supheli_eleme=False, kumeleme=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.supheli_testler == [] and c.gecen == 3 and c.toplam == 4


def test_sabir_ilerlemesiz_adayi_birakir():
    s1 = "## Root cause\nx\n```python\ndef ebob(a, b):\n    return 1 + 0\n```"
    s2 = "## Root cause\ny\n```python\ndef ebob(a, b):\n    return 0 + 1\n```"
    beyin = Beyin(coder=["```python\ndef ebob(a, b):\n    return 1\n```"], debugger=[s1, s2])
    c = KodX(ayar(max_fix_rounds=5, n_candidates=1, verify=False), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert len(c.adaylar[0].surumler) == 3


def test_sozdizimi_hatasi_statik_yakalanir():
    beyin = Beyin(coder=["```python\ndef ebob(a, b)\n    return 1\n```"], debugger=[DUZELTME])
    c = KodX(ayar(), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    ilk = c.adaylar[0].surumler[0].sonuc
    assert ilk.backend == "statik" and "SyntaxError" in ilk.import_error and c.basarili


def test_dogrulayici_skoru_dusuremez():
    kotu = "## Root cause\nyanlış\n```python\ndef ebob(a, b):\n    return 1\n```"
    beyin = Beyin(coder=[DOGRU], debugger=[kotu], verifier=['{"verdict": "FAIL", "issues": ["hayali"]}'])
    c = KodX(ayar(saf_capa=False), ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert c.basarili and "while b" in c.kod and "geri_alindi" in c.dogrulama


IKINCI_GOREV = "ikinci_buyuk(xs) fonksiyonunu yaz: listedeki en büyük İKİNCİ FARKLI değeri döndürsün."
IKINCI_DOGRU = "```python\ndef ikinci_buyuk(xs):\n    return sorted(set(xs))[-2]\n```"
IKINCI_DOGRU2 = "```python\ndef ikinci_buyuk(xs):\n    u = sorted(set(xs), reverse=True)\n    return u[1]\n```"
IKINCI_YANLIS = "```python\ndef ikinci_buyuk(xs):\n    return sorted(xs)[-2]\n```"  # tekrarlarda yanlış
ZAYIF_TESTLER = "```python\nfrom solution import *\ndef test_a(): assert ikinci_buyuk([1, 3, 2]) == 2\n```"


def test_davranissal_kumeleme_cogunlugu_secer():
    # Üç aday da zayıf testi geçiyor; yanlış olan ilk sırada (en düşük sıcaklık)
    beyin = Beyin(coder=[IKINCI_YANLIS, IKINCI_DOGRU, IKINCI_DOGRU2], tests=ZAYIF_TESTLER,
                  inputs="```python\nINPUTS = [([5, 5, 3],), ([1, 2],), ([9, 9, 9, 1],)]\n```")
    c = KodX(ayar(n_candidates=3, early_stop=False, verify=False, plan=False), ScriptedLLM(beyin)).coz(IKINCI_GOREV)
    assert c.secim["yontem"] == "cogunluk" and c.secim["kumeler"] == [2, 1]
    assert "set(" in c.kod
    assert Sandbox().run(c.kod, "from solution import *\ndef test_t(): assert ikinci_buyuk([5,5,3]) == 3").ok


def test_kumeleme_beraberlikte_hakem():
    beyin = Beyin(coder=[IKINCI_YANLIS, IKINCI_DOGRU], tests=ZAYIF_TESTLER,
                  inputs="```python\nINPUTS = [([5, 5, 3],)]\n```",
                  adjudicate='{"winner": "B", "reason": "farklı değer istenmiş"}')
    c = KodX(ayar(n_candidates=2, early_stop=False, verify=False, plan=False), ScriptedLLM(beyin)).coz(IKINCI_GOREV)
    assert c.secim["yontem"] == "hakem" and "set(" in c.kod
    hakem_mesaji = beyin.mesajlar["adjudicate"][0][1]["content"]
    assert "Group A" in hakem_mesaji and "Group B" in hakem_mesaji


def test_kumeleme_kapaliyken_skor_sirasi():
    beyin = Beyin(coder=[IKINCI_YANLIS, IKINCI_DOGRU], tests=ZAYIF_TESTLER)
    c = KodX(ayar(n_candidates=2, early_stop=False, verify=False, plan=False, kumeleme=False),
             ScriptedLLM(beyin)).coz(IKINCI_GOREV)
    assert c.secim["yontem"] == "skor" and "distinguish_inputs" not in beyin.mesajlar


def test_paralel_adaylar():
    beyin = Beyin(coder=[DOGRU])
    c = KodX(ayar(n_candidates=4, paralel=4, early_stop=False, verify=False, kumeleme=False),
             ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert len(c.adaylar) == 4 and c.basarili
    assert sorted(s for r, s in beyin.gorulen if r == "coder") == [0.0, 0.0, 0.6, 0.7]


def test_iptal():
    olay = threading.Event()
    olay.set()
    with pytest.raises(Iptal):
        KodX(ayar(), ScriptedLLM(Beyin()), iptal=olay).coz(GOREV, KULLANICI_TESTLERI)


def test_tehlikeli_modul_ve_bozuk_eklenti():
    b = Tehlikeli().check_code("import os\nimport urllib.parse\nos.system('ls')", None)
    assert b and "os.system()" in b[0].mesaj and "urllib.parse" not in b[0].mesaj

    class Bozuk(Modul):
        ad = "bozuk"

        def check_code(self, kod, ctx):
            raise RuntimeError("patladım")
    y = ModulYoneticisi([Bozuk()])
    assert y.check_code("x=1", None) == [] and "bozuk.check_code" in y.hatalar[0]


def test_netlestirme_kodlayiciya_gider():
    beyin = Beyin(coder=[DOGRU])
    beyin_eski = beyin.__call__
    def cevap(m, t):
        from sahte import rol
        if rol(m) == "clarifier":
            return "CLARIFIED REQUIREMENTS:\n- ebob(0, 0): 0 döner (matematik tanımı)"
        return beyin_eski(m, t)
    KodX(ayar(n_candidates=1, verify=False, plan=False), ScriptedLLM(cevap)).coz(GOREV, KULLANICI_TESTLERI)
    assert "ebob(0, 0): 0 döner" in beyin.mesajlar["coder"][0][1]["content"]


def test_uyarlanabilir_hesap_ek_aday_uretir():
    kotu = "```python\ndef ebob(a, b):\n    return 1\n```"
    beyin = Beyin(coder=[kotu, kotu, DOGRU], debugger=["## Root cause\ntakıldım\n" + kotu])
    c = KodX(ayar(n_candidates=2, ek_aday=3, early_stop=False, verify=False, kumeleme=False, max_fix_rounds=1),
             ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert c.basarili and len(c.adaylar) == 3          # 2 normal + 1 ek, çözünce durdu
    assert "PREVIOUS ATTEMPTS FAILED" in beyin.mesajlar["coder"][2][1]["content"]


def test_kolay_gorevde_ek_aday_yok():
    beyin = Beyin(coder=[DOGRU])
    c = KodX(ayar(n_candidates=2, ek_aday=3, early_stop=False, verify=False, kumeleme=False),
             ScriptedLLM(beyin)).coz(GOREV, KULLANICI_TESTLERI)
    assert len(c.adaylar) == 2
