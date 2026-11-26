"""Görev metnindeki örneklerin güvenilir teste dönüşmesi ve yanlış model testine karşı koruma."""
import os
import tempfile

from kodx.config import Ayarlar
from kodx.cozucu import KodX
from kodx.llm import ScriptedLLM
from kodx.ornekler import ornek_test_kodu, ornekleri_cikar
from kodx.sandbox import Sandbox
from conftest import sadece_linux
from sahte import Beyin

CALISMA = os.path.join(tempfile.gettempdir(), "kodx_test_runs")

GOREV = '''Complete the following Python function.

```python
def ucun_kati(n: int) -> bool:
    """n 3'ün katıysa True döndür.
    >>> ucun_kati(9)
    True
    >>> ucun_kati(0)
    True
    >>> ucun_kati(4)
    False
    """
```'''


def test_doctest_ve_ok_bicimleri():
    assert ornekleri_cikar(GOREV) == [("ucun_kati(9)", "True"), ("ucun_kati(0)", "True"), ("ucun_kati(4)", "False")]
    metin = ("def topla(xs):\n    '''\n    topla([1, 2]) ➞ 3\n    topla([]) == 0\n    topla([1.5]) -> 1.5\n"
             "    yok_boyle(1) ➞ 2\n    topla(x) ➞ bir sayı\n    '''")
    assert ornekleri_cikar(metin) == [("topla([1, 2])", "3"), ("topla([])", "0"), ("topla([1.5])", "1.5")]


def test_ornek_testleri_calisir_ve_float_toleransli():
    kod, n = ornek_test_kodu("def ort(xs):\n    '''\n    >>> ort([1, 2])\n    1.5\n    >>> ort([0.1, 0.2])\n    0.15\n    '''")
    assert n == 2
    r = Sandbox().run("def ort(xs):\n    return sum(xs) / len(xs)\n", kod)
    assert r.ok  # 0.1+0.2 kayan nokta farkı tolere edilir
    r = Sandbox().run("def ort(xs):\n    return 0\n", kod)
    assert "gelen=0 beklenen=1.5" in r.feedback()


DOGRU = "```python\ndef ucun_kati(n):\n    return n % 3 == 0\n```"
BOZUK_DUZELTME = "## Root cause\ntest_sifir istiyor\n```python\ndef ucun_kati(n):\n    return n != 0 and n % 3 == 0\n```"
YANLIS_TESTLER = ("```python\nfrom solution import *\n"
                  "def test_uc(): assert ucun_kati(3) == True\n"
                  "def test_bes(): assert ucun_kati(5) == False\n"
                  "def test_sifir(): assert ucun_kati(0) == False\n```")   # görev metniyle çelişiyor


def ayar(**kw):
    return Ayarlar(runs_dir=CALISMA).efor_uygula("dengeli").guncelle(**kw)


def test_yanlis_model_testi_dogru_kodu_bozamaz():
    beyin = Beyin(coder=[DOGRU], debugger=[BOZUK_DUZELTME], tests=YANLIS_TESTLER)
    c = KodX(ayar(n_candidates=2, early_stop=False, kumeleme=False, verify=False, max_fix_rounds=2),
             ScriptedLLM(beyin)).coz(GOREV)
    assert "n % 3 == 0" in c.kod and "n != 0" not in c.kod
    assert c.supheli_testler == ["test_sifir"] and c.basarili
    # İki fazlı akış: yanlış test debug'dan önce elendi, doğru kod hiç debug'a girmedi
    assert "debugger" not in beyin.mesajlar
    assert all(len(a.surumler) == 1 for a in c.adaylar)


def test_debugger_supheli_testi_hic_gormez():
    # Bir aday yanlış (örneği geçemiyor) -> debug'a girer; ama şüpheli test ona gösterilmez
    yanlis = "```python\ndef ucun_kati(n):\n    return n > 3\n```"
    beyin = Beyin(coder=[DOGRU, yanlis, yanlis], debugger=["## Root cause\nx\n" + DOGRU], tests=YANLIS_TESTLER)
    c = KodX(ayar(n_candidates=3, early_stop=False, kumeleme=False, verify=False, max_fix_rounds=1,
                  saf_capa=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.supheli_testler == ["test_sifir"] and c.basarili
    geri = beyin.mesajlar["debugger"][0][1]["content"]
    assert "test_sifir" not in geri and "EXAMPLE from the task" in geri


def test_sarmalanmis_doctest_ornegi():
    from kodx.ornekler import ornekleri_cikar
    metin = ('def kok(xs):\n    """\n    >>> round(kok([1, 2]), 2) # f(x) = 1 + 2x\n    -0.5\n'
             '    >>> a = [1]\n    >>> kok(a)\n    1\n    >>> kok([1]).real\n    1\n    """\n')
    assert [b for _, b in ornekleri_cikar(metin)] == ["-0.5"]  # serbest değişken / öznitelik elendi


def test_sadece_ornek_testlerle_calisir():
    beyin = Beyin(coder=["```python\ndef ucun_kati(n):\n    return n > 3\n```"], debugger=["## Root cause\nx\n" + DOGRU])
    c = KodX(ayar(generate_tests=False, n_candidates=1, verify=False, plan=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.test_kaynagi == "ornek" and c.basarili and c.toplam == 3
    geri = beyin.mesajlar["debugger"][0][1]["content"]
    assert "EXAMPLE from the task" in geri and "gelen=" in geri


def test_ornek_testler_kapatilabilir():
    beyin = Beyin(coder=[DOGRU])
    c = KodX(ayar(generate_tests=False, ornek_testler=False, n_candidates=1, verify=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.test_kaynagi == "yok"


def test_cok_satirli_doctest():
    metin = ('def bol(xs):\n    """Parçala.\n    >>> bol([1, 2,\n    ...      3])\n    [[1],\n     [2, 3]]\n'
             '    >>> bol([])\n    []\n    """\n')
    assert ornekleri_cikar(metin) == [("bol([1, 2,\n     3])", "[[1], [2, 3]]"), ("bol([])", "[]")]
    kod, n = ornek_test_kodu(metin)
    assert n == 2 and Sandbox().run("def bol(xs):\n    return [xs[:1], xs[1:]] if xs else []\n", kod).ok


@sadece_linux
def test_bellek_siniri_buyuk_rezervasyonu_engellemez_ama_kullanimi_engeller():
    r = Sandbox(memory_mb=256).run(
        "import mmap\nm = mmap.mmap(-1, 3 * 1024**3, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ)\n", None)
    assert not r.import_error  # sadece rezervasyon (yazılamaz eşleme): artık çökmüyor
    r = Sandbox(memory_mb=256).run("x = bytearray(1024**3)\n", None)
    assert r.import_error and "MemoryError" in r.import_error  # gerçek kullanım hâlâ sınırlı


def test_saf_capa_uydurulmus_kurali_ezer():
    # Plan gören adaylar uydurulmuş bir kurala uyuyor (0 -> False), model testi de onu istiyor;
    # örnekler ise 0 -> True diyor. Saf aday örnekleri geçtiği için cevap odur, debug yok.
    beyin = Beyin(coder=[DOGRU, BOZUK_DUZELTME, BOZUK_DUZELTME], tests=YANLIS_TESTLER)
    c = KodX(ayar(n_candidates=3, early_stop=False, supheli_eleme=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.secim["yontem"] == "saf_capa" and "n != 0" not in c.kod
    assert "debugger" not in beyin.mesajlar and "verifier" not in beyin.mesajlar


def test_saf_capa_ornegi_gecemeyince_devre_disi():
    yanlis = "```python\ndef ucun_kati(n):\n    return n > 3\n```"
    beyin = Beyin(coder=[yanlis, DOGRU, DOGRU], tests=YANLIS_TESTLER)
    c = KodX(ayar(n_candidates=3, early_stop=False, kumeleme=False, verify=False), ScriptedLLM(beyin)).coz(GOREV)
    assert c.secim["yontem"] != "saf_capa" and "n % 3 == 0" in c.kod


def test_tek_elemanli_tuple_belirsizligi():
    from kodx.ornekler import ornek_test_kodu
    from kodx.sandbox import Sandbox
    metin = 'def bf(a, b):\n    """\n    bf("Earth", "Mercury") ==> ("Venus")\n    """\n'
    kod, n = ornek_test_kodu(metin)
    for cevap in ('("Venus",)', '"Venus"'):
        r = Sandbox().run(f"def bf(a, b):\n    return {cevap}\n", kod)
        assert r.passed == 1, cevap
