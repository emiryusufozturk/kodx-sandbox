"""Program (stdin/stdout) ve çağrı biçimli (LeetCode) görevler, zorlama testi."""
import os
import tempfile

from kodx import program as P
from kodx.config import Ayarlar
from kodx.cozucu import KodX
from kodx.llm import ScriptedLLM
from kodx.sandbox import Sandbox

from sahte import Beyin

CALISMA = os.path.join(tempfile.gettempdir(), "kodx_test_runs")

GOREV = "Read n and then n integers; print their sum.\nConstraints: 1 <= n <= 2*10^5"
ORNEK = [("3\n1 2 3\n", "6\n"), ("1\n5\n", "5")]
HIZLI = "```python\nimport sys\nd = sys.stdin.read().split()\nn = int(d[0])\nprint(sum(map(int, d[1:1 + n])))\n```"
YAVAS = ("```python\nimport sys\nd = sys.stdin.read().split()\nn = int(d[0])\na = list(map(int, d[1:1 + n]))\n"
         "t = 0\nfor i in range(n):\n    for j in range(i, min(n, i + 3000)):\n        t += 1\nprint(sum(a))\n```")
URETICI = ("```python\nimport random\nrandom.seed(0)\nn = 200000\n"
           "print(n)\nprint(' '.join(str(random.randint(1, 10**9)) for _ in range(n)))\n```")


def ayar(**kw):
    a = Ayarlar(runs_dir=CALISMA).efor_uygula("dengeli")
    return a.guncelle(plan=False, netlestir=False, verify=False, generate_tests=False, test_timeout=2.0,
                      total_timeout=120.0, **kw)


def coz(beyin, **kw):
    return KodX(ayar(**kw), ScriptedLLM(beyin)).coz(
        GOREV, ornekler=P.stdin_ornek_testleri(ORNEK, 2.0), gorev_turu="program",
        zorlama_ornegi=ORNEK[0][0], rekabet=True)


def test_hizli_saf_aday_capa_olur():
    beyin = Beyin(coder=[HIZLI], zorlama=URETICI)
    c = coz(beyin, n_candidates=3, early_stop=False)
    assert c.secim["yontem"] == "saf_capa" and c.basarili and "test_zorlama" in (c.testler or "")


def test_yavas_saf_aday_zorlamada_elenir():
    # Saf aday örnekleri geçiyor ama büyük girdide yavaş: çapa olmaz, hızlı aday seçilir
    beyin = Beyin(coder=[YAVAS, HIZLI, HIZLI], zorlama=URETICI)
    c = coz(beyin, n_candidates=3, early_stop=False, max_fix_rounds=0)
    assert c.secim["yontem"] != "saf_capa" and "3000" not in c.kod and c.basarili
    assert "test_zorlama" not in c.supheli_testler
    yavas = c.adaylar[0].surumler[0].sonuc
    assert any(t.name == "test_zorlama" and "SÜRE SINIRI" in t.message for t in yavas.tests)


def test_hepsi_yavassa_zorlama_supheli_sayilmaz_ve_debug_hiz_ister():
    beyin = Beyin(coder=[YAVAS], zorlama=URETICI, debugger=["## Root cause\nO(n*k)\n" + HIZLI])
    c = coz(beyin, n_candidates=2, early_stop=False, max_fix_rounds=1, ek_aday=0)
    assert "test_zorlama" not in c.supheli_testler and c.basarili
    assert "SÜRE SINIRI" in beyin.mesajlar["debugger"][0][1]["content"]


def test_bozuk_uretici_zorlamayi_atlar():
    beyin = Beyin(coder=[HIZLI], zorlama="```python\nraise SystemExit(3)\n```")
    c = coz(beyin, n_candidates=1)
    assert "test_zorlama" not in (c.testler or "") and c.basarili


def test_cagri_bicimi_ornek_ve_zorlama():
    st = ("```python\nclass Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
          "        g = {}\n        for i, x in enumerate(nums):\n            if target - x in g:\n"
          "                return [g[target - x], i]\n            g[x] = i\n```")
    uretici = ("```python\nimport random\nrandom.seed(0)\nn = 100000\n"
               "print('[' + ','.join(str(random.randint(1, 10**9)) for _ in range(n)) + ']')\nprint(7)\n```")
    ornek = [("[2,7,11,15]\n9", "[0,1]"), ("[3,2,4]\n6", "[1,2]")]
    beyin = Beyin(coder=[st], zorlama=uretici)
    c = KodX(ayar(n_candidates=2, early_stop=False), ScriptedLLM(beyin),
             kod_hazirla=lambda k: "from typing import *\n" + k).coz(
        "Two sum.", ornekler=P.cagri_ornek_testleri(ornek, "twoSum"), cagri_hedefi=("Solution", "twoSum"),
        zorlama_ornegi=ornek[0][0], rekabet=True)
    assert c.basarili and c.secim["yontem"] == "saf_capa"
    assert {t.name for t in c.adaylar[0].surumler[0].sonuc.tests} == {"test_ornek_1", "test_ornek_2", "test_zorlama"}


def test_gizli_puanlama_ilk_hatada_durur():
    testler = [{"input": "1\n1\n", "output": "1"}] + [{"input": "1\n2\n", "output": "999"}] * 50
    kod, ek = P.gizli_test("program", testler, 2.0)
    r = Sandbox(test_timeout=60, total_timeout=120).run(HIZLI.split("```python\n")[1].split("```")[0], kod,
                                                       program=True, ek_dosyalar=ek)
    assert not r.ok and r.duration < 20
