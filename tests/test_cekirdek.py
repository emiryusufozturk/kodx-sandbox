"""Ayıklama, sandbox, model kayıtları, ayarlar."""

import pytest

from kodx.config import Ayarlar, model_coz
from kodx.extract import extract_code, extract_json, extract_tool_calls, top_level_functions
from kodx.llm import LLM, strip_think
from kodx.providers import ModelKaydi, ModelKayitlari
from kodx.sandbox import Sandbox
from conftest import sadece_linux
from sahte import BUGLI


def test_strip_think_varyasyonlari():
    assert strip_think("<think>uzun düşünce</think>cevap") == "cevap"
    assert strip_think("açılışı yutulmuş düşünce</think>\ncevap") == "cevap"
    assert strip_think("<think>yarıda kesildi") == ""


def test_extract_code_ve_json():
    assert extract_code("```python\nx = 1\n```\nDüzeltilmiş:\n```python\nx = 2\n```") == "x = 2"
    assert extract_code("```python\ndef f():\n    return 1") == "def f():\n    return 1"
    assert extract_code(BUGLI).startswith("def ebob")
    assert extract_json('Tamam: {"verdict": "PASS"} bitti') == {"verdict": "PASS"}
    assert extract_json("<think>[1]</think>```json\n[\"a\"]\n```") == ["a"]
    assert top_level_functions("def a(): pass\nclass B: pass\ndef c(): pass") == ["a", "c"]


def test_tool_call_ayiklama_ve_onarim():
    # Ham satır sonu içeren bozuk JSON (modeller kod yazarken sık yapar)
    metin = ('Önce dosyayı yazayım.\n<tool_call>\n{"name": "write_file", "arguments": '
             '{"path": "a.py", "content": "def f():\n    return 1\n",}}\n</tool_call>')
    c = extract_tool_calls(metin)
    assert c == [{"name": "write_file", "arguments": {"path": "a.py", "content": "def f():\n    return 1\n"}}]
    # arguments string olarak gelirse
    c = extract_tool_calls('<tool_call>{"name": "grep", "arguments": "{\\"pattern\\": \\"x\\"}"}</tool_call>')
    assert c[0]["arguments"] == {"pattern": "x"}
    # onarılamaz
    assert extract_tool_calls("<tool_call>{bozuk</tool_call>")[0]["name"] == "__bozuk__"


def test_sandbox_assert_detayi_izleme_ve_zaman_asimi():
    kod = ("def ikinci(xs):\n    en = ik = xs[0]\n    for x in xs[1:]:\n        if x > en:\n"
           "            ik, en = en, x\n    return ik\n\ndef dongu():\n    while True: pass\n")
    test = ("from solution import *\n"
            "def test_ok(): assert ikinci([1, 5]) == 1\n"
            "def test_yanlis(): assert ikinci([1, 5, 3]) == 3\n"
            "def test_dongu(): dongu()\n")
    r = Sandbox(test_timeout=0.5).run(kod, test, izle=True)
    assert {t.name: t.status for t in r.tests} == {"test_ok": "pass", "test_yanlis": "fail", "test_dongu": "timeout"}
    fb = r.feedback()
    assert "gelen): 1" in fb and "beklenen): 3" in fb
    assert "EXECUTION TRACE of test_yanlis" in fb and "call ikinci(xs=[1, 5, 3])" in fb
    assert "return ikinci -> 1" in fb


def test_sandbox_cagri_modu():
    s = Sandbox().call("def f(x):\n    return 10 // x\n", "f", "INPUTS = [(5,), (0,), (2,)]")
    assert s.outputs == ["2", "!HATA:ZeroDivisionError", "5"] and s.inputs[0] == "(5,)"


def test_sandbox_limitler():
    assert Sandbox(total_timeout=2).run("while True: pass\n", None).timed_out
    r = Sandbox().run("def f(:\n  pass", None)
    assert "solution.py" in r.import_error and "_kodx_runner" not in r.import_error


@sadece_linux
def test_sandbox_bellek_siniri():
    r = Sandbox(memory_mb=256).run("x = bytearray(3 * 1024**3)\n", None)
    assert "MemoryError" in r.import_error


def test_sandbox_proje_kopyasi_orijinale_dokunmaz(tmp_path):
    (tmp_path / "a.txt").write_text("orijinal")
    r = Sandbox().run_project(str(tmp_path), ["-c", "open('a.txt','w').write('bozuldu'); print('ok')"])
    assert r.returncode == 0 and "ok" in r.stdout
    assert (tmp_path / "a.txt").read_text() == "orijinal"


def test_model_kayitlari(tmp_path, monkeypatch):
    k = ModelKayitlari(str(tmp_path / "m.json"))
    k.ekle(ModelKaydi(ad="pro", model="qwen:7b", api_key="env:KODX_TEST_ANAHTAR", dusunme="var"))
    k.ekle(ModelKaydi(ad="gizli", api_key="sahte-anahtar-2"))
    monkeypatch.setenv("KODX_TEST_ANAHTAR", "abc123")
    assert k.al("pro").gercek_api_key() == "abc123"
    assert k.al("gizli").guvenli_dict()["api_key"] == "***"
    # Arayüzden maskeli değer gelirse eski anahtar korunur
    k.ekle(ModelKaydi(ad="gizli", api_key="***", notlar="güncel"))
    assert k.al("gizli").api_key == "sahte-anahtar-2" and k.al("gizli").notlar == "güncel"
    k.sil("gizli")
    assert [m.ad for m in k.listele()] == ["pro"]
    with pytest.raises(KeyError):
        k.al("yok")


def test_dusunme_tahmini():
    assert ModelKaydi(ad="x", model="deepseek-r1:7b").dusunuyor_mu()
    assert not ModelKaydi(ad="x", model="qwen2.5-coder:7b").dusunuyor_mu()
    assert not ModelKaydi(ad="x", model="qwq", dusunme="yok").dusunuyor_mu()


def test_model_coz_kayitli_ve_ham(tmp_path):
    dosya = str(tmp_path / "m.json")
    ModelKayitlari(dosya).ekle(ModelKaydi(ad="pro", model="qwen:7b", base_url="http://x/v1",
                                          system_rolu=False, embed_model="emb", extra={"top_p": 0.9}))
    a = Ayarlar(model="pro", modeller_dosyasi=dosya)
    llm, kayit = model_coz(a)
    assert llm.model == "qwen:7b" and llm.system_as_user and llm.extra == {"top_p": 0.9}
    assert a.embed_model == "emb"
    llm, kayit = model_coz(Ayarlar(model="ham-model", base_url="http://y/v1", modeller_dosyasi=dosya))
    assert llm.model == "ham-model" and llm.base_url == "http://y/v1"


def test_ayar_kopya_bagimsiz():
    a = Ayarlar()
    b = a.kopya(n_candidates=9)
    b.temperatures.append(5.0)
    assert a.n_candidates != 9 and 5.0 not in a.temperatures


def test_llm_http_ve_kullanim(sunucu):
    llm = LLM(model="qwen-sahte:7b", base_url=sunucu.url)
    assert llm.list_models() == ["deepseek-sahte:6.7b", "qwen-sahte:7b"]
    from kodx.prompts import PROMPTS
    assert "Öklid" in llm.ask(PROMPTS["planner"], "görev")
    assert llm.kullanim() == {"cagri": 1, "prompt_token": 100, "uretim_token": 20}
    assert len(llm.embed(["retry", "x"], "e")) == 2
    assert llm.rerank("q", ["retry kodu", "başka"], "r") == [1.0, 0.0]
    LLM(model="m", base_url=sunucu.url, system_as_user=True).chat(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert sunucu.istekler[-1]["messages"] == [{"role": "user", "content": "S\n\n---\n\nU"}]


def test_sure_cpu_zamaniyla_olculur():
    # Uyuyan kod CPU harcamaz: makine meşgulken bekleyen doğru kod cezalandırılmamalı
    kod = "import time\ndef yavas():\n    time.sleep(1.5)\n    return 1\ndef dongu():\n    while True: pass\n"
    test = ("from solution import *\n"
            "def test_uyuyan(): assert yavas() == 1\n"
            "def test_dongu(): dongu()\n")
    r = Sandbox(test_timeout=1.0, total_timeout=30).run(kod, test)
    assert {t.name: t.status for t in r.tests} == {"test_uyuyan": "pass", "test_dongu": "timeout"}


def test_eszamanli_sinir_altinda_paralel_calisma():
    from concurrent.futures import ThreadPoolExecutor
    from kodx import sandbox as sb_mod
    sb = Sandbox(test_timeout=2.0)
    with ThreadPoolExecutor(max_workers=12) as h:
        sonuc = list(h.map(lambda i: sb.run(f"def f():\n    return {i}\n",
                                            f"from solution import *\ndef test_a(): assert f() == {i}\n").ok, range(12)))
    assert all(sonuc) and sb_mod.ESZAMANLI >= 1
