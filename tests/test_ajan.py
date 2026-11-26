"""Ajan modu: araçlar, güvenli alan, metin ve native protokol, diff/uygula, korumalar."""
import json

import pytest

from kodx.ajan import Ajan, uygula
from kodx.araclar import AracHatasi, AracSeti, CalismaAlani
from kodx.config import Ayarlar
from kodx.cozucu import KodX
from kodx.llm import LLM, ScriptedLLM
from kodx.providers import ModelKaydi
from kodx.sandbox import Sandbox
from sahte import DOGRU, Beyin, SahteSunucu


@pytest.fixture
def hesap(tmp_path):
    kok = tmp_path / "hesap"
    kok.mkdir()
    (kok / "hesap.py").write_text("def topla(a, b):\n    return a - b\n", encoding="utf-8")
    (kok / "test_hesap.py").write_text("from hesap import topla\n\ndef test_topla():\n    assert topla(2, 3) == 5\n",
                                       encoding="utf-8")
    (kok / ".git").mkdir()
    return kok


def tc(ad, **arg):
    return f"<tool_call>\n{json.dumps({'name': ad, 'arguments': arg})}\n</tool_call>"


def ayar(tmp_path, **kw):
    return Ayarlar(model="sahte", runs_dir=str(tmp_path / "runs")).guncelle(**kw)


SENARYO = [
    "Plan:\n1. dosyalara bak\n2. hatayı bul\n3. düzelt\n4. test et\n" + tc("list_files"),
    "<think>okuyayım</think>" + tc("read_file", path="hesap.py"),
    "Çıkarma yapılmış, toplama olmalı. " + tc("edit_file", path="hesap.py", old_text="return a - b", new_text="return a + b"),
    tc("run_tests"),
    tc("finish", summary="topla() düzeltildi, test geçiyor"),
]


def test_ajan_metin_protokolu_kopyada_calisir_ve_uygular(hesap, tmp_path):
    beyin = Beyin(agent=SENARYO)
    olaylar = []
    s = Ajan(ayar(tmp_path), ScriptedLLM(beyin), str(hesap), on_event=lambda t, v: olaylar.append(t)).calistir(
        "topla fonksiyonu yanlış, düzelt")
    assert s.bitti and s.ozet.startswith("topla() düzeltildi")
    assert [a.arac for a in s.adimlar] == ["list_files", "read_file", "edit_file", "run_tests", "finish"]
    assert "-    return a - b" in s.diff and "+    return a + b" in s.diff and s.degisenler == ["hesap.py"]
    assert "1 passed" in s.adimlar[3].gozlem
    assert (hesap / "hesap.py").read_text().count("a - b") == 1  # orijinal dokunulmadı
    assert uygula(s) == ["hesap.py"] and "a + b" in (hesap / "hesap.py").read_text()
    # <think> geçmişte tutulmaz
    gecmis = beyin.mesajlar["agent"][-1]
    assert not any("<think>" in (m.get("content") or "") for m in gecmis)
    assert {"ajan_basla", "ajan_arac", "ajan_gozlem", "ajan_bitti"} <= set(olaylar)


def test_ajan_native_tools(hesap, tmp_path):
    adimlar = [{"content": "okuyorum", "name": "read_file", "arguments": {"path": "hesap.py"}},
               {"name": "edit_file", "arguments": {"path": "hesap.py", "old_text": "a - b", "new_text": "a + b"}},
               {"name": "finish", "arguments": {"summary": "tamam"}}]
    s = SahteSunucu(Beyin(agent=adimlar))
    try:
        kayit = ModelKaydi(ad="n", model="m", base_url=s.url, native_tools=True)
        sonuc = Ajan(ayar(tmp_path), LLM(model="m", base_url=s.url), str(hesap), kayit).calistir("düzelt")
        assert sonuc.bitti and sonuc.degisenler == ["hesap.py"]
        assert "tools" in s.istekler[0] and any(m["role"] == "tool" for m in s.istekler[-1]["messages"])
    finally:
        s.kapat()


def test_ajan_korumalari(hesap, tmp_path):
    ayni = tc("read_file", path="hesap.py")
    beyin = Beyin(agent=["<tool_call>{bozuk json</tool_call>", ayni, ayni, ayni, "bitirdim sanırım", "hâlâ", "yok"])
    s = Ajan(ayar(tmp_path, ajan_max_adim=10), ScriptedLLM(beyin), str(hesap)).calistir("x")
    gozlemler = [a.gozlem for a in s.adimlar]
    assert "çözümlenemedi" in gozlemler[0]
    assert "3 kez üst üste" in gozlemler[3]
    assert not s.bitti and s.ozet  # araç çağırmadan durdu


def test_ajan_solve_function_araci(hesap, tmp_path):
    cozucu_beyni = Beyin(coder=[DOGRU])
    fab = lambda: KodX(Ayarlar(runs_dir=str(tmp_path / "r")).efor_uygula("hizli"), ScriptedLLM(cozucu_beyni))  # noqa: E731
    beyin = Beyin(agent=[tc("solve_function", task="ebob(a, b) yaz"), tc("finish", summary="ok")])
    s = Ajan(ayar(tmp_path), ScriptedLLM(beyin), str(hesap), cozucu_fabrika=fab).calistir("ebob ekle")
    assert "while b" in s.adimlar[0].gozlem and "Skor" in s.adimlar[0].gozlem


def test_baglam_sikistirma(hesap, tmp_path):
    (hesap / "buyuk.py").write_text("\n".join(f"x{i} = {i}  # " + "a" * 60 for i in range(300)), encoding="utf-8")
    oku = tc("read_file", path="buyuk.py")
    beyin = Beyin(agent=[oku, tc("read_file", path="buyuk.py", start_line=100), tc("grep", pattern="x5"),
                         tc("list_files"), tc("read_file", path="hesap.py"), tc("finish", summary="ok")])
    kayit = ModelKaydi(ad="k", max_context=4000)
    Ajan(ayar(tmp_path), ScriptedLLM(beyin), str(hesap), kayit).calistir("oku")
    son = beyin.mesajlar["agent"][-1]
    assert any("kısaltıldı" in (m.get("content") or "") for m in son)


def test_calisma_alani_guvenligi(hesap):
    alan = CalismaAlani(str(hesap))
    with pytest.raises(AracHatasi):
        alan.yol("../../etc/passwd")
    with pytest.raises(AracHatasi):
        alan.yol(".git/config", yazma=True)
    a = AracSeti(alan, Sandbox())
    assert a.calistir("read_file", {"path": "../disari.txt"}).startswith("HATA")
    assert a.calistir("yok_arac", {}).startswith("HATA: bilinmeyen")
    assert "İmza" in a.calistir("read_file", {"dosya": "x"})


def test_edit_file_eslesme_davranisi(hesap):
    a = AracSeti(CalismaAlani(str(hesap)), Sandbox())
    (hesap / "c.py").write_text("def f():\n    x = 1\n    x = 1\n    return x\n", encoding="utf-8")
    assert "2 kez" in a.calistir("edit_file", {"path": "c.py", "old_text": "x = 1", "new_text": "x = 2"})
    # Boşluk farkı tolere edilir, girinti korunur
    r = a.calistir("edit_file", {"path": "c.py", "old_text": "return   x", "new_text": "return x * 2"})
    assert "tolere" in r and "    return x * 2" in (hesap / "c.py").read_text()
    # Bulunamazsa en yakın aday gösterilir
    r = a.calistir("edit_file", {"path": "c.py", "old_text": "def f():\n    y = 1", "new_text": "z"})
    assert "bulunamadı" in r and "En yakın" in r
    assert "c.py:2" in a.calistir("grep", {"pattern": "x = 1"})
    assert "(4 satır)" in a.calistir("read_file", {"path": "c.py"})
