"""Web API: token, model kayıtları, çöz/ajan/indeks/ara/kıyas işleri, SSE akışı, kök koruması."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from kodx.web import Uygulama, sunucu_olustur
from sahte import BUGLI, DUZELTME, KULLANICI_TESTLERI, Beyin, SahteSunucu


@pytest.fixture
def ortam(tmp_path, proje, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_sunucu = SahteSunucu(Beyin(coder=[BUGLI], debugger=[DUZELTME], agent=[
        '<tool_call>{"name": "read_file", "arguments": {"path": "README.md"}}</tool_call>',
        '<tool_call>{"name": "write_file", "arguments": {"path": "YENI.md", "content": "merhaba\\n"}}</tool_call>',
        '<tool_call>{"name": "finish", "arguments": {"summary": "eklendi"}}</tool_call>']))
    app = Uygulama(ayar_dosyasi=str(tmp_path / "yok.json"), token="gizli-token", kok=str(tmp_path),
                   modeller_dosyasi=str(tmp_path / "m.json"))
    srv = sunucu_olustur(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    taban = f"http://127.0.0.1:{srv.server_address[1]}"
    yield taban, model_sunucu, tmp_path
    srv.shutdown()
    model_sunucu.kapat()


def istek(taban, yol, govde=None, method=None, token="gizli-token"):
    r = urllib.request.Request(taban + yol, data=json.dumps(govde).encode() if govde is not None else None,
                               method=method or ("POST" if govde is not None else "GET"),
                               headers={"Content-Type": "application/json", "X-KodX-Token": token})
    try:
        with urllib.request.urlopen(r, timeout=30) as y:
            return y.status, json.loads(y.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def akisi_bekle(taban, is_id, sure=60):
    """SSE akışını okuyup _son olayına kadar bekler."""
    r = urllib.request.Request(f"{taban}/api/is/{is_id}/akis?token=gizli-token&from=0")
    olaylar = []
    with urllib.request.urlopen(r, timeout=sure) as y:
        for satir in y:
            satir = satir.decode().strip()
            if satir.startswith("data: "):
                o = json.loads(satir[6:])
                olaylar.append(o)
                if o["tip"] == "_son":
                    break
    return olaylar


def test_token_ve_statik(ortam):
    taban, _, _ = ortam
    with urllib.request.urlopen(taban + "/") as y:
        assert b"KOD-X" in y.read()
    assert istek(taban, "/api/durum", token="yanlis")[0] == 401
    kod, d = istek(taban, "/api/durum")
    assert kod == 200 and "maksimum" in d["efor"] and "efor_detay" in d


def test_model_kaydi_kesfet_dene(ortam):
    taban, ms, _ = ortam
    assert istek(taban, "/api/modeller/kesfet", {"base_url": ms.url})[1]["modeller"] == ["deepseek-sahte:6.7b", "qwen-sahte:7b"]
    kod, _ = istek(taban, "/api/modeller", {"ad": "sahte", "model": "qwen-sahte:7b", "base_url": ms.url,
                                            "api_key": "sahte-anahtar-1"})
    assert kod == 200
    liste = istek(taban, "/api/modeller")[1]["modeller"]
    assert liste[0]["ad"] == "sahte" and liste[0]["api_key"] == "***"
    assert istek(taban, "/api/modeller", {"ad": "x", "bilinmeyen_alan": 1})[0] == 400
    assert "sure" in istek(taban, "/api/modeller/dene", {"ad": "sahte"})[1]
    assert istek(taban, "/api/modeller/sahte", method="DELETE")[0] == 200


def test_coz_isi_sse_ile(ortam):
    taban, ms, _ = ortam
    istek(taban, "/api/modeller", {"ad": "sahte", "model": "qwen-sahte:7b", "base_url": ms.url})
    kod, j = istek(taban, "/api/coz", {"gorev": "ebob(a, b) yaz", "testler": KULLANICI_TESTLERI,
                                       "model": "sahte", "efor": "hizli"})
    assert kod == 200
    olaylar = akisi_bekle(taban, j["is"])
    tipler = [o["tip"] for o in olaylar]
    assert "calistirma" in tipler and "debug" in tipler and tipler[-1] == "_son"
    assert olaylar[-1]["veri"]["durum"] == "bitti"
    d = istek(taban, f"/api/is/{j['is']}")[1]
    assert d["sonuc"]["ozet"]["skor"] == 1.0 and "while b" in d["sonuc"]["kod"]
    assert d["sonuc"]["adaylar"][0]["surumler"][0]["geri_bildirim"]


def test_ajan_isi_ve_uygula(ortam):
    taban, ms, kok = ortam
    istek(taban, "/api/modeller", {"ad": "sahte", "model": "m", "base_url": ms.url})
    j = istek(taban, "/api/ajan", {"gorev": "YENI.md ekle", "klasor": "proje", "model": "sahte"})[1]
    akisi_bekle(taban, j["is"])
    d = istek(taban, f"/api/is/{j['is']}")[1]
    assert d["durum"] == "bitti" and d["sonuc"]["degisenler"] == ["YENI.md"]
    assert not (kok / "proje" / "YENI.md").exists()
    assert istek(taban, f"/api/is/{j['is']}/uygula", {})[1]["aktarilan"] == ["YENI.md"]
    assert (kok / "proje" / "YENI.md").read_text() == "merhaba\n"


def test_kok_disina_cikilamaz(ortam):
    taban, ms, _ = ortam
    istek(taban, "/api/modeller", {"ad": "sahte", "model": "m", "base_url": ms.url})
    kod, j = istek(taban, "/api/ajan", {"gorev": "x", "klasor": "../../etc", "model": "sahte"})
    assert kod == 403 and "kök dışında" in j["hata"]
    assert istek(taban, "/api/dosyalar?yol=/etc")[0] == 400 or istek(taban, "/api/dosyalar?yol=/etc")[0] == 403


def test_indeksle_ve_ara(ortam):
    taban, _, kok = ortam
    j = istek(taban, "/api/indeksle", {"klasor": "proje"})[1]
    akisi_bekle(taban, j["is"])
    d = istek(taban, f"/api/is/{j['is']}")[1]
    assert d["durum"] == "bitti" and d["sonuc"]["parca"] > 3
    s = istek(taban, "/api/ara", {"rag": d["sonuc"]["cikti"], "sorgu": "HttpClient get",
                                  "ayarlar": {"rag_multi_query": False, "rag_hyde": False, "rag_rerank": "yok"}})[1]
    assert "HttpClient" in s["sonuclar"][0]["baslik"]
    assert any(x["neden"].startswith("graf") for x in s["sonuclar"])


def test_durdur(ortam):
    taban, ms, _ = ortam
    istek(taban, "/api/modeller", {"ad": "sahte", "model": "m", "base_url": ms.url})
    j = istek(taban, "/api/coz", {"gorev": "ebob yaz", "model": "sahte", "efor": "maksimum"})[1]
    istek(taban, f"/api/is/{j['is']}/durdur", {})
    olaylar = akisi_bekle(taban, j["is"])
    assert olaylar[-1]["veri"]["durum"] in ("iptal", "bitti")


def test_ayarlar_oku_yaz(ortam):
    taban, _, kok = ortam
    d = istek(taban, "/api/ayarlar")[1]
    alanlar = {a["ad"]: a for a in d["sema"]}
    assert alanlar["rag_rerank"]["secenekler"] == ["yok", "llm", "endpoint"] and alanlar["plan"]["tip"] == "bool"
    assert "api_key" not in alanlar
    kod, d = istek(taban, "/api/ayarlar", {"degerler": {"n_candidates": "5", "plan": False,
                                                       "temperatures": "0.1, 0.4", "embed_model": ""}})
    assert kod == 200
    alanlar = {a["ad"]: a["deger"] for a in d["sema"]}
    assert alanlar["n_candidates"] == 5 and alanlar["plan"] is False and alanlar["temperatures"] == [0.1, 0.4]
    assert json.loads((kok / "yok.json").read_text())["n_candidates"] == 5
    assert istek(taban, "/api/ayarlar", {"degerler": {"rag_rerank": "uydurma"}})[0] == 400
    assert istek(taban, "/api/ayarlar", {"degerler": {"api_key": "x"}})[0] == 400
    assert istek(taban, "/api/ayarlar", {"degerler": {"modules": "sozdizimi, yok_boyle"}})[0] == 400


def test_prompt_duzenleme_cozucuye_ulasir(ortam):
    taban, ms, kok = ortam
    istek(taban, "/api/modeller", {"ad": "sahte", "model": "m", "base_url": ms.url})
    d = istek(taban, "/api/promptlar")[1]
    assert "coder" in d["varsayilan"] and d["ozel"] == {}
    yeni = d["varsayilan"]["planner"] + "\nALWAYS MENTION KODX."
    assert istek(taban, "/api/promptlar", {"anahtar": "planner", "metin": yeni})[1]["ozel"] == {"planner": yeni}
    assert istek(taban, "/api/promptlar", {"anahtar": "agent", "metin": "yer tutucu yok"})[0] == 400
    j = istek(taban, "/api/coz", {"gorev": "ebob yaz", "testler": KULLANICI_TESTLERI, "model": "sahte"})[1]
    akisi_bekle(taban, j["is"])
    gonderilen = [m["messages"][0]["content"] for m in ms.istekler if m.get("messages")]
    assert any("ALWAYS MENTION KODX." in g for g in gonderilen)
    # Varsayılana dön
    assert istek(taban, "/api/promptlar", {"anahtar": "planner", "metin": None})[1]["ozel"] == {}
