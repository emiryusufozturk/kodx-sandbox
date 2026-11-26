"""Web sunucusu, sadece stdlib.

Kod çalıştırdığı için sadece 127.0.0.1'e bağlanır, her istek token ister,
ajan ve RAG yalnızca --kok altında çalışır.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from .ajan import Ajan, uygula
from .config import EFOR, Ayarlar, ayar_semasi, ayarlari_kaydet, embedder_olustur, model_coz, yukle
from .cozucu import KodX, kaydet
from .llm import LLM, Iptal, LLMHatasi
from .prompts import PROMPTS, VARSAYILAN_OZEL_DOSYA, ozel_promptlar, prompt_kaydet
from .providers import ModelKayitlari, kayit_sozlukten, llm_olustur
from .rag import Index, load_or_build
from .retriever import Retriever
from .sandbox import docker_var

STATIK = Path(__file__).parent / "web" / "index.html"


class Is:
    def __init__(self, tur: str, baslik: str):
        self.id = uuid.uuid4().hex[:10]
        self.tur, self.baslik = tur, baslik
        self.durum = "calisiyor"
        self.olaylar: list[dict] = []
        self.sonuc: dict | None = None
        self.hata = ""
        self.iptal = threading.Event()
        self.kosul = threading.Condition()
        self.baslangic = time.time()
        self.nesne = None  # ör. AjanSonucu (uygula için)

    def ekle(self, tip: str, veri: dict):
        with self.kosul:
            self.olaylar.append({"n": len(self.olaylar), "tip": tip, "veri": _json_uyumlu(veri),
                                 "t": round(time.time() - self.baslangic, 2)})
            self.kosul.notify_all()

    def bitir(self, durum: str, sonuc: dict | None = None, hata: str = ""):
        with self.kosul:
            self.durum, self.sonuc, self.hata = durum, sonuc, hata
            self.kosul.notify_all()

    def ozet(self) -> dict:
        return {"id": self.id, "tur": self.tur, "baslik": self.baslik, "durum": self.durum,
                "olay": len(self.olaylar), "sure": round(time.time() - self.baslangic, 1), "hata": self.hata}


def _json_uyumlu(v):
    if isinstance(v, (set, frozenset)):
        return sorted(v)
    if isinstance(v, dict):
        return {str(k): _json_uyumlu(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_uyumlu(x) for x in v]
    return v


class Uygulama:
    def __init__(self, ayar_dosyasi: str = "kodx.json", token: str | None = None,
                 kok: str = ".", modeller_dosyasi: str | None = None):
        self.ayar_dosyasi = ayar_dosyasi
        self.token = token or secrets.token_urlsafe(18)
        self.kok = Path(kok).resolve()
        self.kayitlar = ModelKayitlari(modeller_dosyasi)
        self.modeller_dosyasi = modeller_dosyasi
        self.isler: dict[str, Is] = {}
        self._kilit = threading.Lock()

    # --- yardımcılar ----------------------------------------------------
    def yol(self, ham: str) -> Path:
        p = (self.kok / ham).resolve() if not os.path.isabs(ham) else Path(ham).resolve()
        if not p.is_relative_to(self.kok):
            raise PermissionError(f"İzin verilen kök dışında: {ham} (kök: {self.kok})")
        return p

    def ayar(self, govde: dict) -> Ayarlar:
        a = yukle(self.ayar_dosyasi)
        if govde.get("efor"):
            a.efor_uygula(govde["efor"])
        a.modeller_dosyasi = self.modeller_dosyasi
        a.guncelle(**(govde.get("ayarlar") or {}))
        if govde.get("model"):
            a.model = govde["model"]
        if not a.model:
            raise ValueError("Model seçilmedi")
        return a

    def prompt_dosyasi(self) -> str:
        a = yukle(self.ayar_dosyasi)
        return a.prompts_file or str(Path(self.ayar_dosyasi).resolve().parent / VARSAYILAN_OZEL_DOSYA)

    def prompt_degistir(self, anahtar: str, metin: str | None) -> dict:
        dosya = self.prompt_dosyasi()
        ozel = prompt_kaydet(dosya, anahtar, metin)
        if not yukle(self.ayar_dosyasi).prompts_file:
            ayarlari_kaydet(self.ayar_dosyasi, {"prompts_file": dosya})
        return ozel

    def is_baslat(self, tur: str, baslik: str, hedef) -> Is:
        is_ = Is(tur, baslik)
        with self._kilit:
            self.isler[is_.id] = is_
            # Eski bitmiş işleri temizle (bellek)
            if len(self.isler) > 50:
                for eski in sorted(self.isler.values(), key=lambda i: i.baslangic)[:10]:
                    if eski.durum != "calisiyor":
                        self.isler.pop(eski.id, None)

        def kos():
            try:
                sonuc = hedef(is_)
                is_.bitir("bitti", sonuc)
            except Iptal:
                is_.bitir("iptal", hata="Kullanıcı durdurdu")
            except LLMHatasi as e:
                is_.bitir("hata", hata=str(e))
            except Exception as e:
                is_.bitir("hata", hata=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
        threading.Thread(target=kos, daemon=True).start()
        return is_

    # --- işler ----------------------------------------------------------
    def coz(self, g: dict) -> Is:
        ayar = self.ayar(g)
        llm, kayit = model_coz(ayar, self.kayitlar)
        gorev = g["gorev"]

        def hedef(is_: Is):
            retriever = None
            if g.get("rag"):
                is_.ekle("bilgi", {"mesaj": "RAG indeksi yükleniyor…"})
                emb = embedder_olustur(ayar, kayit)
                idx = load_or_build(str(self.yol(g["rag"])), embedder=emb, embed_model=ayar.embed_model)
                retriever = Retriever(idx, llm, PROMPTS, emb, ayar.rag_ayar())
                is_.ekle("bilgi", {"mesaj": f"RAG: {len(idx)} parça"})
            c = KodX(ayar, llm, retriever, on_event=is_.ekle, dusunuyor=kayit.dusunuyor_mu(),
                     iptal=is_.iptal).coz(gorev, g.get("testler") or None)
            kaydet(c, ayar, gorev)
            return {"ozet": c.ozet(), "kod": c.kod, "testler": c.testler, "plan": c.plan,
                    "adaylar": [{"no": a.no, "sicaklik": a.sicaklik, "surumler": [
                        {"kaynak": s.kaynak, "skor": s.skor, "kok_neden": s.kok_neden, "kod": s.kod,
                         "geri_bildirim": s.sonuc.feedback(maks_karakter=3000)} for s in a.surumler]}
                        for a in c.adaylar]}
        return self.is_baslat("coz", gorev[:80], hedef)

    def ajan(self, g: dict) -> Is:
        ayar = self.ayar(g)
        llm, kayit = model_coz(ayar, self.kayitlar)
        klasor = self.yol(g["klasor"])

        def hedef(is_: Is):
            emb = embedder_olustur(ayar, kayit)
            fab = lambda: KodX(ayar.kopya(), model_coz(ayar, self.kayitlar)[0],  # noqa: E731
                               dusunuyor=kayit.dusunuyor_mu(), iptal=is_.iptal)
            a = Ajan(ayar, llm, str(klasor), kayit, on_event=is_.ekle, iptal=is_.iptal,
                     embedder=emb, cozucu_fabrika=fab)
            s = a.calistir(g["gorev"])
            is_.nesne = s
            return {"ozet": s.ozet, "bitti": s.bitti, "diff": s.diff, "degisenler": s.degisenler,
                    "alan": s.alan, "yerinde": s.yerinde, "adim": len(s.adimlar),
                    "sure": round(s.sure, 1), "kullanim": s.kullanim}
        return self.is_baslat("ajan", g["gorev"][:80], hedef)

    def indeksle(self, g: dict) -> Is:
        ayar = self.ayar({**g, "model": g.get("model") or "yok"})
        klasor = self.yol(g["klasor"])
        cikti = self.yol(g.get("cikti") or f"kodx_index_{klasor.name}.json")

        def hedef(is_: Is):
            llm, kayit = (model_coz(ayar, self.kayitlar) if g.get("model") else (None, None))
            emb = embedder_olustur(ayar, kayit) if g.get("embed") else None
            onceki = Index.load(str(cikti)) if cikti.is_file() else None
            idx = Index.build(str(klasor), embedder=emb, embed_model=ayar.embed_model,
                              baglam_llm=llm if g.get("baglam_llm") else None,
                              baglam_prompt=PROMPTS["rag_context"], onceki=onceki,
                              ilerleme=lambda a, i, n: is_.ekle("ilerleme", {"asama": a, "i": i, "n": n})
                              if i % 10 == 0 or i == n else None)
            idx.save(str(cikti))
            return {"parca": len(idx), "dosya": len(idx.imzalar), "cikti": str(cikti.relative_to(self.kok)),
                    "vektor": len(idx.vektorler)}
        return self.is_baslat("indeks", str(klasor.name), hedef)

    def ara(self, g: dict) -> dict:
        idx = load_or_build(str(self.yol(g["rag"])))
        llm = emb = None
        ayar = yukle(self.ayar_dosyasi)
        ayar.guncelle(**(g.get("ayarlar") or {}))
        if g.get("model"):
            ayar.model = g["model"]
            ayar.modeller_dosyasi = self.modeller_dosyasi
            llm, kayit = model_coz(ayar, self.kayitlar)
            emb = embedder_olustur(ayar, kayit)
        r = Retriever(idx, llm, PROMPTS, emb, ayar.rag_ayar())
        bulunan = r.ara(g["sorgu"], k=int(g.get("k") or ayar.rag_k))
        k = r.son_kayit
        return {"sonuclar": [{"baslik": b.parca.baslik(), "neden": b.neden, "skor": round(b.skor, 4),
                              "metin": b.parca.text[:3000], "baglam": b.parca.llm_baglam or b.parca.baglam}
                             for b in bulunan],
                "kayit": {"sorgular": k.sorgular, "havuz": k.havuz, "rerank": k.rerank, "graf": k.graf}}


# ======================================================================
def handler_sinifi(app: Uygulama):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"KODX/{__version__}"

        def log_message(self, *a):
            pass

        # --- yanıt yardımcıları ---
        def _yanit(self, kod: int, govde: bytes, tip: str = "application/json; charset=utf-8"):
            self.send_response(kod)
            self.send_header("Content-Type", tip)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(govde)

        def _json(self, veri, kod: int = 200):
            self._yanit(kod, json.dumps(_json_uyumlu(veri), ensure_ascii=False).encode())

        def _govde(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20_000_000:
                raise ValueError("İstek çok büyük")
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _yetkili(self, q: dict) -> bool:
            gelen = self.headers.get("X-KodX-Token") or (q.get("token") or [""])[0]
            return hmac.compare_digest(gelen.encode(), app.token.encode())

        # --- yönlendirme ---
        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self._yanit(200, STATIK.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self._yanit(204, b"", "image/x-icon")
            if not u.path.startswith("/api/"):
                return self._json({"hata": "yok"}, 404)
            if not self._yetkili(q):
                return self._json({"hata": "Yetkisiz: token gerekli"}, 401)
            try:
                return self._get(u.path, q)
            except Exception as e:
                return self._json({"hata": f"{type(e).__name__}: {e}"}, 400)

        def do_POST(self):
            self._yaz_istegi("POST")

        def do_DELETE(self):
            self._yaz_istegi("DELETE")

        def _yaz_istegi(self, method):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._yetkili(q):
                return self._json({"hata": "Yetkisiz: token gerekli"}, 401)
            try:
                g = self._govde() if method == "POST" else {}
                return self._post(u.path, g) if method == "POST" else self._delete(u.path)
            except PermissionError as e:
                return self._json({"hata": str(e)}, 403)
            except (KeyError, ValueError, FileNotFoundError, LLMHatasi) as e:
                return self._json({"hata": f"{type(e).__name__}: {e}"}, 400)
            except Exception as e:
                return self._json({"hata": f"{type(e).__name__}: {e}"}, 500)

        def _get(self, yol: str, q: dict):
            if yol == "/api/durum":
                a = yukle(app.ayar_dosyasi)
                return self._json({"surum": __version__, "efor": list(EFOR), "efor_detay": EFOR,
                                   "ayarlar": a.to_dict(),
                                   "docker": docker_var(), "kok": str(app.kok)})
            if yol == "/api/modeller":
                return self._json({"modeller": [k.guvenli_dict() for k in app.kayitlar.listele()]})
            if yol == "/api/ayarlar":
                return self._json({"sema": ayar_semasi(yukle(app.ayar_dosyasi)), "efor_detay": EFOR,
                                   "dosya": str(Path(app.ayar_dosyasi).resolve())})
            if yol == "/api/promptlar":
                return self._json({"varsayilan": PROMPTS, "ozel": ozel_promptlar(app.prompt_dosyasi()),
                                   "dosya": app.prompt_dosyasi()})
            if yol == "/api/isler":
                return self._json({"isler": [i.ozet() for i in sorted(
                    app.isler.values(), key=lambda i: -i.baslangic)]})
            if yol == "/api/dosyalar":
                hedef = app.yol((q.get("yol") or ["."])[0])
                ogeler = []
                if hedef.is_dir():
                    for p in sorted(hedef.iterdir())[:500]:
                        if p.name.startswith(".") or p.name == "__pycache__":
                            continue
                        ogeler.append({"ad": p.name, "klasor": p.is_dir(),
                                       "yol": str(p.relative_to(app.kok))})
                return self._json({"yol": str(hedef.relative_to(app.kok)) if hedef != app.kok else ".",
                                   "ogeler": ogeler})
            parcalar = yol.strip("/").split("/")
            if len(parcalar) >= 3 and parcalar[1] == "is":
                is_ = app.isler.get(parcalar[2])
                if is_ is None:
                    return self._json({"hata": "iş yok"}, 404)
                if len(parcalar) == 4 and parcalar[3] == "akis":
                    return self._akis(is_, int((q.get("from") or ["0"])[0]))
                return self._json({**is_.ozet(), "sonuc": is_.sonuc, "olaylar": is_.olaylar})
            return self._json({"hata": "yok"}, 404)

        def _post(self, yol: str, g: dict):
            if yol == "/api/modeller":
                k = kayit_sozlukten(g)
                app.kayitlar.ekle(k)
                return self._json({"ok": True, "model": k.guvenli_dict()})
            if yol == "/api/modeller/kesfet":
                llm = LLM(model="", base_url=g["base_url"], api_key=_anahtar(g.get("api_key")), timeout=15,
                          retries=0)
                return self._json({"modeller": llm.list_models()})
            if yol == "/api/modeller/dene":
                k = app.kayitlar.al(g["ad"])
                llm = llm_olustur(k)
                t0 = time.time()
                cevap = llm.chat([{"role": "user", "content": "Reply with exactly: OK"}], max_tokens=512)
                return self._json({"cevap": cevap[:500], "sure": round(time.time() - t0, 2)})
            if yol == "/api/ayarlar":
                a = ayarlari_kaydet(app.ayar_dosyasi, g.get("degerler") or {})
                return self._json({"ok": True, "sema": ayar_semasi(a)})
            if yol == "/api/promptlar":
                ozel = app.prompt_degistir(g["anahtar"], g.get("metin"))
                return self._json({"ok": True, "ozel": ozel})
            if yol == "/api/coz":
                return self._json({"is": app.coz(g).id})
            if yol == "/api/ajan":
                return self._json({"is": app.ajan(g).id})
            if yol == "/api/indeksle":
                return self._json({"is": app.indeksle(g).id})
            if yol == "/api/ara":
                return self._json(app.ara(g))
            parcalar = yol.strip("/").split("/")
            if len(parcalar) == 4 and parcalar[1] == "is":
                is_ = app.isler.get(parcalar[2])
                if is_ is None:
                    return self._json({"hata": "iş yok"}, 404)
                if parcalar[3] == "durdur":
                    is_.iptal.set()
                    return self._json({"ok": True})
                if parcalar[3] == "uygula" and is_.nesne is not None:
                    return self._json({"aktarilan": uygula(is_.nesne)})
            return self._json({"hata": "yok"}, 404)

        def _delete(self, yol: str):
            parcalar = yol.strip("/").split("/")
            if len(parcalar) == 3 and parcalar[1] == "modeller":
                app.kayitlar.sil(parcalar[2])
                return self._json({"ok": True})
            return self._json({"hata": "yok"}, 404)

        def _akis(self, is_: Is, bas: int):
            """Server-Sent Events: olayları canlı akıtır."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            i = bas
            try:
                while True:
                    with is_.kosul:
                        if i >= len(is_.olaylar) and is_.durum == "calisiyor":
                            is_.kosul.wait(timeout=15)
                        yeni = is_.olaylar[i:]
                        durum = is_.durum
                    for o in yeni:
                        self.wfile.write(f"data: {json.dumps(o, ensure_ascii=False)}\n\n".encode())
                    i += len(yeni)
                    if not yeni:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    if durum != "calisiyor" and i >= len(is_.olaylar):
                        son = {"tip": "_son", "veri": {"durum": durum, "hata": is_.hata}}
                        self.wfile.write(f"data: {json.dumps(son, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                        return
            except (BrokenPipeError, ConnectionResetError):
                return
    return H


def _anahtar(k: str | None) -> str:
    if k and k.startswith("env:"):
        return os.environ.get(k[4:], "")
    return k or "kodx"


def sunucu_olustur(app: Uygulama, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    s = ThreadingHTTPServer((host, port), handler_sinifi(app))
    s.daemon_threads = True
    return s


def calistir(host: str = "127.0.0.1", port: int = 8765, **kw):
    app = Uygulama(**kw)
    s = sunucu_olustur(app, host, port)
    gercek_port = s.server_address[1]
    print(f"KOD-X web v{__version__} hazır")
    print(f"  Adres : http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{gercek_port}/#token={app.token}")
    print(f"  Token : {app.token}")
    print(f"  Kök   : {app.kok}  (ajan/RAG sadece bunun altında çalışır)")
    if host not in ("127.0.0.1", "localhost"):
        print("  ⚠️  Dış arayüze açık. Token'ı paylaşma; bu sunucu kod çalıştırır.")
    print("  Colab : from google.colab import output; "
          f"output.serve_kernel_port_as_window({gercek_port}, path='/#token={app.token}')")
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()
