"""Proje üzerinde çok adımlı çalışan ajan.

Akış: plan, keşif, düzenleme, test, düzeltme, finish. Araç çağrıları ya native
`tools` ile ya da `<tool_call>{...}</tool_call>` metniyle gelir. Proje bir kopyada
düzenlenir, en sonda diff çıkar.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .araclar import AracSeti, CalismaAlani, arac_cagrisi_ozeti
from .config import Ayarlar
from .extract import _json_onar, extract_tool_calls
from .llm import LLM, Iptal, strip_think
from .prompts import load_prompts
from .providers import ModelKaydi
from .rag import Index
from .retriever import Retriever
from .sandbox import PROJE_YOKSAY, Sandbox

Olay = Callable[[str, dict], None]


@dataclass
class AjanAdimi:
    no: int
    dusunce: str
    arac: str
    arguman: dict
    gozlem: str


@dataclass
class AjanSonucu:
    ozet: str
    bitti: bool
    adimlar: list[AjanAdimi]
    diff: str
    degisenler: list[str]
    alan: str
    kaynak: str
    yerinde: bool
    sure: float
    kullanim: dict = field(default_factory=dict)


class Ajan:
    def __init__(self, ayar: Ayarlar, llm: LLM, kaynak_klasor: str, kayit: ModelKaydi | None = None,
                 on_event: Olay | None = None, iptal: threading.Event | None = None,
                 embedder=None, cozucu_fabrika: Callable[[], object] | None = None):
        self.ayar = ayar
        self.llm = llm
        self.kayit = kayit
        self.olay = on_event or (lambda *_: None)
        self.iptal = iptal or threading.Event()
        self.llm.iptal = self.iptal
        self.prompts = load_prompts(ayar.prompts_file)
        self.kaynak = str(Path(kaynak_klasor).resolve())
        if not Path(self.kaynak).is_dir():
            raise ValueError(f"Klasör yok: {kaynak_klasor}")
        if ayar.ajan_yerinde:
            alan_yolu = self.kaynak
        else:
            alan_yolu = str(Path(ayar.runs_dir).resolve() / f"ajan-{time.strftime('%Y%m%d-%H%M%S')}" / "alan")
            shutil.copytree(self.kaynak, alan_yolu, ignore=PROJE_YOKSAY)
        self.alan = CalismaAlani(alan_yolu)
        self.sandbox = Sandbox(backend=ayar.sandbox_backend, test_timeout=ayar.test_timeout,
                               total_timeout=max(ayar.total_timeout, 120), memory_mb=max(ayar.memory_mb, 1024))
        self.native = bool(kayit and kayit.native_tools)
        self.max_context = kayit.max_context if kayit else 16384

        def retriever_fabrika(onceki):
            onceki_idx = onceki.index if onceki is not None else None
            idx = Index.build(str(self.alan.kok), embedder=embedder, embed_model=ayar.embed_model,
                              onceki=onceki_idx)
            # Ajan içinde RAG ucuz olsun: sorgu genişletme kapalı, rerank ayara göre
            r_ayar = ayar.rag_ayar()
            r_ayar.multi_query = False
            r_ayar.hyde = False
            return Retriever(idx, llm, self.prompts, embedder, r_ayar)

        cozucu = None
        if cozucu_fabrika is not None:
            def cozucu(gorev, testler):
                c = cozucu_fabrika().coz(gorev, testler)
                return (f"Skor {c.gecen}/{c.toplam} (testler: {c.test_kaynagi}).\n"
                        f"```python\n{c.kod}\n```")
        self.araclar = AracSeti(self.alan, self.sandbox, retriever_fabrika, cozucu)

    # ------------------------------------------------------------------
    def _sistem(self) -> str:
        if self.native:
            protokol = "\nUse the provided tools. Call finish when done."
        else:
            liste = "\n".join(a.metin_imza() for a in self.araclar.araclar.values())
            protokol = self.prompts["agent_text_protocol"].replace("{tool_list}", liste)
        return self.prompts["agent"].replace("{tool_protocol}", protokol)

    def _bagami_sikistir(self, mesajlar: list[dict]):
        def boyut():
            return len(json.dumps(mesajlar, ensure_ascii=False)) / 3.5
        sinir = self.max_context * 0.70
        if boyut() < sinir:
            return
        for m in mesajlar[2:-6]:  # sistem + görev ve son 6 mesaj korunur
            if boyut() < sinir * 0.8:
                break
            icerik = m.get("content") or ""
            if m["role"] in ("tool", "user") and len(icerik) > 400 and not m.get("_kisa"):
                ilk = icerik.strip().splitlines()[0][:150] if icerik.strip() else ""
                m["content"] = f"[eski araç çıktısı kısaltıldı: {ilk} …]"
                m["_kisa"] = True
            elif m["role"] == "assistant" and len(icerik) > 1500 and not m.get("_kisa"):
                m["content"] = icerik[:300] + " …[kısaltıldı]… " + icerik[-700:]
                m["_kisa"] = True

    @staticmethod
    def _temiz(mesajlar: list[dict]) -> list[dict]:
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in mesajlar]

    # ------------------------------------------------------------------
    def calistir(self, gorev: str) -> AjanSonucu:
        t0 = time.time()
        k0 = self.llm.kullanim()
        self.olay("ajan_basla", {"alan": str(self.alan.kok), "yerinde": self.ayar.ajan_yerinde,
                                 "protokol": "native" if self.native else "metin"})
        genel = self.araclar.list_files(".", 2)
        mesajlar: list[dict] = [
            {"role": "system", "content": self._sistem()},
            {"role": "user", "content": f"REQUEST:\n{gorev}\n\nWORKSPACE (top levels):\n{genel[:3000]}"},
        ]
        adimlar: list[AjanAdimi] = []
        son_cagrilar: list[str] = []
        ozet, bitti, durtme = "", False, 0
        semalar = [a.sema() for a in self.araclar.araclar.values()]

        for no in range(1, self.ayar.ajan_max_adim + 1):
            if self.iptal.is_set():
                raise Iptal()
            self._bagami_sikistir(mesajlar)
            if self.native:
                cevap = self.llm.complete(self._temiz(mesajlar), temperature=0.2, tools=semalar)
                metin = strip_think(cevap.content)
                cagrilar = []
                for tc in cevap.tool_calls:
                    fn = tc.get("function", {})
                    arg = fn.get("arguments") or "{}"
                    arg = _json_onar(arg) if isinstance(arg, str) else arg
                    cagrilar.append({"id": tc.get("id", f"c{no}"), "name": fn.get("name", ""),
                                     "arguments": arg if isinstance(arg, dict) else {}})
                mesajlar.append({"role": "assistant", "content": metin,
                                 **({"tool_calls": cevap.tool_calls} if cevap.tool_calls else {})})
            else:
                ham = self.llm.chat(self._temiz(mesajlar), temperature=0.2)
                cagrilar = extract_tool_calls(ham)[:1]   # metin protokolünde adım başına bir çağrı
                metin = strip_think(ham)
                mesajlar.append({"role": "assistant", "content": metin})

            dusunce = metin.split("<tool_call>")[0].strip()
            if dusunce:
                self.olay("ajan_dusunce", {"adim": no, "metin": dusunce[:2000]})

            if not cagrilar:
                durtme += 1
                if durtme > 2:
                    ozet = dusunce or "(model araç çağırmadan durdu)"
                    break
                mesajlar.append({"role": "user", "content":
                                 "No tool call found. Continue by calling a tool in the required format, "
                                 "or call finish if the task is complete and verified."})
                continue
            durtme = 0

            for c in cagrilar:
                ad, arg = c["name"], c.get("arguments", {})
                if ad == "__bozuk__":
                    gozlem = ("HATA: tool_call JSON'u çözümlenemedi. Geçerli JSON kullan; string içindeki "
                              f"satır sonlarını \\n olarak kaçır. Gelen: {c.get('raw', '')[:300]}")
                elif ad == "finish":
                    ozet = str(arg.get("summary", "")) or dusunce
                    bitti = True
                    gozlem = "OK"
                else:
                    imza = ad + json.dumps(arg, sort_keys=True, ensure_ascii=False)
                    son_cagrilar = (son_cagrilar + [imza])[-3:]
                    self.olay("ajan_arac", {"adim": no, "arac": ad, "ozet": arac_cagrisi_ozeti(ad, arg)})
                    gozlem = self.araclar.calistir(ad, arg)
                    if len(son_cagrilar) == 3 and len(set(son_cagrilar)) == 1:
                        gozlem += ("\n\nUYARI: Aynı çağrıyı 3 kez üst üste yaptın. Sonuç değişmeyecek; "
                                   "farklı bir yaklaşım dene.")
                    self.olay("ajan_gozlem", {"adim": no, "arac": ad, "metin": gozlem[:3000]})
                adimlar.append(AjanAdimi(no, dusunce[:1000], ad, arg, gozlem[:2000]))
                if bitti:
                    break
                if self.native:
                    mesajlar.append({"role": "tool", "tool_call_id": c["id"], "content": gozlem})
                else:
                    mesajlar.append({"role": "user",
                                     "content": f"<tool_response name=\"{ad}\">\n{gozlem}\n</tool_response>"})
            if bitti:
                break
        else:
            ozet = ozet or f"Adım sınırına ({self.ayar.ajan_max_adim}) ulaşıldı."

        k1 = self.llm.kullanim()
        sonuc = AjanSonucu(
            ozet=ozet, bitti=bitti, adimlar=adimlar, diff=self.alan.diff(),
            degisenler=self.alan.degisenler(), alan=str(self.alan.kok), kaynak=self.kaynak,
            yerinde=self.ayar.ajan_yerinde, sure=time.time() - t0,
            kullanim={k: k1[k] - k0[k] for k in k1})
        self.olay("ajan_bitti", {"ozet": ozet, "bitti": bitti, "diff": sonuc.diff,
                                 "degisenler": sonuc.degisenler, "alan": sonuc.alan,
                                 "adim": len(adimlar), "sure_sn": round(sonuc.sure, 1), **sonuc.kullanim})
        return sonuc


def uygula(sonuc: AjanSonucu) -> list[str]:
    """Kopyada yapılan değişiklikleri orijinal projeye aktarır."""
    if sonuc.yerinde:
        return sonuc.degisenler
    aktarilan = []
    for yol in sonuc.degisenler:
        kaynak_dosya = Path(sonuc.alan) / yol
        hedef = Path(sonuc.kaynak) / yol
        hedef_r = hedef.resolve()
        if not hedef_r.is_relative_to(Path(sonuc.kaynak).resolve()):
            continue
        if kaynak_dosya.exists():
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kaynak_dosya, hedef)
            aktarilan.append(yol)
    return aktarilan
