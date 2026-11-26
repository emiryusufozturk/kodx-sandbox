"""Getirme hattı: sorgu genişletme, BM25/dense, RRF, rerank, MMR, graf genişletme, paketleme.

Her adım RAGAyar'dan ayrı açılıp kapanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .extract import extract_json
from .rag import Embedder, Index, Parca, kosinus, rrf, tokenize


@dataclass
class RAGAyar:
    k: int = 6                  # sonuç sayısı (graf eklemeleri hariç)
    havuz: int = 30             # rerank'e giren aday sayısı
    multi_query: bool = True
    hyde: bool = True
    hibrit: bool = True         # embedding varsa dense de kullan
    rerank: str = "llm"         # yok | llm | endpoint
    rerank_model: str | None = None
    rerank_ilk: int = 20        # LLM rerank'e gösterilecek aday sayısı
    graf: bool = True
    graf_maks: int = 3
    mmr: float = 0.75           # 1.0 = sadece alaka, düşük = daha çeşitli
    butce: int = 9000           # karakter

    @classmethod
    def kapali(cls, **kw) -> "RAGAyar":
        """Sadece BM25: LLM çağrısı yok (taban çizgisi)."""
        ayar = dict(multi_query=False, hyde=False, rerank="yok", graf=False, mmr=1.0)
        ayar.update(kw)
        return cls(**ayar)


@dataclass
class Bulunan:
    parca: Parca
    skor: float
    neden: str = ""


@dataclass
class GetirmeKaydi:
    sorgular: list[tuple[str, str]] = field(default_factory=list)
    havuz: int = 0
    rerank: str = ""
    graf: list[str] = field(default_factory=list)


class Retriever:
    def __init__(self, index: Index, llm=None, prompts: dict | None = None,
                 embedder: Embedder | None = None, ayar: RAGAyar | None = None):
        self.index = index
        self.llm = llm
        self.prompts = prompts or {}
        self.embedder = embedder if (embedder and index.vektorler) else None
        self.ayar = ayar or RAGAyar()
        self.son_kayit = GetirmeKaydi()

    # ------------------------------------------------------------------
    def sorgulari_genislet(self, sorgu: str) -> list[tuple[str, str]]:
        qs = [("asil", sorgu)]
        if self.llm is None:
            return qs
        if self.ayar.multi_query and "rag_multi_query" in self.prompts:
            try:
                ek = extract_json(self.llm.ask(self.prompts["rag_multi_query"], sorgu,
                                               temperature=0.3, max_tokens=300), [])
                qs += [("coklu", str(q)) for q in (ek if isinstance(ek, list) else [])[:3] if str(q).strip()]
            except Exception:
                pass
        if self.ayar.hyde and "rag_hyde" in self.prompts:
            try:
                h = self.llm.ask(self.prompts["rag_hyde"], sorgu, temperature=0.3, max_tokens=400)
                if h.strip():
                    qs.append(("hyde", h.strip()[:1500]))
            except Exception:
                pass
        return qs

    def _aday_havuzu(self, sorgular: list[tuple[str, str]]) -> list[tuple[int, float]]:
        listeler = [[i for _, i in self.index.bm25(q)] for _, q in sorgular]
        if self.ayar.hibrit and self.embedder is not None:
            vekler = self.embedder([q for _, q in sorgular])
            listeler += [[i for _, i in self.index.dense(v)] for v in vekler]
        return rrf(listeler)[: self.ayar.havuz]

    # ------------------------------------------------------------------
    def ara(self, sorgu: str, k: int | None = None, genislet: bool = True,
            rerank: bool = True) -> list[Bulunan]:
        k = k or self.ayar.k
        kayit = GetirmeKaydi()
        if not len(self.index):
            self.son_kayit = kayit
            return []
        sorgular = self.sorgulari_genislet(sorgu) if genislet else [("asil", sorgu)]
        kayit.sorgular = sorgular
        havuz = self._aday_havuzu(sorgular)
        kayit.havuz = len(havuz)
        if rerank:
            havuz = self.yeniden_sirala(sorgu, havuz, kayit)
        secilen = self._mmr(havuz, k)
        if self.ayar.graf:
            secilen += self._graf(secilen, kayit)
        self.son_kayit = kayit
        return self._birlestir(secilen)

    def yeniden_sirala(self, sorgu: str, havuz: list[tuple[int, float]],
                       kayit: GetirmeKaydi | None = None) -> list[tuple[int, float]]:
        mod = self.ayar.rerank
        if mod == "yok" or len(havuz) < 2:
            return havuz
        try:
            if mod == "endpoint" and self.llm is not None and self.ayar.rerank_model:
                belgeler = [self.index.parcalar[i].arama_metni()[:2000] for i, _ in havuz]
                skor = self.llm.rerank(sorgu, belgeler, self.ayar.rerank_model)
                if kayit:
                    kayit.rerank = "endpoint"
                return sorted(((i, s) for (i, _), s in zip(havuz, skor)), key=lambda x: -x[1])
            if mod == "llm" and self.llm is not None and "rag_rerank" in self.prompts:
                ust = havuz[: self.ayar.rerank_ilk]
                metin = "\n\n".join(
                    f"[{n}] {self.index.parcalar[i].baslik()}\n{self.index.parcalar[i].text[:600]}"
                    for n, (i, _) in enumerate(ust))
                sira = extract_json(self.llm.ask(
                    self.prompts["rag_rerank"], f"SEARCH REQUEST:\n{sorgu}\n\nSNIPPETS:\n{metin}",
                    temperature=0.0, max_tokens=300), [])
                if not isinstance(sira, list):
                    return havuz
                gorulen, yeni = set(), []
                for n in sira:
                    if isinstance(n, int) and 0 <= n < len(ust) and n not in gorulen:
                        gorulen.add(n)
                        yeni.append(ust[n][0])
                if not yeni:
                    return havuz
                # Modelin eledikleri sona (atılmaz: model yanılmış olabilir)
                kalan = [i for n, (i, _) in enumerate(ust) if n not in gorulen] + [i for i, _ in havuz[len(ust):]]
                if kayit:
                    kayit.rerank = f"llm ({len(yeni)}/{len(ust)} seçti)"
                tum = yeni + kalan
                return [(i, 1.0 / (r + 1)) for r, i in enumerate(tum)]
        except Exception:
            return havuz
        return havuz

    # ------------------------------------------------------------------
    def _benzerlik(self, i: int, j: int, tok: dict[int, set]) -> float:
        vi, vj = self.index.vektor(i), self.index.vektor(j)
        if vi is not None and vj is not None:
            return kosinus(vi, vj)
        a, b = tok[i], tok[j]
        return len(a & b) / (len(a | b) or 1)

    def _mmr(self, havuz: list[tuple[int, float]], k: int) -> list[Bulunan]:
        if not havuz:
            return []
        lam = self.ayar.mmr
        alaka = {i: 1.0 - r / len(havuz) for r, (i, _) in enumerate(havuz)}  # sıra tabanlı
        if lam >= 1.0:
            return [Bulunan(self.index.parcalar[i], alaka[i], "alaka") for i, _ in havuz[:k]]
        tok = {i: set(tokenize(self.index.parcalar[i].text)) for i, _ in havuz}
        secilen: list[int] = []
        adaylar = [i for i, _ in havuz]
        while adaylar and len(secilen) < k:
            en, en_skor = None, -1e9
            for i in adaylar:
                ceza = max((self._benzerlik(i, j, tok) for j in secilen), default=0.0)
                s = lam * alaka[i] - (1 - lam) * ceza
                if s > en_skor:
                    en, en_skor = i, s
            secilen.append(en)
            adaylar.remove(en)
        return [Bulunan(self.index.parcalar[i], alaka[i], "alaka+mmr") for i in secilen]

    def _graf(self, secilen: list[Bulunan], kayit: GetirmeKaydi) -> list[Bulunan]:
        var = {b.parca.id for b in secilen}
        ekler: list[Bulunan] = []
        for b in secilen[:3]:
            for ad in b.parca.cagrilar:
                for i in self.index.tanimlar(ad):
                    p = self.index.parcalar[i]
                    if p.id in var or len(ekler) >= self.ayar.graf_maks:
                        continue
                    var.add(p.id)
                    neden = f"graf: {b.parca.sembol or b.parca.path} → {ad}"
                    ekler.append(Bulunan(p, 0.0, neden))
                    kayit.graf.append(neden)
        return ekler

    def _birlestir(self, bulunanlar: list[Bulunan]) -> list[Bulunan]:
        """Aynı dosyada çakışan/bitişik parçaları birleştirir (sıra korunur)."""
        sonuc: list[Bulunan] = []
        for b in bulunanlar:
            kardes = next((s for s in sonuc if s.parca.path == b.parca.path
                           and b.parca.start <= s.parca.end + 1 and s.parca.start <= b.parca.end + 1), None)
            if kardes is None:
                sonuc.append(b)
                continue
            p, q = kardes.parca, b.parca
            if q.start >= p.start and q.end <= p.end:
                continue  # zaten içinde
            ust, alt = (p, q) if p.start <= q.start else (q, p)
            ust_satir = ust.text.splitlines()
            alt_satir = alt.text.splitlines()
            ortak = max(0, ust.end - alt.start + 1)
            metin = "\n".join(ust_satir + alt_satir[ortak:])
            kardes.parca = Parca(p.path, ust.start, max(p.end, q.end), metin, p.tur,
                                 p.sembol or q.sembol, p.imza, p.baglam, p.llm_baglam,
                                 sorted(set(p.cagrilar) | set(q.cagrilar)))
        return sonuc

    # ------------------------------------------------------------------
    def paketle(self, bulunanlar: list[Bulunan], butce: int | None = None) -> str:
        butce = butce or self.ayar.butce
        parcalar, toplam = [], 0
        for b in bulunanlar:
            bas = f"--- {b.parca.baslik()}" + (f"  [{b.neden}]" if b.neden.startswith("graf") else "") + " ---"
            govde = b.parca.text
            kalan = butce - toplam - len(bas) - 2
            if kalan < 200:
                break
            if len(govde) > kalan:
                govde = govde[:kalan] + "\n... [kısaltıldı]"
            parcalar.append(f"{bas}\n{govde}")
            toplam += len(bas) + len(govde) + 2
        return "\n\n".join(parcalar)


# ----------------------------------------------------------------------
# Değerlendirme (araştırma için): recall@k ve MRR
# ----------------------------------------------------------------------
def _eslesir(p: Parca, hedef: str) -> bool:
    if "::" in hedef:
        yol, sembol = hedef.split("::", 1)
        return p.path == yol and (p.sembol == sembol or p.sembol.endswith("." + sembol))
    return p.path == hedef


def degerlendir(retriever: Retriever, sorular: list[dict], k: int = 5) -> dict:
    """sorular: [{"soru": "...", "beklenen": ["yol.py", "yol.py::fonk"]}]"""
    isabet, rr, detay = 0, 0.0, []
    for s in sorular:
        bulunan = retriever.ara(s["soru"], k=k)
        sira = next((n for n, b in enumerate(bulunan[:k])
                     if any(_eslesir(b.parca, h) for h in s["beklenen"])), None)
        if sira is not None:
            isabet += 1
            rr += 1.0 / (sira + 1)
        detay.append({"soru": s["soru"], "sira": sira,
                      "ilk": [b.parca.baslik() for b in bulunan[:3]]})
    n = len(sorular) or 1
    return {"recall@k": isabet / n, "mrr": rr / n, "k": k, "detay": detay}
