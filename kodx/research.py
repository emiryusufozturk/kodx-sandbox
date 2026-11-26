"""Araştırma döngüsü (agentic RAG).

Model kendi sorgularını üretir, bulguları okuyup not çıkarır, eksik gördüğünü
tekrar arar. Kodlayıcıya notlar ve en alakalı parçalar gider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .extract import extract_json
from .retriever import Bulunan, Retriever


@dataclass
class Arastirma:
    notes: list[str] = field(default_factory=list)
    bulunanlar: list[Bulunan] = field(default_factory=list)
    queries: list[list[str]] = field(default_factory=list)

    @property
    def snippets(self):
        return [b.parca for b in self.bulunanlar]

    def context(self, retriever: Retriever | None = None, maks_karakter: int = 9000) -> str:
        if not self.notes and not self.bulunanlar:
            return ""
        bolum = []
        if self.notes:
            bolum.append("RESEARCH NOTES:\n" + "\n".join(n for n in self.notes if n))
        kalan = maks_karakter - sum(map(len, bolum))
        if retriever is not None:
            bolum.append(retriever.paketle(self.bulunanlar, kalan))
        else:
            bolum.append("\n\n".join(f"--- {b.parca.baslik()} ---\n{b.parca.text}"
                                     for b in self.bulunanlar[:5])[:kalan])
        return "\n\n".join(b for b in bolum if b)[:maks_karakter]


def _metne(notlar) -> str:
    if isinstance(notlar, list):
        return "\n".join(f"- {n}" for n in notlar)
    return str(notlar or "").strip()


def research(gorev: str, llm, retriever: Retriever, prompts: dict[str, str],
             rounds: int = 2, k: int = 4,
             on_event: Callable[[str, dict], None] | None = None) -> Arastirma:
    olay = on_event or (lambda *_: None)
    sonuc = Arastirma()
    if not len(retriever.index):
        return sonuc

    sorgular = extract_json(llm.ask(prompts["research_queries"], f"TASK:\n{gorev}"), [])
    if not isinstance(sorgular, list) or not sorgular:
        sorgular = [gorev[:200]]
    sorgular = [str(s) for s in sorgular][:4]
    gorulen: set[str] = set()

    for tur in range(rounds):
        sonuc.queries.append(sorgular)
        yeni: list[Bulunan] = []
        for q in sorgular:
            for b in retriever.ara(q, k=k, genislet=False, rerank=False):
                if b.parca.id not in gorulen:
                    gorulen.add(b.parca.id)
                    yeni.append(b)
        # Turun bulgularını tek seferde görev metnine göre yeniden sırala
        if len(yeni) > 2:
            try:
                yeni = _yerel_rerank(retriever, gorev, yeni)
            except Exception:
                pass
        olay("arastirma_tur", {"tur": tur + 1, "sorgular": sorgular, "bulunan": len(yeni)})
        if not yeni:
            break
        sonuc.bulunanlar.extend(yeni)
        parca_metni = "\n\n".join(f"--- {b.parca.baslik()} ---\n{b.parca.text[:1500]}" for b in yeni[:8])
        onceki = "\n".join(sonuc.notes) or "(none yet)"
        cevap = extract_json(llm.ask(
            prompts["research_notes"],
            f"TASK:\n{gorev}\n\nPREVIOUS NOTES:\n{onceki}\n\nSNIPPETS:\n{parca_metni}"), {})
        if not isinstance(cevap, dict):
            break
        sonuc.notes.append(_metne(cevap.get("notes")))
        sonraki = cevap.get("queries") or []
        if cevap.get("done") or not sonraki:
            break
        sorgular = [str(s) for s in sonraki][:4]
    return sonuc


def _yerel_rerank(retriever: Retriever, gorev: str, bulunanlar: list[Bulunan]) -> list[Bulunan]:
    """Bulunanları retriever'ın rerank ayarıyla görev metnine göre sıralar."""
    if retriever.ayar.rerank == "yok":
        return bulunanlar
    id_to_i = {p.id: i for i, p in enumerate(retriever.index.parcalar)}
    havuz = [(id_to_i[b.parca.id], 1.0) for b in bulunanlar if b.parca.id in id_to_i]
    if len(havuz) != len(bulunanlar):
        return bulunanlar
    sirali = retriever.yeniden_sirala(gorev, havuz)
    harita = {id_to_i[b.parca.id]: b for b in bulunanlar}
    return [harita[i] for i, _ in sirali if i in harita]
