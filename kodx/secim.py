"""Davranışsal seçim (S* tarzı).

Model adayları birbirinden ayıracak girdiler yazar, adaylar bu girdilerle gerçekten
çalıştırılır, aynı çıktıyı verenler aynı kümeye girer. Karar: en ağır küme (çoğunluk),
hakem model ya da ikisi birden.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from .extract import extract_code, extract_json, top_level_functions

HARFLER = "ABCDEFGHIJ"


@dataclass
class SecimSonucu:
    secilen: int                         # aday indeksi (girdi listesinde)
    yontem: str                          # uzlasi | cogunluk | hakem | yok
    kumeler: list[list[int]] = field(default_factory=list)
    girdiler: list[str] = field(default_factory=list)
    gerekce: str = ""


def hedef_fonksiyon(gorev: str, kodlar: list[str]) -> str | None:
    """Kümelemede çağrılacak fonksiyon: görevde tanımlı olup bütün adaylarda bulunan son
    fonksiyon (yardımcılar önce tanımlanır). Görevde def yoksa adı geçen ortak fonksiyon."""
    adlar = [top_level_functions(k) for k in kodlar]
    if not adlar or not all(adlar):
        return None
    ortak = set(adlar[0]).intersection(*map(set, adlar[1:]))
    if not ortak:
        return None
    for ad in reversed(re.findall(r"\bdef\s+([A-Za-z_]\w*)\s*\(", gorev)):
        if ad in ortak:
            return ad
    gorevde = [a for a in ortak if re.search(rf"\b{re.escape(a)}\b", gorev)]
    if gorevde:
        return sorted(gorevde, key=lambda a: (len(a), a), reverse=True)[0]
    return next(a for a in adlar[0] if a in ortak)


def _harf(cevap: str, karar) -> str:
    """Hakem cevabından kazanan harf; JSON bozuksa düz metinden yakalar."""
    if isinstance(karar, dict) and karar.get("winner"):
        return str(karar["winner"]).strip().upper()[:1]
    m = re.search(r'"?winner"?\s*[:=]\s*"?\s*(?:group\s+)?([A-J])\b', cevap, re.I)
    return m.group(1).upper() if m else "A"


def davranissal_secim(gorev: str, kodlar: list[str], llm, prompts: dict, sandbox,
                      mod: str = "karma", on_event=None, agirliklar: list[float] | None = None,
                      kod_hazirla=None) -> SecimSonucu | None:
    """kodlar: modelin ham kodları (modele bunlar gösterilir). kod_hazirla: sandbox'ta çalışacak
    hale getirir (ör. görevin importları/yardımcıları başa eklenir). agirliklar: her kodun oyu."""
    olay = on_event or (lambda *_: None)
    if len(kodlar) < 2:
        return None
    hazir = kodlar
    if kod_hazirla is not None:
        try:
            hazir = [kod_hazirla(k) for k in kodlar]
        except Exception:
            hazir = kodlar
    agirlik = list(agirliklar) if agirliklar and len(agirliklar) == len(kodlar) else [1.0] * len(kodlar)
    fonk = hedef_fonksiyon(gorev, hazir)
    if not fonk:
        return None

    gosterim = "\n\n".join(f"### Candidate {HARFLER[i]}\n```python\n{k[:2500]}\n```"
                           for i, k in enumerate(kodlar[:len(HARFLER)]))
    girdi_kodu = extract_code(llm.ask(
        prompts["distinguish_inputs"],
        f"TASK:\n{gorev}\n\nFUNCTION UNDER TEST: {fonk}\n\n{gosterim}", temperature=0.2))
    if "INPUTS" not in girdi_kodu:
        return None

    sonuclar = [sandbox.call(k, fonk, girdi_kodu) for k in hazir]
    gecerli = [s for s in sonuclar if s.error is None and s.outputs]
    if not gecerli:
        return None
    n_girdi = len(gecerli[0].outputs)
    girdiler = gecerli[0].inputs

    # Tüm geçerli adayların patladığı girdiler muhtemelen geçersiz -> at
    def patladi(c):
        return c.startswith("!HATA") or c.startswith("!ZAMAN")
    anlamli = [j for j in range(n_girdi)
               if not all(patladi(s.outputs[j]) for s in gecerli if len(s.outputs) == n_girdi)]

    bozuk = {i for i, s in enumerate(sonuclar) if s.error is not None or len(s.outputs) != n_girdi}
    imzalar: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sonuclar):
        if i in bozuk:
            imzalar[("!YUKLENEMEDI", i)].append(i)  # her bozuk aday kendi kümesi
            continue
        imzalar[tuple(s.outputs[j] for j in anlamli)].append(i)
    def agir(k):  # küme ağırlığı; bozuk kodun oyu yok
        return round(sum(agirlik[i] for i in k if i not in bozuk), 9)

    # Ağırdan hafife; eşitlikte kalabalık, sonra sağlam küme bozuktan önce. Küme içinde
    # sıra korunur: k[0] girdi listesinde en önde olan (çağıran en iyi skoru öne koyar).
    kumeler = sorted(imzalar.values(), key=lambda k: (agir(k), len(k), k[0] not in bozuk), reverse=True)
    olay("kumeleme", {"fonksiyon": fonk, "girdi": len(anlamli),
                      "kumeler": [len(k) for k in kumeler], "agirlik": [agir(k) for k in kumeler]})

    if len(kumeler) == 1:
        return SecimSonucu(kumeler[0][0], "uzlasi", kumeler, girdiler)

    tepe = (agir(kumeler[0]), len(kumeler[0]))
    berabere = [k for k in kumeler if (agir(k), len(k)) == tepe and k[0] not in bozuk]
    if mod == "cogunluk" or (mod == "karma" and len(berabere) == 1):
        return SecimSonucu(kumeler[0][0], "cogunluk", kumeler, girdiler,
                           f"{len(kumeler[0])}/{len(kodlar)} farklı kod aynı davranışta (ağırlık {tepe[0]:g})")

    # Hakem: anlaşmazlık olan girdilerde kümelerin çıktılarını göster
    adaylar = [k for k in (kumeler if mod == "hakem" else berabere) if k[0] not in bozuk][:len(HARFLER)]
    if not adaylar:
        return SecimSonucu(kumeler[0][0], "cogunluk", kumeler, girdiler)
    if len(adaylar) == 1:
        return SecimSonucu(adaylar[0][0], "cogunluk", kumeler, girdiler)
    temsil = [sonuclar[k[0]] for k in adaylar]
    satirlar = []
    for j in anlamli:
        cikti = [t.outputs[j] for t in temsil]
        if len(set(cikti)) > 1:
            satirlar.append(f"Input {girdiler[j] if j < len(girdiler) else j}:\n" + "\n".join(
                f"  Group {HARFLER[g]} ({len(adaylar[g])} candidates): {c}" for g, c in enumerate(cikti)))
    if not satirlar:
        return SecimSonucu(adaylar[0][0], "cogunluk", kumeler, girdiler)
    cevap = llm.ask(
        prompts["adjudicate"],
        f"TASK:\n{gorev}\n\nFUNCTION: {fonk}\n\nDISPUTED INPUTS:\n" + "\n\n".join(satirlar[:12]),
        temperature=0.0)
    karar = extract_json(cevap, {})
    harf = _harf(cevap, karar)
    g = HARFLER.find(harf)
    if not (0 <= g < len(adaylar)):
        g = 0
    return SecimSonucu(adaylar[g][0], "hakem", kumeler, girdiler, str((karar or {}).get("reason", ""))[:300])
