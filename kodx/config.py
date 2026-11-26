"""Ayarlar, efor profilleri ve model çözümleme.

Öncelik: CLI/arayüz > kodx.json > efor profili > varsayılan.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .llm import LLM
from .providers import ModelKaydi, ModelKayitlari, llm_olustur

EFOR = {
    "hizli": dict(n_candidates=1, max_fix_rounds=2, research_rounds=1, plan=False, verify=False,
                  izleme=True, kumeleme=False, early_stop=True, netlestir=False, ek_aday=0,
                  rag_multi_query=False, rag_hyde=False, rag_rerank="yok"),
    "dengeli": dict(n_candidates=3, max_fix_rounds=3, research_rounds=2, plan=True, verify=True,
                    izleme=True, kumeleme=True, early_stop=True, netlestir=True, ek_aday=2,
                    rag_multi_query=True, rag_hyde=True, rag_rerank="llm"),
    "maksimum": dict(n_candidates=6, max_fix_rounds=4, research_rounds=3, plan=True, verify=True,
                     izleme=True, kumeleme=True, early_stop=False, netlestir=True, ek_aday=4,
                     rag_multi_query=True, rag_hyde=True, rag_rerank="llm"),
}


@dataclass
class Ayarlar:
    # --- model ---------------------------------------------------------
    model: str = ""                     # kayıtlı model adı ya da sunucudaki ham ad
    base_url: str = "http://localhost:11434/v1"
    api_key: str = ""
    embed_model: str | None = None
    rerank_model: str | None = None
    max_tokens: int = 4096
    system_as_user: bool = False
    dusunme: str = "otomatik"           # var | yok | otomatik
    llm_timeout: float = 600.0
    modeller_dosyasi: str | None = None

    # --- çözücü döngüsü ------------------------------------------------
    effort: str = "dengeli"
    n_candidates: int = 3
    max_fix_rounds: int = 3
    research_rounds: int = 2
    plan: bool = True
    verify: bool = True
    generate_tests: bool = True
    early_stop: bool = True
    # İlk iki aday greedy (0.0): saf aday ham modelin cevabıdır, ikincisi planlı deterministik
    temperatures: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.6, 0.7, 0.8, 0.9])
    # Aday havuzu (n >= 2): 0 saf · 1-2 plan+netleştirme · 3-4 basit/stdlib · 5 alternatif algoritma
    aday_havuzu: bool = True
    debug_temperature: float = 0.3
    patience: int = 2                   # üst üste kaç tur ilerlemesiz debug'a izin var
    izleme: bool = True                 # LDB tarzı çalışma izi debugger'a
    kumeleme: bool = True               # S* tarzı ayırt edici girdi + davranışsal seçim
    kumeleme_modu: str = "karma"        # cogunluk | hakem | karma
    supheli_eleme: bool = True          # bağımsız adayların çoğunun geçemediği üretilmiş testleri ele
    supheli_oran: float = 0.25          # örnekleri geçen ilk sürümlerin en fazla bu oranı geçiyorsa şüpheli
    kumeleme_esik: float = 0.15         # en iyi skora bu kadar yakın (ya da tüm örnekleri geçen) adaylar kümelemeye girer
    pivot: bool = True                  # debug ilerlemezse farklı algoritmayla baştan yazdır
    saf_capa: bool = True               # saf aday görevin tüm örneklerini geçiyorsa cevap odur
    zorlama: bool = True                # yarışma görevlerinde maksimum boyutlu girdiyle hız/çökme testi
    netlestir: bool = True              # kodlamadan önce görevdeki belirsizlikleri çöz
    ek_aday: int = 3                    # hiçbir aday tam geçemezse üretilecek ek aday sayısı
    ornek_testler: bool = True          # görev metnindeki örnekleri güvenilir test yap
    paralel: int = 1                    # aynı anda üretilecek aday (vLLM/llama.cpp --parallel)

    # --- RAG -----------------------------------------------------------
    rag_k: int = 6
    rag_multi_query: bool = True
    rag_hyde: bool = True
    rag_rerank: str = "llm"             # yok | llm | endpoint
    rag_graf: bool = True
    rag_mmr: float = 0.75
    rag_butce: int = 9000

    # --- ajan ----------------------------------------------------------
    ajan_max_adim: int = 30
    ajan_yerinde: bool = False          # True: dosyalara doğrudan yazar (dikkat)

    # --- sandbox -------------------------------------------------------
    sandbox_backend: str = "yerel"      # yerel | docker
    test_timeout: float = 5.0
    total_timeout: float = 60.0
    memory_mb: int = 512

    # --- diğer ---------------------------------------------------------
    modules: list[str] = field(default_factory=lambda: ["sozdizimi", "tehlikeli", "zamanlayici"])
    prompts_file: str | None = None
    runs_dir: str = "calismalar"

    def efor_uygula(self, ad: str) -> "Ayarlar":
        if ad not in EFOR:
            raise ValueError(f"Bilinmeyen efor: {ad}. Seçenekler: {', '.join(EFOR)}")
        self.effort = ad
        for k, v in EFOR[ad].items():
            setattr(self, k, v)
        return self

    def guncelle(self, **degerler) -> "Ayarlar":
        gecerli = {f.name for f in fields(self)}
        for k, v in degerler.items():
            if v is None:
                continue
            if k not in gecerli:
                raise ValueError(f"Bilinmeyen ayar: {k}")
            setattr(self, k, v)
        return self

    def kopya(self, **degerler) -> "Ayarlar":
        yeni = Ayarlar(**{f.name: _kopyala(getattr(self, f.name)) for f in fields(self)})
        return yeni.guncelle(**degerler)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("api_key", None)
        return d

    def rag_ayar(self):
        from .retriever import RAGAyar
        return RAGAyar(k=self.rag_k, multi_query=self.rag_multi_query, hyde=self.rag_hyde,
                       rerank=self.rag_rerank, rerank_model=self.rerank_model,
                       graf=self.rag_graf, mmr=self.rag_mmr, butce=self.rag_butce)


def _kopyala(v):
    return list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v


# ----------------------------------------------------------------------
# Arayüz için ayar şeması: grup, açıklama, seçenekler
# ----------------------------------------------------------------------
AYAR_BILGI: dict[str, tuple[str, str]] = {
    # Model
    "model": ("Model", "Varsayılan model: kayıtlı ad ya da sunucudaki ham ad"),
    "base_url": ("Model", "Kayıtlı OLMAYAN modeller için sunucu adresi"),
    "dusunme": ("Model", "Kayıtlı olmayan model <think> üretiyor mu"),
    "system_as_user": ("Model", "System talimatını user mesajına göm (system rolünü sevmeyen modeller)"),
    "max_tokens": ("Model", "Cevap başına en fazla token"),
    "llm_timeout": ("Model", "Model isteği zaman aşımı (sn)"),
    "embed_model": ("Model", "Embedding modeli (hibrit RAG). Boş = sadece BM25"),
    "rerank_model": ("Model", "Reranker modeli (/rerank uç noktası, 'endpoint' rerank için)"),
    # Çözücü
    "effort": ("Çözücü", "Hangi ön ayardan başlandı (bilgi amaçlı)"),
    "n_candidates": ("Çözücü", "Aday sayısı (best-of-N)"),
    "max_fix_rounds": ("Çözücü", "Aday başına self-debug turu"),
    "patience": ("Çözücü", "Üst üste kaç tur ilerleme olmazsa aday bırakılsın"),
    "ek_aday": ("Çözücü", "Hiçbir aday testleri tam geçemezse üretilecek ek aday (uyarlanabilir hesap)"),
    "paralel": ("Çözücü", "Aynı anda üretilecek aday (vLLM / llama.cpp --parallel için)"),
    "temperatures": ("Çözücü", "Adayların sıcaklıkları, sırayla (virgülle)"),
    "debug_temperature": ("Çözücü", "Debug cevaplarının sıcaklığı"),
    "netlestir": ("Çözücü", "Kodlamadan önce görevdeki belirsizlikleri örneklere bakarak çöz"),
    "plan": ("Çözücü", "Kodlamadan önce plan yazdır"),
    "generate_tests": ("Çözücü", "Test verilmezse model test yazsın"),
    "izleme": ("Çözücü", "Debugger'a satır satır çalışma izi ver (LDB)"),
    "aday_havuzu": ("Çözücü", "Adaylar farklı yaklaşımla üretilsin: saf · planlı · basit/stdlib · alternatif algoritma"),
    "supheli_eleme": ("Çözücü", "Bağımsız adayların çoğunun geçemediği üretilmiş testleri skordan düş"),
    "supheli_oran": ("Çözücü", "Örnekleri geçen ilk sürümlerin en fazla bu oranı geçen model testi şüpheli sayılır"),
    "kumeleme_esik": ("Çözücü", "En iyi skora bu kadar yakın ya da tüm örnekleri geçen adaylar kümelemeye girer"),
    "pivot": ("Çözücü", "Debug turu skoru artırmazsa modelden farklı bir algoritmayla baştan yazmasını iste"),
    "zorlama": ("Çözücü", "Yarışma görevlerinde model maksimum boyutlu girdi üreticisi yazar; adaylar onunla "
                          "hız/çökme için sınanır (beklenen çıktı yok, sadece süre ve çökme)"),
    "saf_capa": ("Çözücü", "Saf aday (plansız ham cevap) görevin tüm örneklerini/kullanıcı testlerini geçiyorsa onu seç; "
                           "plan görmüş adayların hataları bağımsız değil, çoğunlukları onu ezmesin"),
    "ornek_testler": ("Çözücü", "Görev metnindeki örnekleri (>>> f(x) / f(x) ➞ y) güvenilir test yap"),
    "kumeleme": ("Çözücü", "Eşit skorlu adayları ayırt edici girdilerle karşılaştır (S*)"),
    "kumeleme_modu": ("Çözücü", "cogunluk: en kalabalık küme · hakem: model karar verir · karma: beraberlikte hakem"),
    "verify": ("Çözücü", "Sonunda eleştirmen modeli kontrol etsin (skor asla düşmez)"),
    "early_stop": ("Çözücü", "Bir aday tüm testleri geçince dur"),
    "research_rounds": ("Çözücü", "RAG araştırma turu (RAG kaynağı verilince)"),
    # RAG
    "rag_k": ("RAG", "Getirilecek parça sayısı"),
    "rag_multi_query": ("RAG", "Model sorguyu 3 farklı şekilde yeniden yazsın"),
    "rag_hyde": ("RAG", "Model varsayımsal kod yazıp onunla da arasın (HyDE)"),
    "rag_rerank": ("RAG", "Yeniden sıralama: yok · llm (model sıralar) · endpoint (reranker modeli)"),
    "rag_graf": ("RAG", "Bulunan fonksiyonun çağırdığı yardımcıları da getir"),
    "rag_mmr": ("RAG", "1.0 = sadece alaka, düşürdükçe daha çeşitli sonuç"),
    "rag_butce": ("RAG", "Modele verilecek bağlamın karakter sınırı"),
    # Ajan
    "ajan_max_adim": ("Ajan", "En fazla araç adımı"),
    "ajan_yerinde": ("Ajan", "Kopya yerine dosyaları DOĞRUDAN düzenle (dikkat)"),
    # Sandbox
    "sandbox_backend": ("Sandbox", "yerel: subprocess + limitler · docker: gerçek izolasyon"),
    "test_timeout": ("Sandbox", "Test başına süre (sn)"),
    "total_timeout": ("Sandbox", "Tüm çalıştırma için süre (sn)"),
    "memory_mb": ("Sandbox", "Bellek sınırı (MB)"),
    # Diğer
    "modules": ("Diğer", "Etkin modüller (virgülle): sozdizimi, tehlikeli, tehlikeli:engelle, zamanlayici, paket.dosya:Sinif"),
    "runs_dir": ("Diğer", "Çalışma kayıtlarının klasörü"),
}
SECENEKLER = {
    "dusunme": ["otomatik", "var", "yok"],
    "kumeleme_modu": ["karma", "cogunluk", "hakem"],
    "rag_rerank": ["yok", "llm", "endpoint"],
    "sandbox_backend": ["yerel", "docker"],
    "effort": list(EFOR),
}
_BOS_OLABILIR = {"embed_model", "rerank_model", "prompts_file"}


def ayar_semasi(ayar: "Ayarlar") -> list[dict]:
    sema = []
    for ad, (grup, aciklama) in AYAR_BILGI.items():
        deger = getattr(ayar, ad)
        if ad in SECENEKLER:
            tip = "secim"
        elif isinstance(deger, bool):
            tip = "bool"
        elif isinstance(deger, int):
            tip = "int"
        elif isinstance(deger, float):
            tip = "float"
        elif isinstance(deger, list):
            tip = "liste"
        else:
            tip = "str"
        sema.append({"ad": ad, "grup": grup, "aciklama": aciklama, "tip": tip,
                     "deger": deger, "secenekler": SECENEKLER.get(ad)})
    return sema


def _donustur(ad: str, ham, ornek):
    """Arayüzden gelen değeri alanın tipine çevirir; geçersizse ValueError."""
    if ad in _BOS_OLABILIR and (ham is None or str(ham).strip() == ""):
        return None
    if ad in SECENEKLER:
        if ham not in SECENEKLER[ad]:
            raise ValueError(f"{ad}: {ham!r} geçersiz, seçenekler {SECENEKLER[ad]}")
        return ham
    if isinstance(ornek, bool):
        if isinstance(ham, bool):
            return ham
        return str(ham).lower() in ("1", "true", "evet", "on")
    if isinstance(ornek, int):
        return int(ham)
    if isinstance(ornek, float):
        return float(ham)
    if isinstance(ornek, list):
        parcalar = ham if isinstance(ham, list) else [x.strip() for x in str(ham).split(",") if x.strip()]
        if ad == "temperatures":
            return [float(x) for x in parcalar] or [0.2]
        return [str(x) for x in parcalar]
    return "" if ham is None else str(ham)


def ayarlari_kaydet(dosya: str, degerler: dict) -> Ayarlar:
    """Arayüzden gelen ayarları doğrulayıp kodx.json'a yazar (bilinmeyen alanları korur)."""
    mevcut = {}
    if Path(dosya).is_file():
        mevcut = json.loads(Path(dosya).read_text(encoding="utf-8"))
    ornek = Ayarlar()
    gecerli = {f.name for f in fields(Ayarlar)}
    for ad, ham in degerler.items():
        if ad not in gecerli or ad in ("api_key", "modeller_dosyasi"):
            raise ValueError(f"Bu alan arayüzden değiştirilemez: {ad}")
        mevcut[ad] = _donustur(ad, ham, getattr(ornek, ad) if getattr(ornek, ad) is not None else "")
    if "modules" in degerler:  # bilinmeyen modül adı kaydedilmesin
        from .modules import yukle as modulleri_yukle
        modulleri_yukle(mevcut["modules"])
    # Doğrula: yüklenebiliyor mu
    gecici = Ayarlar()
    gecici.guncelle(**{k: v for k, v in mevcut.items() if k in gecerli and k != "effort"})
    Path(dosya).write_text(json.dumps(mevcut, ensure_ascii=False, indent=2), encoding="utf-8")
    return yukle(dosya)


def yukle(dosya: str | None = "kodx.json", effort: str | None = None) -> Ayarlar:
    ayar = Ayarlar()
    veri = {}
    if dosya and Path(dosya).is_file():
        veri = json.loads(Path(dosya).read_text(encoding="utf-8"))
    ayar.efor_uygula(effort or veri.get("effort", "dengeli"))
    veri.pop("effort", None)
    return ayar.guncelle(**veri)


def model_coz(ayar: Ayarlar, kayitlar: ModelKayitlari | None = None) -> tuple[LLM, ModelKaydi]:
    """`ayar.model` kayıtlıysa kaydı kullan; değilse ham OpenAI uyumlu model say."""
    kayitlar = kayitlar or ModelKayitlari(ayar.modeller_dosyasi)
    if ayar.model and kayitlar.var_mi(ayar.model):
        kayit = kayitlar.al(ayar.model)
    else:
        kayit = ModelKaydi(ad=ayar.model or "model", model=ayar.model, base_url=ayar.base_url,
                           api_key=ayar.api_key, max_tokens=ayar.max_tokens,
                           system_rolu=not ayar.system_as_user, dusunme=ayar.dusunme,
                           embed_model=ayar.embed_model, rerank_model=ayar.rerank_model)
    llm = llm_olustur(kayit)
    llm.timeout = ayar.llm_timeout
    # Kayıttaki embed/rerank ayarlar boşsa ayarlardan doldur
    if not ayar.embed_model and kayit.embed_model:
        ayar.embed_model = kayit.embed_model
    if not ayar.rerank_model and kayit.rerank_model:
        ayar.rerank_model = kayit.rerank_model
    return llm, kayit


def embedder_olustur(ayar: Ayarlar, kayit: ModelKaydi | None = None):
    """Embedding fonksiyonu (yoksa None). transformers modellerinde ayrı sunucu kullanılır."""
    if not ayar.embed_model:
        return None
    url = kayit.base_url if (kayit and kayit.tip == "openai") else ayar.base_url
    key = kayit.gercek_api_key() if kayit else (ayar.api_key or "kodx")
    istemci = LLM(model=ayar.embed_model, base_url=url, api_key=key, timeout=ayar.llm_timeout)
    return lambda metinler: istemci.embed(metinler, ayar.embed_model)
