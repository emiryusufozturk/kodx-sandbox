"""Komut satırı.

    python -m kodx web
    python -m kodx model-ekle coder --model qwen2.5-coder:7b --url http://localhost:11434/v1
    python -m kodx coz "görev" [--test t.py] [--efor maksimum]
    python -m kodx ajan ./projem "istek" [--uygula]
    python -m kodx indeksle ./projem
    python -m kodx ara "sorgu" --rag kodx_index_projem.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .config import EFOR, Ayarlar, embedder_olustur, model_coz, yukle
from .llm import Iptal, LLM, LLMHatasi
from .prompts import PROMPTS
from .providers import ModelKaydi, ModelKayitlari

RENK = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _r(kod: str, metin: str) -> str:
    return f"\033[{kod}m{metin}\033[0m" if RENK else metin


YESIL, KIRMIZI, SARI, MAVI, GRI = (lambda m: _r("32", m), lambda m: _r("31", m),
                                   lambda m: _r("33", m), lambda m: _r("36", m),
                                   lambda m: _r("90", m))

SUNUCU_IPUCU = """Model sunucusuna ulaşılamadı. Örnekler:
  Ollama     : ollama serve            → --url http://localhost:11434/v1
  llama.cpp  : llama-server -m model.gguf --port 8080 → --url http://localhost:8080/v1
  vLLM       : vllm serve <model>      → --url http://localhost:8000/v1
  LM Studio  : Developer > Start Server → --url http://localhost:1234/v1"""


def olay_yazici(tip: str, v: dict) -> None:
    satir = {
        "arastirma_tur": lambda: MAVI(f"🔎 Araştırma turu {v['tur']}: {v['sorgular']} → {v['bulunan']} yeni parça"),
        "arastirma_bitti": lambda: MAVI(f"🔎 Araştırma bitti: {v['not']} not, {v['parca']} parça"),
        "netlestirme": lambda: GRI("🔍 Netleştirme:\n   " + v["metin"].replace("\n", "\n   ")[:1000]),
        "ek_aday": lambda: SARI(f"➕ Uyarlanabilir hesap: {v['neden']}, en fazla {v['en_fazla']} ek aday"),
        "plan": lambda: GRI("🧭 Plan:\n   " + v["plan"].strip().replace("\n", "\n   ")[:1200]),
        "testler": lambda: MAVI(f"🧪 Testler: {v['kaynak']} ({v['adet']} test)"),
        "aday_basla": lambda: f"\n✏️  Aday #{v['aday']} (sıcaklık {v['sicaklik']})",
        "calistirma": lambda: (YESIL if v["skor"] >= 1 else SARI if v["skor"] > 0 else KIRMIZI)(
            f"   ▶ aday #{v['aday']} tur {v['tur']}: {v['gecen']}/{v['toplam']} test, skor {v['skor']:.2f}"),
        "debug": lambda: GRI(f"   🔧 self-debug → {v['kok_neden'].replace(chr(10), ' ') or '(kök neden yok)'}"),
        "takildi": lambda: GRI(f"   ⏹  aday #{v['aday']} bırakıldı: {v['neden']}"),
        "erken_durdu": lambda: YESIL(f"   ✓ Aday #{v['aday']} tüm testleri geçti, erken durduruldu"),
        "supheli_test": lambda: SARI("⚠️  Şüpheli testler skordan düşüldü: " + ", ".join(v["testler"])),
        "kumeleme": lambda: MAVI(f"🧬 Kümeleme: {v['fonksiyon']}() {v['girdi']} girdi → kümeler {v['kumeler']}"),
        "secim": lambda: f"\n🏆 Seçilen: aday #{v['aday']} (skor {v['skor']:.2f}, yöntem {v['yontem']})",
        "dogrulama": lambda: (YESIL if v["karar"] == "PASS" else SARI)(
            f"🔍 Doğrulayıcı: {v['karar']}" + (f": {v['sorunlar']}" if v["sorunlar"] else "")),
        "ajan_basla": lambda: GRI(f"▶ Çalışma alanı: {v['alan']} ({'YERİNDE' if v['yerinde'] else 'kopya'}, {v['protokol']})"),
        "ajan_dusunce": lambda: f"💭 [{v['adim']}] {v['metin'][:600]}",
        "ajan_arac": lambda: MAVI(f"🔧 [{v['adim']}] {v['ozet']}"),
        "ajan_gozlem": lambda: GRI("   ↳ " + v["metin"][:300].replace("\n", "\n     ")),
    }.get(tip)
    if satir:
        print(satir())


def _ayar(args) -> Ayarlar:
    ayar = yukle(args.config)
    if getattr(args, "efor", None):
        ayar.efor_uygula(args.efor)
    ayar.guncelle(base_url=args.url, model=args.model, modeller_dosyasi=args.modeller,
                  embed_model=getattr(args, "embed_model", None))
    return ayar


def model_sec(ayar: Ayarlar) -> str:
    kayitli = [k.ad for k in ModelKayitlari(ayar.modeller_dosyasi).listele()]
    try:
        sunucu = LLM(model="", base_url=ayar.base_url, retries=0, timeout=10).list_models()
    except LLMHatasi:
        sunucu = []
    secenek = [(a, "kayıtlı") for a in kayitli] + [(m, "sunucu") for m in sunucu if m not in kayitli]
    if not secenek:
        sys.exit(KIRMIZI("Kayıtlı model yok ve sunucuya ulaşılamadı.\n") + SUNUCU_IPUCU
                 + "\nModel eklemek için: python -m kodx model-ekle <ad> --model <sunucudaki-ad> --url <adres>")
    if len(secenek) == 1:
        return secenek[0][0]
    print("Modeller:")
    for i, (m, nereden) in enumerate(secenek, 1):
        print(f"  {i}. {m}  {GRI('(' + nereden + ')')}")
    while True:
        s = input("Model numarası: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(secenek):
            return secenek[int(s) - 1][0]


def _metin_ya_da_dosya(deger: str | None) -> str | None:
    if deger and deger.startswith("@"):
        return Path(deger[1:]).read_text(encoding="utf-8")
    return deger


def _hata_cik(e: Exception):
    sys.exit(KIRMIZI(str(e)) + ("\n" + SUNUCU_IPUCU if isinstance(e, LLMHatasi) else ""))


# ----------------------------------------------------------------------
def cmd_modeller(args):
    kayitlar = ModelKayitlari(args.modeller)
    liste = kayitlar.listele()
    print(_r("1", f"Kayıtlı modeller ({kayitlar.dosya}):"))
    for k in liste:
        print(f"  {k.ad:<22} {k.tip:<12} {k.model}  {GRI(k.base_url if k.tip == 'openai' else 'süreç içi')}"
              f"  düşünme={k.dusunme}{'  native-tools' if k.native_tools else ''}")
    if not liste:
        print(GRI("  (yok)"))
    url = args.url or yukle(args.config).base_url
    try:
        sunucu = LLM(model="", base_url=url, retries=0, timeout=10).list_models()
        print(_r("1", f"\nSunucudaki modeller ({url}):"))
        for m in sunucu:
            print(f"  {m}")
    except LLMHatasi:
        print(GRI(f"\nSunucuya ulaşılamadı: {url}"))


def cmd_model_ekle(args):
    extra = json.loads(args.extra) if args.extra else {}
    k = ModelKaydi(ad=args.ad, tip=args.tip, base_url=args.url or "http://localhost:11434/v1",
                   model=args.model or args.ad, api_key=args.api_key or "", lora=args.lora,
                   dusunme=args.dusunme, system_rolu=not args.system_yok, native_tools=args.native_tools,
                   max_context=args.context, max_tokens=args.max_tokens, sicaklik=args.sicaklik,
                   embed_model=args.embed_model, rerank_model=args.rerank_model, extra=extra)
    ModelKayitlari(args.modeller).ekle(k)
    print(YESIL(f"✓ {k.ad} kaydedildi"))
    if k.api_key and not k.api_key.startswith("env:"):
        print(SARI("⚠️  API anahtarı dosyaya düz yazıldı. 'env:DEGISKEN' kullanmanı öneririm."))


def cmd_model_sil(args):
    ModelKayitlari(args.modeller).sil(args.ad)
    print(YESIL(f"✓ {args.ad} silindi"))


def _retriever(ayar, llm, kayit, rag):
    from .rag import load_or_build
    from .retriever import Retriever
    emb = embedder_olustur(ayar, kayit)
    idx = load_or_build(rag, embedder=emb, embed_model=ayar.embed_model)
    print(MAVI(f"📚 RAG: {len(idx)} parça" + (" (hibrit)" if idx.vektorler and emb else "")))
    return Retriever(idx, llm, PROMPTS, emb, ayar.rag_ayar())


def cmd_coz(args):
    from .cozucu import KodX, kaydet
    ayar = _ayar(args)
    ayar.guncelle(n_candidates=args.aday, max_fix_rounds=args.duzelt, paralel=args.paralel)
    if args.docker:
        ayar.sandbox_backend = "docker"
    if args.test_uretme:
        ayar.generate_tests = False
    if not ayar.model:
        ayar.model = model_sec(ayar)
    llm, kayit = model_coz(ayar)
    gorev = _metin_ya_da_dosya(args.gorev)
    testler = Path(args.test).read_text(encoding="utf-8") if args.test else None
    retriever = _retriever(ayar, llm, kayit, args.rag) if args.rag else None
    print(_r("1", f"KOD-X Sandbox v{__version__}") + GRI(
        f"  model={kayit.ad}  efor={ayar.effort}  aday={ayar.n_candidates}  düzeltme={ayar.max_fix_rounds}"
        f"  düşünme={'var' if kayit.dusunuyor_mu() else 'yok'}  sandbox={ayar.sandbox_backend}"))
    try:
        cozum = KodX(ayar, llm, retriever, on_event=None if args.sessiz else olay_yazici,
                     dusunuyor=kayit.dusunuyor_mu()).coz(gorev, testler)
    except (LLMHatasi, Iptal) as e:
        _hata_cik(e)
    yol = kaydet(cozum, ayar, gorev)
    print("\n" + "─" * 60 + "\n" + cozum.kod + "\n" + "─" * 60)
    durum = YESIL("BAŞARILI") if cozum.basarili else SARI("KISMİ")
    k = cozum.kullanim
    print(f"{durum}  {cozum.gecen}/{cozum.toplam} test  ·  test kaynağı: {cozum.test_kaynagi}  ·  "
          f"{k.get('cagri', 0)} çağrı  ·  {k.get('prompt_token', 0) + k.get('uretim_token', 0)} token  ·  {cozum.sure:.1f} sn")
    if cozum.test_kaynagi == "model":
        print(GRI("Not: testleri model yazdı; kritik işlerde kendi testlerini --test ile ver."))
    print(GRI(f"Kayıt: {yol}"))
    if args.cikti:
        Path(args.cikti).write_text(cozum.kod + "\n", encoding="utf-8")
        print(YESIL(f"✓ Çözüm yazıldı → {args.cikti}"))
    return 0 if cozum.basarili else 1


def cmd_ajan(args):
    from .ajan import Ajan, uygula
    from .cozucu import KodX
    ayar = _ayar(args)
    ayar.guncelle(ajan_max_adim=args.adim)
    if args.yerinde:
        ayar.ajan_yerinde = True
    if args.docker:
        ayar.sandbox_backend = "docker"
    if not ayar.model:
        ayar.model = model_sec(ayar)
    llm, kayit = model_coz(ayar)
    emb = embedder_olustur(ayar, kayit)
    fab = lambda: KodX(ayar.kopya(), model_coz(ayar)[0], dusunuyor=kayit.dusunuyor_mu())  # noqa: E731
    try:
        s = Ajan(ayar, llm, args.klasor, kayit, on_event=olay_yazici, embedder=emb,
                 cozucu_fabrika=fab).calistir(_metin_ya_da_dosya(args.istek))
    except (LLMHatasi, Iptal) as e:
        _hata_cik(e)
    print("\n" + "─" * 60)
    print((YESIL("BİTTİ") if s.bitti else SARI("DURDU")) + f"  {len(s.adimlar)} adım · {s.sure:.0f} sn · "
          f"{s.kullanim.get('cagri', 0)} çağrı")
    print(s.ozet)
    if s.diff:
        print("\n" + s.diff)
    print(GRI(f"Çalışma alanı: {s.alan}"))
    if args.uygula and not s.yerinde and s.degisenler:
        print(YESIL("✓ Uygulandı: " + ", ".join(uygula(s))))
    elif s.degisenler and not s.yerinde:
        print(GRI("Değişiklikleri orijinale aktarmak için --uygula ile çalıştır ya da web arayüzünü kullan."))


def cmd_indeksle(args):
    from .rag import Index
    ayar = _ayar(args)
    llm = kayit = None
    if args.baglam_llm or ayar.embed_model:
        if not ayar.model and args.baglam_llm:
            ayar.model = model_sec(ayar)
        if ayar.model:
            llm, kayit = model_coz(ayar)
    emb = embedder_olustur(ayar, kayit)
    cikti = args.cikti or f"kodx_index_{Path(args.klasor).resolve().name}.json"
    onceki = Index.load(cikti) if Path(cikti).is_file() else None

    def ilerleme(asama, i, n):
        if i == n or i % 25 == 0:
            print(GRI(f"  {asama}: {i}/{n}"), end="\r" if i < n else "\n")

    idx = Index.build(args.klasor, embedder=emb, embed_model=ayar.embed_model,
                      baglam_llm=llm if args.baglam_llm else None, baglam_prompt=PROMPTS["rag_context"],
                      onceki=onceki, ilerleme=ilerleme)
    idx.save(cikti)
    print(YESIL(f"✓ {len(idx)} parça / {len(idx.imzalar)} dosya → {cikti}")
          + GRI(f"  (vektör: {len(idx.vektorler)}, LLM bağlamı: {sum(bool(p.llm_baglam) for p in idx.parcalar)})"))


def cmd_ara(args):
    from .rag import load_or_build
    from .retriever import RAGAyar, Retriever
    ayar = _ayar(args)
    llm = kayit = None
    if args.llm:
        if not ayar.model:
            ayar.model = model_sec(ayar)
        llm, kayit = model_coz(ayar)
    emb = embedder_olustur(ayar, kayit)
    idx = load_or_build(args.rag)
    r = Retriever(idx, llm, PROMPTS, emb, ayar.rag_ayar() if args.llm else RAGAyar.kapali(graf=True))
    for b in r.ara(args.sorgu, k=args.k):
        print(MAVI(f"\n{b.parca.baslik()}") + GRI(f"  [{b.neden}]"))
        print(b.parca.text[:800])
    k = r.son_kayit
    print(GRI(f"\nsorgular={[s[0] for s in k.sorgular]} havuz={k.havuz} rerank={k.rerank or 'yok'} graf={len(k.graf)}"))


def cmd_rag_degerlendir(args):
    from .rag import load_or_build
    from .retriever import RAGAyar, Retriever, degerlendir
    ayar = _ayar(args)
    sorular = json.loads(Path(args.sorular).read_text(encoding="utf-8"))
    idx = load_or_build(args.rag)
    llm = kayit = None
    if ayar.model:
        llm, kayit = model_coz(ayar)
    emb = embedder_olustur(ayar, kayit)
    profiller = {"bm25": RAGAyar.kapali(), "bm25+graf": RAGAyar.kapali(graf=True)}
    if emb:
        profiller["hibrit"] = RAGAyar.kapali(hibrit=True)
    if llm:
        profiller["+multi_query"] = RAGAyar(hyde=False, rerank="yok", graf=False, mmr=1.0)
        profiller["+hyde"] = RAGAyar(rerank="yok", graf=False, mmr=1.0)
        profiller["+rerank"] = RAGAyar(graf=False, mmr=1.0)
        profiller["tam"] = RAGAyar()
    print(f"{'profil':<16}{'recall@'+str(args.k):>10}{'MRR':>8}")
    sonuc = {}
    for ad, ra in profiller.items():
        d = degerlendir(Retriever(idx, llm, PROMPTS, emb, ra), sorular, k=args.k)
        sonuc[ad] = d
        print(f"{ad:<16}{d['recall@k']:>9.1%}{d['mrr']:>8.3f}")
    if args.rapor:
        Path(args.rapor).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_web(args):
    from .web import calistir
    calistir(host=args.host, port=args.port, ayar_dosyasi=args.config, token=args.token,
             kok=args.kok, modeller_dosyasi=args.modeller)


def cmd_ornek_ayar(args):
    yol = Path(args.config or "kodx.json")
    if yol.exists():
        sys.exit(f"{yol} zaten var, üzerine yazmıyorum.")
    ornek = Ayarlar().to_dict()
    for k in EFOR["dengeli"]:
        ornek.pop(k, None)  # bunlar efor profilinden gelsin
    yol.write_text(json.dumps(ornek, ensure_ascii=False, indent=2), encoding="utf-8")
    print(YESIL(f"✓ {yol} oluşturuldu"))


# ----------------------------------------------------------------------
def _utf8_cikti():
    # Windows konsolu yönlendirilince emoji/Türkçe karakterde çökmesin
    for akis in (sys.stdout, sys.stderr):
        try:
            akis.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _utf8_cikti()
    ana = argparse.ArgumentParser(prog="kodx", description="KOD-X Sandbox: yerel kodlama modelini eğitmeden güçlendirir")
    ana.add_argument("--version", action="version", version=__version__)
    ortak = argparse.ArgumentParser(add_help=False)
    ortak.add_argument("--url", help="OpenAI uyumlu sunucu (ör. http://localhost:11434/v1)")
    ortak.add_argument("--model", help="Kayıtlı model adı ya da sunucudaki ham ad")
    ortak.add_argument("--config", default="kodx.json", help="Ayar dosyası")
    ortak.add_argument("--modeller", help="Model kayıt dosyası (varsayılan kodx_modeller.json)")
    alt = ana.add_subparsers(dest="komut", required=True)

    p = alt.add_parser("web", parents=[ortak], help="Web arayüzünü başlat")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", help="Sabit token (verilmezse rastgele)")
    p.add_argument("--kok", default=".", help="Ajan/RAG'in erişebileceği kök klasör")
    p.set_defaults(f=cmd_web)

    p = alt.add_parser("modeller", parents=[ortak], help="Kayıtlı ve sunucudaki modeller")
    p.set_defaults(f=cmd_modeller)

    p = alt.add_parser("model-ekle", parents=[ortak], help="Kendi modelini kaydet")
    p.add_argument("ad")
    p.add_argument("--tip", choices=["openai", "transformers"], default="openai")
    p.add_argument("--api-key", help="env:DEGISKEN önerilir")
    p.add_argument("--lora", help="transformers: PEFT adaptör yolu")
    p.add_argument("--dusunme", choices=["otomatik", "var", "yok"], default="otomatik")
    p.add_argument("--system-yok", action="store_true", help="Model system rolünü desteklemiyor")
    p.add_argument("--native-tools", action="store_true", help="OpenAI tools alanını destekliyor")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--sicaklik", type=float, default=0.2)
    p.add_argument("--embed-model")
    p.add_argument("--rerank-model")
    p.add_argument("--extra", help='JSON, ör. \'{"chat_template_kwargs": {"enable_thinking": true}}\'')
    p.set_defaults(f=cmd_model_ekle)

    p = alt.add_parser("model-sil", parents=[ortak])
    p.add_argument("ad")
    p.set_defaults(f=cmd_model_sil)

    p = alt.add_parser("coz", parents=[ortak], help="Görevi çöz")
    p.add_argument("gorev", help="Görev metni ya da @dosya.md")
    p.add_argument("--test", help="Kendi test dosyan (test_* fonksiyonları, from solution import *)")
    p.add_argument("--rag", help="Klasör/dosya ya da indeks .json")
    p.add_argument("--embed-model")
    p.add_argument("--efor", choices=list(EFOR))
    p.add_argument("--aday", type=int)
    p.add_argument("--duzelt", type=int)
    p.add_argument("--paralel", type=int)
    p.add_argument("--docker", action="store_true")
    p.add_argument("--test-uretme", action="store_true")
    p.add_argument("--cikti")
    p.add_argument("--sessiz", action="store_true")
    p.set_defaults(f=cmd_coz)

    p = alt.add_parser("ajan", parents=[ortak], help="Proje üzerinde çok adımlı ajan")
    p.add_argument("klasor")
    p.add_argument("istek", help="İstek metni ya da @dosya.md")
    p.add_argument("--efor", choices=list(EFOR))
    p.add_argument("--adim", type=int)
    p.add_argument("--yerinde", action="store_true", help="Kopya yerine doğrudan düzenle (DİKKAT)")
    p.add_argument("--uygula", action="store_true", help="Bitince değişiklikleri orijinale aktar")
    p.add_argument("--embed-model")
    p.add_argument("--docker", action="store_true")
    p.set_defaults(f=cmd_ajan)

    p = alt.add_parser("indeksle", parents=[ortak], help="Klasörü RAG için indeksle (artımlı)")
    p.add_argument("klasor")
    p.add_argument("--cikti")
    p.add_argument("--embed-model")
    p.add_argument("--baglam-llm", action="store_true", help="Contextual retrieval: model her parçaya bağlam yazar")
    p.set_defaults(f=cmd_indeksle)

    p = alt.add_parser("ara", parents=[ortak], help="İndekste ara")
    p.add_argument("sorgu")
    p.add_argument("--rag", required=True)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--llm", action="store_true", help="Multi-query + HyDE + rerank")
    p.add_argument("--embed-model")
    p.set_defaults(f=cmd_ara)

    p = alt.add_parser("rag-degerlendir", parents=[ortak], help="RAG kalitesini ölç: recall@k / MRR")
    p.add_argument("--rag", required=True)
    p.add_argument("--sorular", required=True, help='[{"soru": "...", "beklenen": ["yol.py::fonk"]}]')
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--embed-model")
    p.add_argument("--rapor")
    p.set_defaults(f=cmd_rag_degerlendir)

    p = alt.add_parser("ornek-ayar", parents=[ortak], help="Örnek kodx.json oluştur")
    p.set_defaults(f=cmd_ornek_ayar)

    args = ana.parse_args(argv)
    return args.f(args) or 0


if __name__ == "__main__":
    sys.exit(main())
