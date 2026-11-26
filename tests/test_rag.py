"""RAG v2: parçalama, bağlam, graf, hibrit, multi-query/HyDE/rerank, MMR, artımlı indeks, değerlendirme."""
import time

from kodx.llm import LLM, ScriptedLLM
from kodx.prompts import PROMPTS
from kodx.rag import Index, dosya_parcala, tokenize
from kodx.research import research
from kodx.retriever import RAGAyar, Retriever, degerlendir
from sahte import Beyin


def test_tokenizer_kod_dostu():
    t = tokenize("parseConfigLoader load_user_data HTTPServer")
    assert {"parseconfigloader", "parse", "config", "loader", "load_user_data", "load", "user", "data"} <= set(t)
    assert "file" not in tokenize("File: a.py")  # her bağlamda geçen gürültü kelimesi


def test_python_parcalama_sembol_ve_satirlar(proje):
    idx = Index.build(str(proje))
    assert not any("node_modules" in p.path for p in idx.parcalar)
    r = {p.sembol: p for p in idx.parcalar if p.path.endswith("retry.py") and p.sembol}
    assert set(r) >= {"retry", "HttpClient", "normalize"}
    assert r["HttpClient"].cagrilar == ["normalize", "retry"]
    assert "Class class HttpClient" in r["HttpClient"].baglam and "Yeniden deneme" in r["retry"].baglam
    modul = [p for p in idx.parcalar if p.path.endswith("retry.py") and p.tur == "modul"][0]
    assert (modul.start, modul.end) == (1, 2)  # doğru satır aralığı (tüm dosya değil)


def test_buyuk_sinif_metotlara_bolunur():
    govde = "\n".join(f"    def m{i}(self):\n" + "\n".join(f"        x{j} = {j}" for j in range(10)) for i in range(15))
    kaynak = f'class Dev:\n    """Dev sınıf."""\n{govde}\n'
    p = dosya_parcala("dev.py", kaynak)
    metotlar = [x for x in p if x.tur == "metot"]
    assert len(metotlar) == 15 and metotlar[0].sembol == "Dev.m0" and "Class Dev" in metotlar[0].baglam
    assert p[0].tur == "sinif" and "methods: m0" in p[0].baglam


def test_suslu_diller():
    js = dosya_parcala("a.js", "function a(x) {\n  return b(x);\n}\nclass S {\n  add(x) {\n    this.i.push(x);\n  }\n}\n")
    assert [(p.sembol, p.tur) for p in js if p.sembol] == [("a", "fonksiyon"), ("S.add", "metot")]
    c = dosya_parcala("v.c", "int sum(int *a, int n) {\n  int s = 0;\n  for (int i=0;i<n;i++) { s += a[i]; }\n  return s;\n}\n")
    assert c[0].sembol == "sum" and (c[0].start, c[0].end) == (1, 5)
    go = dosya_parcala("m.go", "func (s *Srv) Handle(w http.ResponseWriter) {\n\tw.Write(nil)\n}\n")
    assert go[0].sembol == "Handle"
    rs = dosya_parcala("m.rs", "pub fn topla(a: i32) -> i32 {\n    a + 1\n}\n")
    assert rs[0].sembol == "topla"


def test_markdown_baslik_yolu(proje):
    p = dosya_parcala("README.md", (proje / "README.md").read_text())
    assert any(x.sembol == "Proje > Veritabanı" and "Section: Proje > Veritabanı" in x.baglam for x in p)


def test_bm25_graf_ve_birlestirme(proje):
    r = Retriever(Index.build(str(proje)), ayar=RAGAyar.kapali(graf=True, k=1))
    b = r.ara("HttpClient get url")
    assert b[0].parca.sembol == "HttpClient"
    assert any(x.neden.startswith("graf") and x.parca.sembol == "normalize" for x in b)
    paket = r.paketle(b)
    assert "--- utils/retry.py" in paket and "[graf: HttpClient → normalize]" in paket


def test_llm_adimlari_multiquery_hyde_rerank(proje):
    beyin = Beyin(rerank="[1, 0]")
    r = Retriever(Index.build(str(proje)), ScriptedLLM(beyin), PROMPTS, ayar=RAGAyar(k=2, graf=False))
    b = r.ara("tekrar deneme")
    etiketler = [e for e, _ in r.son_kayit.sorgular]
    assert etiketler == ["asil", "coklu", "coklu", "coklu", "hyde"]
    assert r.son_kayit.rerank.startswith("llm") and len(b) == 2
    assert {"rag_multi_query", "rag_hyde", "rag_rerank"} <= set(beyin.mesajlar)


def test_hibrit_endpoint_rerank_ve_artimli_indeks(proje, sunucu):
    llm = LLM(model="m", base_url=sunucu.url)
    emb = lambda m: llm.embed(m, "e")  # noqa: E731
    idx = Index.build(str(proje), embedder=emb, embed_model="e")
    assert len(idx.vektorler) == len(idx)
    n_istek = len(sunucu.istekler)
    # Hiçbir şey değişmedi: embedding yeniden hesaplanmaz
    idx2 = Index.build(str(proje), embedder=emb, embed_model="e", onceki=idx)
    assert len(sunucu.istekler) == n_istek and len(idx2) == len(idx)
    # Bir dosya değişti: sadece onun parçaları yeniden gömülür
    time.sleep(1.1)
    (proje / "web" / "app.js").write_text("function yeni() {\n  return 1;\n}\n", encoding="utf-8")
    idx3 = Index.build(str(proje), embedder=emb, embed_model="e", onceki=idx2)
    gomulen = sum(len(i["input"]) for i in sunucu.istekler[n_istek:])
    assert 0 < gomulen <= 2 and any(p.sembol == "yeni" for p in idx3.parcalar)
    r = Retriever(idx3, llm, PROMPTS, emb, RAGAyar(multi_query=False, hyde=False, rerank="endpoint",
                                                   rerank_model="r", graf=False, k=3))
    b = r.ara("retry")
    assert r.son_kayit.rerank == "endpoint" and "retry" in b[0].parca.arama_metni()


def test_llm_baglami_contextual_retrieval_ve_kalicilik(proje, tmp_path):
    beyin = Beyin()
    idx = Index.build(str(proje), baglam_llm=ScriptedLLM(beyin), baglam_prompt=PROMPTS["rag_context"])
    assert all(p.llm_baglam for p in idx.parcalar)
    yol = tmp_path / "i.json"
    idx.save(str(yol))
    yuklu = Index.load(str(yol))
    assert len(yuklu) == len(idx) and yuklu.parcalar[0].llm_baglam
    # Artımlı: değişmeyen parçalar için LLM tekrar çağrılmaz
    n = len(beyin.mesajlar["rag_context"])
    Index.build(str(proje), baglam_llm=ScriptedLLM(beyin), baglam_prompt=PROMPTS["rag_context"], onceki=yuklu)
    assert len(beyin.mesajlar["rag_context"]) == n


def test_mmr_cesitlilik():
    from kodx.rag import Parca
    parcalar = [Parca("a.py", i * 10 + 1, i * 10 + 5, "def retry_a(): retry retry retry") for i in range(3)]
    parcalar.append(Parca("b.py", 1, 5, "def retry_baska(): retry backoff"))
    r = Retriever(Index(parcalar), ayar=RAGAyar.kapali(k=2, mmr=0.3))
    assert {b.parca.path for b in r.ara("retry")} == {"a.py", "b.py"}


def test_arastirma_dongusu(proje):
    beyin = Beyin()
    r = Retriever(Index.build(str(proje)), ScriptedLLM(beyin), PROMPTS, ayar=RAGAyar(rerank="llm"))
    ar = research("retry kullanan fonksiyon yaz", ScriptedLLM(beyin), r, PROMPTS)
    assert ar.queries[0] == ["retry decorator", "http client"]
    ctx = ar.context(r)
    assert "retry(n)" in ctx and "def retry" in ctx


def test_degerlendirme(proje):
    r = Retriever(Index.build(str(proje)), ayar=RAGAyar.kapali())
    d = degerlendir(r, [{"soru": "http client get", "beklenen": ["utils/retry.py::HttpClient"]},
                        {"soru": "parseUser", "beklenen": ["web/app.js"]},
                        {"soru": "hiç olmayan şey xyzzy", "beklenen": ["yok.py"]}], k=3)
    assert abs(d["recall@k"] - 2 / 3) < 1e-9 and d["mrr"] > 0.5
