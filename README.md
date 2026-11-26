# KOD-X Sandbox

> **[Emir Yusuf Öztürk](https://github.com/emiryusufozturk)** 🇹🇷 · I'm a 14-year-old independent AI developer from Turkey, building my own AI ecosystem, KOD-X. Deep learning for 3 years, long-time cybersecurity enthusiast.
>
> 14 yaşında, Türkiye'den bağımsız bir yapay zekâ geliştiricisiyim ve kendi yapay zekâ ekosistemim KOD-X'i geliştiriyorum. 3 yıldır derin öğrenmeyle uğraşıyorum, uzun zamandır da siber güvenlikle ilgileniyorum.

**Get the most out of your local coding model, without any training.**

**Seçtiğin kodlama modelini hiç eğitmeden, sonuna kadar kullan.**

## Results · Sonuçlar

![KOD-X Sandbox: raw vs KOD-X on LiveCodeBench 2025](docs/sonuclar.png)

| Model (Qwen2.5-Coder-Instruct, AWQ 4-bit) | Raw · Ham | + KOD-X Sandbox | Δ | McNemar p |
|---|---|---|---|---|
| 3B | 14.8% (27/182) | **22.5% (41/182)** | +7.7 | 0.001 |
| 7B | 18.7% (34/182) | **28.0% (51/182)** | +9.3 | 0.00002 |
| 14B | 20.3% (37/182) | … | | |

**English**

I measured every number here myself, on a single T4 GPU, on the same 182 LiveCodeBench problems. No training, no fine-tuning: the model weights stay exactly the same, only KOD-X Sandbox runs around them.

- **3B + KOD-X (22.5%)** scores above raw 7B (18.7%) and raw 14B (20.3%).
- **7B + KOD-X (28.0%)** is 7.7 points above raw 14B (20.3%).

*How I measured:* official `livecodebench/code_generation_lite`, only problems released after 2025-01-01, so the models could not have seen them in training. The raw model and KOD-X see the same problem text and are graded by the same grader. Hidden tests are never shown to the model, and only one final answer per problem is graded. You can reproduce everything with [`benchmark/kodx_lcb.py`](benchmark/kodx_lcb.py).

*Cost:* KOD-X uses about 30 model calls, 66-82K tokens and ~9 minutes per problem on a T4. The raw model uses one call.

*Limits:* gains on hard problems are small. If the model never comes up with the right idea, KOD-X can't find it either; when at least one candidate is correct, KOD-X picks a correct one 95% of the time. These are single runs (7B: v0.6.0, 3B: v0.6.1).

*Next:* 14B + KOD-X, repeat runs, best-of-N with the same token budget, and raw 32B on the same 182 problems.

**Türkçe**

Buradaki her sayıyı kendim ölçtüm: tek bir T4 GPU'da, aynı 182 LiveCodeBench sorusunda. Eğitim yok, ince ayar yok. Model ağırlıkları birebir aynı, sadece etrafında KOD-X Sandbox çalışıyor.

- **3B + KOD-X (%22.5)**, ham 7B'nin (%18.7) ve ham 14B'nin (%20.3) üstünde.
- **7B + KOD-X (%28.0)**, ham 14B'nin (%20.3) 7.7 puan üstünde.

*Nasıl ölçtüm:* resmi `livecodebench/code_generation_lite`, sadece 2025-01-01 sonrası yayınlanan sorular, yani modeller bunları eğitimde görmüş olamaz. Ham model ve KOD-X aynı soru metnini görüyor, aynı puanlayıcıyla puanlanıyor. Gizli testler modele hiç gösterilmedi, soru başına tek cevap puanlandı. Hepsini [`benchmark/kodx_lcb.py`](benchmark/kodx_lcb.py) ile tekrar üretebilirsin.

*Bedeli:* KOD-X soru başına ortalama 30 model çağrısı, 66-82 bin token ve T4'te ~9 dakika harcıyor. Ham model tek çağrı.

*Sınırlar:* Hard sorularda kazanç küçük. Model doğru fikri hiç üretemiyorsa KOD-X de bulamıyor; en az bir aday doğruysa KOD-X %95 oranında doğruyu seçiyor. Sonuçlar tek koşu (7B: v0.6.0, 3B: v0.6.1).

*Sırada:* 14B + KOD-X, tekrar koşuları, aynı token bütçesiyle best-of-N kıyası ve ham 32B'nin aynı 182 soruda ölçümü.

---

KOD-X Sandbox bir harness. Modelin ağırlıklarına dokunmaz; çalışma anında modeli plan, test, çalıştırma, hata ayıklama, seçme ve doğrulama döngüsüne sokar. Kodu gerçekten çalıştırır, gerçek hatayı ve çalışma izini modele geri verir, birden fazla adayı davranışlarına göre karşılaştırır. Her teknik ayrı bir ayar; hepsini arayüzden açıp kapatabilir, system prompt'ları bile değiştirebilirsin.

```
                    ┌──────────── Web arayüzü / CLI ────────────┐
                    │  Çöz · Ajan · RAG · Modeller · Ayarlar    │
                    └─────────────────────┬─────────────────────┘
   Model kayıtları ─────────┐             │
   (Ollama, vLLM, llama.cpp,│     ┌───────▼────────┐      ┌──────────────┐
    LM Studio, uzak API,    ├────►│   ÇÖZÜCÜ       │◄────►│  SANDBOX     │
    transformers + LoRA)    │     │  tek görev     │      │ test · iz ·  │
                            │     └───────┬────────┘      │ çağrı · proje│
                            │     ┌───────▼────────┐      └──────▲───────┘
                            └────►│   AJAN         │─────────────┘
                                  │  çok adımlı    │
                                  └───────┬────────┘
                                  ┌───────▼────────┐
                                  │   RAG v2       │
                                  └────────────────┘
```

- **Bağımlılık yok.** Sadece Python standart kütüphanesi.
- **Windows, macOS, Linux.** Colab ve Termux'ta da çalışır. Testler Linux'ta koşuyor; Windows ve macOS desteği yeni, sorun görürsen issue aç.
- **Her sunucuyla çalışır.** OpenAI uyumlu her adres olur. İstersen transformers + LoRA ile sunucusuz da çalışır.
- **Sade web arayüzü.** Bütün ayarlar ve system prompt'lar arayüzden değişir. Tablette de rahat kullanılır.
- **81 otomatik test.** Gerçek model gerekmez, sahte model sunucusuyla uçtan uca test edilir.

---

## İçindekiler
1. [Kurulum](#kurulum)
2. [Hızlı başlangıç](#hızlı-başlangıç)
3. [Kendi modelini eklemek](#kendi-modelini-eklemek)
4. [Çözücü](#çözücü)
5. [Yarışma programlama (LiveCodeBench)](#yarışma-programlama-livecodebench)
6. [Ajan modu](#ajan-modu)
7. [RAG v2](#rag-v2)
8. [Ayarlar](#ayarlar)
9. [Güvenlik](#güvenlik)
10. [Kaynaklar](#kaynaklar)

---

## Kurulum

İki şey lazım: **Python 3.10+** ve modeli çalıştıracak bir **sunucu**. En kolayı Ollama. NVIDIA kartın varsa en hızlısı vLLM.

Aşağıdaki komutlar 7B'lik Qwen2.5-Coder'ı indirip KOD-X'e kaydediyor ve web arayüzünü açıyor. Arayüz açılınca terminalde bir adres yazar, onu tarayıcıda aç.

### Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5-coder:7b

git clone https://github.com/emiryusufozturk/kodx-sandbox
cd kodx-sandbox
python3 -m kodx model-ekle coder --model qwen2.5-coder:7b --url http://localhost:11434/v1 --dusunme yok
python3 -m kodx web
```

### macOS

Homebrew yoksa önce [brew.sh](https://brew.sh) adresindeki tek satırı çalıştır.

```bash
brew install python git ollama
brew services start ollama
ollama pull qwen2.5-coder:7b

git clone https://github.com/emiryusufozturk/kodx-sandbox
cd kodx-sandbox
python3 -m kodx model-ekle coder --model qwen2.5-coder:7b --url http://localhost:11434/v1 --dusunme yok
python3 -m kodx web
```

Mac'te vLLM çalışmıyor, NVIDIA kart istiyor. Ollama ya da LM Studio Apple Silicon'da gayet iyi.

### Windows

**Önerilen: WSL2.** Windows'un içinde Ubuntu çalıştırır, her şey Linux'taki gibi olur (vLLM ve GPU dahil). PowerShell'i yönetici olarak aç:

```powershell
wsl --install
```

Bilgisayarı yeniden başlat, açılan Ubuntu penceresinde yukarıdaki **Linux** adımlarını uygula.

**WSL istemiyorsan doğrudan Windows'ta da çalışır:**

```powershell
winget install Python.Python.3.12
winget install Git.Git
winget install Ollama.Ollama
```

Terminali kapatıp yeniden aç, sonra:

```powershell
ollama pull qwen2.5-coder:7b

git clone https://github.com/emiryusufozturk/kodx-sandbox
cd kodx-sandbox
py -m kodx model-ekle coder --model qwen2.5-coder:7b --url http://localhost:11434/v1 --dusunme yok
py -m kodx web
```

Windows'ta üç şey farklı: süre sınırı CPU yerine duvar saatiyle ölçülür, bellek sınırı ve ağ kapatma yoktur. Güvenmediğin kodu çalıştıracaksan WSL2 ya da `--docker` kullan.

### Colab

Hazır notebook var: **`KODX_Colab.ipynb`**. GPU'da vLLM ya da Ollama açar, modeli kaydeder, web arayüzünü Colab içinde gösterir.

### Diğer sunucular

| Sunucu | Başlatma | `--url` |
|---|---|---|
| vLLM | `vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes` | `http://localhost:8000/v1` |
| Ollama | `ollama serve` + `ollama pull qwen2.5-coder:7b` | `http://localhost:11434/v1` |
| llama.cpp | `llama-server -m model.gguf --port 8080 -c 16384 --parallel 4` | `http://localhost:8080/v1` |
| LM Studio | Developer → Start Server | `http://localhost:1234/v1` |
| Uzak API | DeepSeek, OpenRouter, Together... | sağlayıcının `/v1` adresi |

`kodx` komutunu her yerden çalıştırmak istersen klasörün içinde bir kere `pip install -e .` yap. Sonra `python -m kodx` yerine sadece `kodx` yazarsın.

---

## Hızlı başlangıç

```bash
# web arayüzü (önerilen)
python -m kodx web --kok ~/projelerim

# ya da komut satırı
python -m kodx coz @ornekler/roma_gorev.md --test ornekler/test_roma.py --model coder --efor maksimum
python -m kodx ajan ./projem "parse_date'e ISO 8601 desteği ekle ve test yaz" --model coder
```

Web adresinde bir token var, kimseyle paylaşma. Her çalışma `calismalar/` klasörüne kaydedilir: bütün adaylar, her sürüm, test sonuçları, hata analizleri ve token kullanımı.

---

## Kendi modelini eklemek

Model kaydı, modelin nerede çalıştığını ve nasıl davrandığını tutar. Harness kendini buna göre ayarlar.

| Alan | Ne işe yarar |
|---|---|
| `tip` | `openai` (her sunucu) ya da `transformers` (sunucusuz, Colab GPU) |
| `base_url`, `model` | sunucu adresi ve sunucudaki adı / HF yolu |
| `api_key` | `env:DEGISKEN` yaz, anahtar ortam değişkeninden okunur. Dosyaya düz yazma |
| `lora` | transformers için PEFT adaptör yolu |
| `dusunme` | `var` / `yok` / `otomatik`. Düşünen modele "adım adım düşün" denmez, düşünmeyene kısa bir `Reasoning:` alanı açılır |
| `system_rolu` | `false` ise talimat user mesajına eklenir |
| `native_tools` | ajan OpenAI `tools` alanını kullanır, yoksa `<tool_call>` metin protokolü |
| `max_context` | ajanın bağlam bütçesi, dolunca eski çıktılar sıkıştırılır |
| `extra` | sunucuya olduğu gibi gider: `{"chat_template_kwargs": {"enable_thinking": false}, "top_p": 0.95}` |
| `embed_model`, `rerank_model` | aynı sunucudaki embedding modeli / reranker (`/rerank`) |

```bash
# kendi fine-tune'un vLLM'de LoRA olarak
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --enable-lora --lora-modules coderpro=/yol/lora
python -m kodx model-ekle coder-pro --model coderpro --url http://localhost:8000/v1 --dusunme var

# sunucusuz, süreç içinde (yavaş ama tek satır)
python -m kodx model-ekle coder-pro-hf --tip transformers --model Qwen/Qwen2.5-Coder-7B-Instruct --lora /yol/lora

# uzak API
export DEEPSEEK_API_KEY=...
python -m kodx model-ekle deepseek --model deepseek-chat --url https://api.deepseek.com/v1 --api-key env:DEEPSEEK_API_KEY
```

Arayüzde **Modeller** sekmesinden de eklenir. "Keşfet" sunucudaki modelleri listeler, "Dene" tek bir istekle test eder.

---

## Çözücü

Tek bir kodlama görevini modelin sınırına kadar zorlar.

| # | Adım | Ne yapar | Ayar |
|---|---|---|---|
| 1 | Araştırma | Model kendi sorgularını üretir, RAG'de arar, not çıkarır, eksik kalırsa tekrar arar | `research_rounds` |
| 2 | Plan | Kontrat, kenar durumlar, algoritma, tuzaklar | `plan` |
| 3 | Testler | Seninkiler varsa onlar, yoksa model yazar. Model her beklenen değeri yorumda türetir | `generate_tests` |
| 4 | Aday havuzu | N aday, sadece ilk üretim. Yaklaşımlar farklı: saf (plansız ham cevap, plan yanlışsa sigorta), planlı, basit, alternatif algoritma | `n_candidates`, `aday_havuzu`, `temperatures`, `paralel` |
| 5 | Şüpheli test eleme | Görevin örneklerini geçen adayların çoğunun geçemediği model testleri şüpheli sayılır, skordan ve debug'dan düşülür. Debug'dan önce yapılır ki doğru kod yanlış teste uydurulup bozulmasın | `supheli_eleme`, `supheli_oran` |
| 5b | Saf çapa | Saf aday görevin bütün örneklerini geçiyorsa cevap odur, gerisi çalışmaz. Plan görmüş adayların hataları birbirine benzer, çoğunlukları bağımsız kanıt sayılmaz | `saf_capa` |
| 6 | Debug | Sadece geçemeyenler. Gerçek hata, gelen/beklenen değerler ve çalışma izi (ilk 15 + hatadan önceki son 55 adım). Önceki teşhisler hatırlanır. Bir tur ilerleme olmazsa "farklı algoritmayla baştan yaz" denir. İki aday zaten geçip aynı davranıyorsa bu adım atlanır | `max_fix_rounds`, `izleme`, `pivot`, `patience` |
| 7 | Seçim | Skoru en iyiye yakın adaylar davranışa göre kümelenir: model ayırt edici girdiler yazar, adaylar gerçekten çalıştırılır. Küme ağırlığı üyelerin skor toplamı (CodeT); çoğunluk ya da hakem karar verir | `kumeleme`, `kumeleme_modu`, `kumeleme_esik` |
| 8 | Doğrulama | Eleştirmen model önce analiz yapar sonra karar verir. Bulduğu sorunlar düzeltilir ama test skoru asla düşmez. Adaylar zaten uzlaştıysa atlanır | `verify` |

Aday üst üste `patience` tur ilerlemezse ya da aynı kodu döndürürse bırakılır, hesap yeni adaya harcanır. Sözdizimi hatası sandbox'a gitmeden yakalanır.

Debug'ın gördüğü çalışma izi:
```
EXECUTION TRACE of test_a (line executed → locals that changed after it):
call ikinci_buyuk(xs=[1, 5, 3])
L3   en, ikinci = xs[0], xs[0]   → en=1, ikinci=1
L4   for x in xs[1:]:   → x=5
L5   if x > en:
L6   ikinci = en
L7   en = x   → en=5
L4   for x in xs[1:]:   → x=3
L5   if x > en:
L8   return ikinci
return ikinci_buyuk -> 1
```

### Efor profilleri

| Efor | Aday | Debug | Araştırma | Plan | Doğrula | İz | Kümeleme | Erken dur | RAG LLM adımları |
|---|---|---|---|---|---|---|---|---|---|
| `hizli` | 1 | 2 | 1 | – | – | ✓ | – | ✓ | – |
| `dengeli` | 3 | 3 | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `maksimum` | 6 | 4 | 3 | ✓ | ✓ | ✓ | ✓ | – | ✓ |

`maksimum` erken durmaz, bütün adayları üretir ki kümeleme çalışabilsin.

---

## Yarışma programlama (LiveCodeBench)

`coz(..., gorev_turu="program")` stdin/stdout programlarını, `cagri_hedefi=("Solution", "metod")` LeetCode tarzı sınıf metotlarını çözer. Programlar ayrı süreçte, CPU süresi sınırıyla çalışır (Windows'ta duvar saati). Çıktı karşılaştırması LiveCodeBench değerlendiricisine benzer.

- **Açık testler** (`ornekler=`): görevin kendi örnekleri. Güvenilir test bunlar, saf çapa bunlara bakar.
- **Zorlama testi** (`zorlama_ornegi=`, `zorlama`): model maksimum boyutlu girdi üreten bir program yazar, beklenen çıktı yoktur. Adaylar bununla hız ve çökme için denenir. Örnekleri geçip büyük girdide yavaş kalan aday çapa olamaz.
- **Karmaşıklık odaklı adaylar** (`rekabet=True`): kısıtlardan gereken karmaşıklığı çıkarıp ona uyan en basit algoritmayı yazar.

### Sonuçları tekrar üretmek

`benchmark/kodx_lcb.py` tek dosya, kendi içinde KOD-X'i de taşıyor. Resmi `livecodebench/code_generation_lite` verisini indirir, 2025-01-01 sonrası soruları alır, ham modeli ve KOD-X'i aynı koşullarda ölçer, zorluğa göre rapor ve McNemar testi verir. Gizli testler modele hiç gösterilmez.

Colab (T4 yeter):
```python
from google.colab import drive; drive.mount('/content/drive')
!python /content/drive/MyDrive/kodx_lcb.py --hf-model Qwen/Qwen2.5-Coder-7B-Instruct-AWQ
```

Kendi bilgisayarında, açık bir sunucuyla:
```bash
python benchmark/kodx_lcb.py --url http://localhost:11434/v1 --model-adi-sunucu qwen2.5-coder:7b
```

Sonuçlar ve makale yakında eklenecek.

---

## Ajan modu

Bir proje klasöründe çok adımlı çalışır: plan, keşif, düzenleme, test, düzeltme, bitiş.

| Araç | |
|---|---|
| `list_files`, `read_file`, `grep` | keşif (sayfalı, satır numaralı okuma) |
| `search_code` | RAG v2 ile anlam + anahtar kelime araması (düzenlemeden sonra indeks tazelenir) |
| `edit_file` | tam metin eşleşmesiyle düzenleme. Bulamazsa en yakın metni satır numarasıyla gösterir |
| `write_file` | yeni dosya ya da baştan yazım |
| `run_tests`, `run_python` | projenin geçici kopyasında, sandbox'ta (pytest varsa pytest) |
| `solve_function` | tek fonksiyonu çözücüye verir: plan, test, debug, seçim |
| `finish` | doğrulandıktan sonra bitir |

- **İki protokol.** Native `tools` alanı ya da `<tool_call>{"name": ..., "arguments": ...}</tool_call>`. İkincisi Qwen/Hermes formatı, Qwen ailesi bunu native destek olmadan da üretir. Bozuk JSON onarılmaya çalışılır.
- **Güvenli varsayılan.** Proje bir kopyada düzenlenir. Sonunda diff gösterilir, "Uygula" (ya da `--uygula`) dersen orijinale geçer. Yollar kök klasörün dışına çıkamaz, `.git`'e yazılamaz.
- **Bağlam yönetimi.** Bağlamın %70'i dolunca eski araç çıktıları tek satıra iner. `<think>` blokları geçmişte tutulmaz.
- **Döngü koruması.** Aynı çağrı 3 kez üst üste gelirse model uyarılır. Araç çağırmadan dolanırsa dürtülür, sonra durdurulur.

---

## RAG v2

```
sorgu → multi-query (3 üslup) + HyDE (varsayımsal kod)
      → her sorgu için BM25 (+ embedding varsa dense)
      → Reciprocal Rank Fusion → aday havuzu (30)
      → rerank: LLM listwise ya da /rerank (cross-encoder)
      → MMR (alaka ↔ çeşitlilik)
      → graf genişletme (çağrılan yardımcıların tanımı)
      → çakışan parçaları birleştir → bütçeye paketle
```

- **Sembol farkındalıklı parçalama.** Python `ast` ile: fonksiyon, sınıf, büyük sınıflarda metot metot. C/C++/Java/C#/JS/TS/Go/Rust/Kotlin/PHP/Swift imza kalıbı ve parantez eşlemeyle. Markdown başlıklara göre, notebook'lar hücre hücre.
- **Bağlamsal getirme.** Her parçaya bir bağlam başlığı eklenir (dosya, sınıf, imza, docstring). `--baglam-llm` ile model her parçaya 1-2 cümle bağlam yazar.
- **Koda uygun tokenizer.** `parseConfig` → `parseconfig, parse, config`.
- **Artımlı indeks.** Değişmeyen dosyalar yeniden hesaplanmaz.
- **Ölçülebilir.** `rag-degerlendir` her adımı ayrı koşar, recall@k ve MRR verir.

```bash
python -m kodx indeksle ./projem --embed-model nomic-embed-text --baglam-llm --model coder
python -m kodx ara "retry dekoratörü nerede" --rag kodx_index_projem.json --llm --model coder
python -m kodx rag-degerlendir --rag kodx_index_projem.json --sorular sorular.json --model coder
```

KOD-X'in kendi kodunda sadece BM25 ile: `ornekler/rag_sorular.json` (10 soru), recall@5 %100, MRR 0.53.

---

## Ayarlar

**Arayüzden:** Ayarlar sekmesinde her alan açıklamasıyla, gruplar halinde durur. "Hızlı / Dengeli / Maksimum" düğmeleri formu doldurur, istediğini değiştirip kaydedersin. Her şey `kodx.json`'a yazılır, CLI da aynı dosyayı kullanır.

**System prompt'lar:** Aynı sekmede her prompt'u düzenleyebilir ya da varsayılana döndürebilirsin. Değişenler `kodx_promptlar.json`'a yazılır.

**Dosyadan:** `python -m kodx ornek-ayar` bir `kodx.json` üretir. Öncelik sırası: CLI > kodx.json > efor profili.

Önemli ayarlar: `model`, `base_url`, `effort`, `n_candidates`, `max_fix_rounds`, `paralel`, `izleme`, `kumeleme`, `kumeleme_modu` (`cogunluk|hakem|karma`), `supheli_eleme`, `verify`, `rag_*`, `ajan_max_adim`, `ajan_yerinde`, `sandbox_backend` (`yerel|docker`), `test_timeout`, `memory_mb`, `prompts_file`.

**Modül (eklenti):**
```python
from kodx.modules import Modul, Bulgu

class DonusTipiZorunlu(Modul):
    ad = "donus_tipi"

    def check_code(self, kod, ctx):
        import ast
        eksik = [f.name for f in ast.walk(ast.parse(kod)) if isinstance(f, ast.FunctionDef) and f.returns is None]
        return [Bulgu(True, f"Dönüş tipi eksik: {eksik}")] if eksik else []
```
`"modules": ["sozdizimi", "tehlikeli", "benim_modulum:DonusTipiZorunlu"]`

---

## Güvenlik

- **`yerel` sandbox gerçek izolasyon değil.** Linux ve Mac'te bellek, CPU ve dosya sınırı koyar, Linux'ta `unshare` varsa ağı da kapatır. Kazaları önler, kötü niyeti önlemez. Windows'ta sadece süre sınırı var. `--docker` modunda ağ yok, kök salt okunur, `nobody` kullanıcısı, pid ve bellek sınırı var.
- **Web sunucusu kod çalıştırır.** Sadece `127.0.0.1`'e bağlanır, her istek token ister, ajan ve RAG sadece `--kok` altında çalışır. Dışarı açarsan token'ı kimseyle paylaşma.
- **API anahtarlarını `env:` ile ver.** `kodx_modeller.json` ve `kodx.json` `.gitignore`'da.

---

## Kaynaklar

- S\*: Test Time Scaling for Code Generation (Li vd., 2025, arXiv:2502.14382): ayırt edici girdiler, çalıştırmaya dayalı seçim
- LDB: Debug like a Human (Zhong vd., 2024, arXiv:2402.16906): çalışma iziyle debug
- Contextual Retrieval (Anthropic, 2024): bağlamsal embedding + bağlamsal BM25 + rerank
- CodeT (Chen vd., 2022, arXiv:2207.10397): üretilmiş testlerle çift yönlü uzlaşma
- Reflexion (Shinn vd., 2023, arXiv:2303.11366): önceki denemelerin teşhisini hatırlama
- AlphaCode (Li vd., 2022, arXiv:2203.07814): davranışa göre kümeleme
- HyDE (Gao vd., 2022, arXiv:2212.10496): varsayımsal belgeyle arama
- Reciprocal Rank Fusion (Cormack vd., SIGIR 2009) · MMR (Carbonell & Goldstein, SIGIR 1998)

## Yol haritası
- [ ] C / C++ / JS çalıştırıcıları (gcc, node)
- [ ] Arayüzde canlı model çıktısı (streaming)
- [ ] Kod-X Studio entegrasyonu

## Geliştirme
```bash
pip install pytest
python -m pytest -q tests
```

## License · Lisans

Apache-2.0 © 2026 Emir Yusuf Öztürk. Kullanabilir, değiştirebilir, ticari işte de kullanabilirsin; `LICENSE` ve `NOTICE` dosyalarını koruman ve değiştirdiğin yerleri belirtmen yeterli.
