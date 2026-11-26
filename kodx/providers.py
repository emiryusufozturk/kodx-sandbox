"""Model kayıtları.

Her kayıt modelin nerede çalıştığını ve nasıl davrandığını tutar (düşünüyor mu,
system rolünü seviyor mu, native tools var mı). Kayıtlar kodx_modeller.json'da.
API anahtarı dosyaya yazılmaz: "env:DEGISKEN" şeklinde verilir.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .llm import LLM, Cevap, LLMHatasi

VARSAYILAN_DOSYA = "kodx_modeller.json"


@dataclass
class ModelKaydi:
    ad: str                                  # senin verdiğin isim: "coder-pro-v1"
    tip: str = "openai"                      # openai | transformers
    base_url: str = "http://localhost:11434/v1"
    model: str = ""                          # sunucudaki ad ya da HF yolu
    api_key: str = ""                        # "env:DEGISKEN" önerilir
    lora: str | None = None                  # transformers: PEFT adaptör yolu
    dusunme: str = "otomatik"                # var | yok | otomatik (<think> üretiyor mu)
    system_rolu: bool = True                 # False: system -> user mesajına gömülür
    native_tools: bool = False               # OpenAI "tools" alanını destekliyor mu
    max_context: int = 16384                 # ajanın bağlam bütçesi
    max_tokens: int = 4096
    sicaklik: float = 0.2
    extra: dict = field(default_factory=dict)  # sunucuya aynen gider
    embed_model: str | None = None           # aynı sunucudaki embedding modeli
    rerank_model: str | None = None          # aynı sunucudaki reranker (/rerank)
    notlar: str = ""

    def __post_init__(self):
        if not self.model:
            self.model = self.ad
        if self.tip not in ("openai", "transformers"):
            raise ValueError(f"Bilinmeyen tip: {self.tip}")
        if self.dusunme not in ("var", "yok", "otomatik"):
            raise ValueError("dusunme: var | yok | otomatik")

    def dusunuyor_mu(self) -> bool:
        if self.dusunme != "otomatik":
            return self.dusunme == "var"
        ad = self.model.lower()
        # İsimden tahmin; emin değilsen kayıtta açıkça belirt.
        return any(k in ad for k in ("r1", "qwq", "think", "qwen3", "reason", "magistral"))

    def gercek_api_key(self) -> str:
        k = self.api_key or ""
        if k.startswith("env:"):
            return os.environ.get(k[4:], "")
        return k or os.environ.get("KODX_API_KEY", "kodx")

    def guvenli_dict(self) -> dict:
        d = asdict(self)
        if d["api_key"] and not d["api_key"].startswith("env:"):
            d["api_key"] = "***"
        return d


class ModelKayitlari:
    def __init__(self, dosya: str | None = None):
        self.dosya = Path(dosya or os.environ.get("KODX_MODELLER", VARSAYILAN_DOSYA))
        self._kilit = threading.Lock()

    def _oku(self) -> dict[str, ModelKaydi]:
        if not self.dosya.is_file():
            return {}
        veri = json.loads(self.dosya.read_text(encoding="utf-8"))
        gecerli = {f.name for f in fields(ModelKaydi)}
        return {d["ad"]: ModelKaydi(**{k: v for k, v in d.items() if k in gecerli})
                for d in veri.get("modeller", [])}

    def _yaz(self, kayitlar: dict[str, ModelKaydi]):
        veri = {"modeller": [asdict(k) for k in kayitlar.values()]}
        self.dosya.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")

    def listele(self) -> list[ModelKaydi]:
        with self._kilit:
            return list(self._oku().values())

    def al(self, ad: str) -> ModelKaydi:
        with self._kilit:
            kayitlar = self._oku()
        if ad not in kayitlar:
            raise KeyError(f"Kayıtlı model yok: {ad}. Kayıtlılar: {', '.join(kayitlar) or '(boş)'}")
        return kayitlar[ad]

    def var_mi(self, ad: str) -> bool:
        with self._kilit:
            return ad in self._oku()

    def ekle(self, kayit: ModelKaydi, ustune_yaz: bool = True) -> ModelKaydi:
        with self._kilit:
            kayitlar = self._oku()
            if kayit.ad in kayitlar and not ustune_yaz:
                raise ValueError(f"{kayit.ad} zaten kayıtlı")
            eski = kayitlar.get(kayit.ad)
            # Arayüzden '***' gelirse eski anahtarı koru
            if eski and kayit.api_key == "***":
                kayit.api_key = eski.api_key
            kayitlar[kayit.ad] = kayit
            self._yaz(kayitlar)
        return kayit

    def sil(self, ad: str) -> None:
        with self._kilit:
            kayitlar = self._oku()
            kayitlar.pop(ad, None)
            self._yaz(kayitlar)


def kayit_sozlukten(d: dict) -> ModelKaydi:
    gecerli = {f.name for f in fields(ModelKaydi)}
    bilinmeyen = set(d) - gecerli
    if bilinmeyen:
        raise ValueError(f"Bilinmeyen alanlar: {sorted(bilinmeyen)}")
    return ModelKaydi(**d)


def llm_olustur(kayit: ModelKaydi) -> LLM:
    if kayit.tip == "transformers":
        return TransformersLLM.al(kayit)
    return LLM(model=kayit.model, base_url=kayit.base_url, api_key=kayit.gercek_api_key(),
               temperature=kayit.sicaklik, max_tokens=kayit.max_tokens,
               system_as_user=not kayit.system_rolu, extra=dict(kayit.extra))


# ----------------------------------------------------------------------
# Süreç içi Hugging Face modeli (Colab)
# ----------------------------------------------------------------------
class TransformersLLM(LLM):
    """transformers ile süreç içinde üretim (LoRA için peft).

    Model bir kere yüklenir, üretim sırayla yapılır. Hız lazımsa vLLM kullan."""

    _onbellek: dict[tuple, "TransformersLLM"] = {}
    _genel_kilit = threading.Lock()

    @classmethod
    def al(cls, kayit: ModelKaydi) -> "TransformersLLM":
        anahtar = (kayit.model, kayit.lora)
        with cls._genel_kilit:
            if anahtar not in cls._onbellek:
                cls._onbellek[anahtar] = cls(kayit)
            return cls._onbellek[anahtar]

    def __init__(self, kayit: ModelKaydi):
        super().__init__(model=kayit.model, base_url="transformers://yerel",
                         temperature=kayit.sicaklik, max_tokens=kayit.max_tokens,
                         system_as_user=not kayit.system_rolu, extra=dict(kayit.extra))
        self.kayit = kayit
        self._uretim_kilidi = threading.Lock()
        self._model = self._tok = None

    def _yukle(self):
        if self._model is not None:
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise LLMHatasi("transformers sağlayıcısı için: pip install torch transformers accelerate"
                            " (LoRA için ayrıca peft)") from e
        self._tok = AutoTokenizer.from_pretrained(self.kayit.model)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.kayit.model, torch_dtype="auto", device_map="auto")
        if self.kayit.lora:
            try:
                from peft import PeftModel
            except ImportError as e:
                raise LLMHatasi("LoRA için: pip install peft") from e
            self._model = PeftModel.from_pretrained(self._model, self.kayit.lora)
        self._model.eval()

    def complete(self, mesajlar, temperature=None, max_tokens=None, tools=None):
        self._iptal_kontrol()
        import torch
        from .llm import _system_to_user
        self._yukle()
        if self.system_as_user:
            mesajlar = _system_to_user(mesajlar)
        sablon_ek = dict(self.extra.get("chat_template_kwargs", {}))
        girdi = self._tok.apply_chat_template(
            mesajlar, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, **sablon_ek).to(self._model.device)
        t = self.temperature if temperature is None else temperature
        ayar = dict(max_new_tokens=max_tokens or self.max_tokens,
                    pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id)
        if t and t > 0:
            ayar.update(do_sample=True, temperature=t, top_p=self.extra.get("top_p", 0.95))
        else:
            ayar.update(do_sample=False)
        with self._uretim_kilidi, torch.no_grad():
            cikti = self._model.generate(**girdi, **ayar)
        yeni = cikti[0][girdi["input_ids"].shape[1]:]
        metin = self._tok.decode(yeni, skip_special_tokens=True)
        with self._kilit:
            self.calls += 1
            self.prompt_tokens += int(girdi["input_ids"].shape[1])
            self.completion_tokens += int(len(yeni))
        return Cevap(content=metin)

    def list_models(self):
        return [self.kayit.ad]

    def embed(self, metinler, model):
        raise LLMHatasi("transformers sağlayıcısında embedding yok; embed_model için ayrı bir "
                        "OpenAI uyumlu sunucu (ör. Ollama nomic-embed-text) kullan.")
