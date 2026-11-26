"""OpenAI uyumlu sunucular için istemci (Ollama, llama.cpp, LM Studio, vLLM, uzak API'ler).

Sadece stdlib. Thread-safe, paralel aday üretiminde aynı nesne kullanılabilir.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

Mesajlar = list[dict]

_THINK_BLOK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(metin: str) -> str:
    """<think>...</think> kısmını atar. Açılış etiketi yutulmuşsa son </think> sonrasını alır."""
    if not metin:
        return ""
    temiz = _THINK_BLOK.sub("", metin)
    if "</think>" in temiz.lower():
        temiz = re.split(r"</think>", temiz, flags=re.IGNORECASE)[-1]
    if "<think>" in temiz.lower():  # yarıda kesilmiş düşünce
        temiz = re.split(r"<think>", temiz, flags=re.IGNORECASE)[0]
    return temiz.strip()


def _baglam_hatasi_mi(metin: str) -> bool:
    m = metin.lower()
    return "context length" in m or "maximum context" in m or ("max_tokens" in m and "too large" in m) \
        or "max_completion_tokens" in m or "prompt is too long" in m


def _baglam_duzelt(hata: str, govde: dict) -> dict | None:
    """Bağlam taşmasında yeniden denenecek istek gövdesi (yoksa None)."""
    if not _baglam_hatasi_mi(hata):
        return None
    m = hata.lower()
    mevcut = int(govde.get("max_tokens") or 1024)
    yeni = dict(govde, messages=[dict(x) for x in govde["messages"]])
    bag = re.search(r"maximum context length is (\d+)", m)
    girdi = (re.search(r"\((\d+) in the messages", m) or re.search(r"your request has (\d+) input", m)
             or re.search(r"(\d+) input tokens", m) or re.search(r"(\d+) prompt tokens", m))
    if not (bag and girdi):
        yeni["max_tokens"] = max(256, mevcut // 2)
        return yeni if yeni["max_tokens"] < mevcut else None
    sinir, giren = int(bag.group(1)), int(girdi.group(1))
    kalan = sinir - giren - 16
    if kalan >= 512:
        yeni["max_tokens"] = min(mevcut, kalan)
        return yeni
    # Prompt'un kendisi bağlamı dolduruyor: en uzun mesajı ortadan kısalt, 1024 token cevap payı bırak
    metinler = [str(x.get("content") or "") for x in yeni["messages"]]
    toplam = sum(len(t) for t in metinler) or 1
    oran = toplam / max(1, giren)                       # karakter / token
    kes = int((giren - (sinir - 1024 - 64)) * oran * 1.15)
    i = max(range(len(metinler)), key=lambda j: len(metinler[j]))
    if kes <= 0 or len(metinler[i]) <= kes + 400:
        return None
    yarim = (len(metinler[i]) - kes) // 2
    yeni["messages"][i]["content"] = (metinler[i][:yarim] + "\n\n...[bağlam sınırı: burası kısaltıldı]...\n\n"
                                      + metinler[i][-yarim:])
    yeni["max_tokens"] = min(mevcut, 1024)
    return yeni


class LLMHatasi(RuntimeError):
    pass


class BaglamHatasi(LLMHatasi):
    """İstek, kısaltmaya rağmen modelin bağlam penceresine sığmadı (sunucu sağlam, istek büyük)."""


class Iptal(Exception):
    """Kullanıcı işi durdurdu."""


@dataclass
class Cevap:
    """Ham model cevabı (araç çağrıları dahil)."""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = ""


@dataclass
class LLM:
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "kodx"            # yerel sunucular genelde umursamaz
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout: float = 600.0           # yerel modeller yavaş olabilir
    system_as_user: bool = False     # system rolünü sevmeyen modeller için
    retries: int = 2
    extra: dict = field(default_factory=dict)  # top_p, chat_template_kwargs, num_ctx...
    # --- istatistik (araştırma için: hangi teknik kaç token yiyor) ---
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    iptal: threading.Event | None = field(default=None, repr=False)

    def __post_init__(self):
        self._kilit = threading.Lock()

    # --- düşük seviye ---------------------------------------------------
    def _istek(self, yol: str, govde: dict | None = None, method: str = "POST") -> dict:
        url = self.base_url.rstrip("/") + yol
        veri = json.dumps(govde).encode() if govde is not None else None
        req = urllib.request.Request(
            url, data=veri, method=method,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        son_hata: Exception | None = None
        for deneme in range(self.retries + 1):
            self._iptal_kontrol()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                govde_txt = e.read().decode("utf-8", "replace")[:500]
                if e.code in (429, 502, 503) and deneme < self.retries:
                    son_hata = e
                    time.sleep(2.0 * (deneme + 1))
                    continue
                raise LLMHatasi(f"HTTP {e.code} {url}: {govde_txt}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                son_hata = e
                time.sleep(1.5 * (deneme + 1))
        raise LLMHatasi(f"Sunucuya ulaşılamadı ({url}): {son_hata}")

    def _iptal_kontrol(self):
        if self.iptal is not None and self.iptal.is_set():
            raise Iptal()

    def _say(self, cevap: dict):
        kullanim = cevap.get("usage") or {}
        with self._kilit:
            self.calls += 1
            self.prompt_tokens += int(kullanim.get("prompt_tokens") or 0)
            self.completion_tokens += int(kullanim.get("completion_tokens") or 0)

    # --- yüksek seviye --------------------------------------------------
    def complete(self, mesajlar: Mesajlar, temperature: float | None = None,
                 max_tokens: int | None = None, tools: list[dict] | None = None) -> Cevap:
        """Tam cevap: metin + (varsa) yerel araç çağrıları."""
        self._iptal_kontrol()
        if self.system_as_user:
            mesajlar = _system_to_user(mesajlar)
        govde = {
            "model": self.model,
            "messages": mesajlar,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": False,
            **self.extra,
        }
        if tools:
            govde["tools"] = tools
        try:
            cevap = self._istek("/chat/completions", govde)
        except LLMHatasi as e:
            # Bağlam aşılırsa: önce max_tokens küçültülür, yetmezse en uzun mesaj ortadan
            # kısaltılır. O da olmazsa BaglamHatasi.
            duzeltme = _baglam_duzelt(str(e), govde)
            if duzeltme is None:
                if _baglam_hatasi_mi(str(e)):
                    raise BaglamHatasi(str(e)) from e
                raise
            try:
                cevap = self._istek("/chat/completions", duzeltme)
            except LLMHatasi as e2:
                if _baglam_hatasi_mi(str(e2)):
                    raise BaglamHatasi(str(e2)) from e2
                raise
        self._say(cevap)
        try:
            secim = cevap["choices"][0]
            mesaj = secim["message"]
        except (KeyError, IndexError) as e:
            raise LLMHatasi(f"Beklenmeyen cevap: {str(cevap)[:300]}") from e
        return Cevap(content=mesaj.get("content") or "",
                     tool_calls=mesaj.get("tool_calls") or [],
                     finish_reason=secim.get("finish_reason") or "")

    def chat(self, mesajlar: Mesajlar, temperature: float | None = None,
             max_tokens: int | None = None) -> str:
        """Ham metin cevabı (<think> dahil). Temizlemek için strip_think."""
        return self.complete(mesajlar, temperature, max_tokens).content

    def ask(self, system: str, user: str, temperature: float | None = None,
            max_tokens: int | None = None) -> str:
        """Tek atımlık soru; <think> temizlenmiş cevap döner."""
        ham = self.chat([{"role": "system", "content": system},
                         {"role": "user", "content": user}],
                        temperature=temperature, max_tokens=max_tokens)
        return strip_think(ham)

    def list_models(self) -> list[str]:
        cevap = self._istek("/models", method="GET")
        return sorted(m["id"] for m in cevap.get("data", []))

    def embed(self, metinler: list[str], model: str) -> list[list[float]]:
        cevap = self._istek("/embeddings", {"model": model, "input": metinler})
        return [d["embedding"] for d in sorted(cevap["data"], key=lambda d: d.get("index", 0))]

    def rerank(self, sorgu: str, belgeler: list[str], model: str) -> list[float]:
        """llama.cpp / vLLM / TEI'nin /rerank uç noktası (cross-encoder)."""
        cevap = self._istek("/rerank", {"model": model, "query": sorgu, "documents": belgeler})
        skor = [0.0] * len(belgeler)
        for r in cevap.get("results", []):
            skor[r["index"]] = float(r.get("relevance_score", r.get("score", 0.0)))
        return skor

    def kullanim(self) -> dict:
        return {"cagri": self.calls, "prompt_token": self.prompt_tokens,
                "uretim_token": self.completion_tokens}


def _system_to_user(mesajlar: Mesajlar) -> Mesajlar:
    sistem = "\n\n".join(m["content"] for m in mesajlar if m["role"] == "system")
    geri = [m for m in mesajlar if m["role"] != "system"]
    if sistem and geri and geri[0]["role"] == "user":
        geri[0] = {"role": "user", "content": f"{sistem}\n\n---\n\n{geri[0]['content']}"}
    return geri


class ScriptedLLM(LLM):
    """Testler için sahte model. `cevapla(mesajlar, temperature) -> str` verilir."""

    def __init__(self, cevapla: Callable[[Mesajlar, float], str]):
        super().__init__(model="sahte-model", base_url="http://sahte")
        self._cevapla = cevapla

    def complete(self, mesajlar, temperature=None, max_tokens=None, tools=None):
        self._iptal_kontrol()
        with self._kilit:
            self.calls += 1
        t = self.temperature if temperature is None else temperature
        return Cevap(content=self._cevapla(mesajlar, t))

    def list_models(self):
        return ["sahte-model"]
