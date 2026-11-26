"""Testler için sahte model beyni ve sahte OpenAI uyumlu sunucu."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kodx.prompts import PROMPTS

DOGRU = """```python
def ebob(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a
```"""

BUGLI = """<think>Kolay, mod alırım.</think>
Reasoning:
- tek mod yeter sanırım
```python
def ebob(a, b):
    return a % b
```"""

DUZELTME = """## Root cause
Sadece tek bir mod işlemi yapılıyor; Öklid algoritması döngü gerektirir.

""" + DOGRU

KULLANICI_TESTLERI = """from solution import *
def test_basit(): assert ebob(12, 8) == 4
def test_asal(): assert ebob(7, 13) == 1
def test_sifir(): assert ebob(0, 5) == 5
"""

# Bir test bilerek yanlış: ebob(0, 0) matematikte 0'dır
MODEL_TESTLERI = """```python
from solution import *
def test_basit():
    # 12=2^2*3, 8=2^3 -> 4
    assert ebob(12, 8) == 4
def test_asal(): assert ebob(7, 13) == 1
def test_negatif(): assert ebob(-12, 8) == 4
def test_yanlis(): assert ebob(0, 0) == 1
```"""


def rol(mesajlar) -> str:
    sistem = next((m["content"] for m in mesajlar if m["role"] == "system"), "")
    if not sistem:  # system_as_user: talimat ilk user mesajına gömülü
        sistem = mesajlar[0]["content"] if mesajlar else ""
    if sistem.startswith("You are KOD-X Agent"):
        return "agent"
    for ad, metin in sorted(PROMPTS.items(), key=lambda x: -len(x[1])):
        if sistem == metin or sistem.startswith(metin):
            return ad
    return "?"


class Beyin:
    """Sistem prompt'una göre senaryo cevabı veren sahte model."""

    def __init__(self, coder=None, debugger=None, verifier=None, tests=MODEL_TESTLERI,
                 agent=None, inputs=None, adjudicate=None, rerank=None, zorlama=None):
        self.coder = coder or [BUGLI]
        self.zorlama = zorlama
        self.debugger = debugger or [DUZELTME]
        self.verifier = verifier or ['{"verdict": "PASS", "issues": []}']
        self.tests = tests
        self.agent = agent or ['<tool_call>{"name": "finish", "arguments": {"summary": "bitti"}}</tool_call>']
        self.inputs = inputs or "```python\nINPUTS = [(12, 8), (0, 0), (-4, 6)]\n```"
        self.adjudicate = adjudicate or '{"winner": "A", "reason": "A doğru"}'
        self.rerank = rerank
        self.sayac: dict[str, int] = {}
        self.gorulen: list[tuple[str, float]] = []
        self.mesajlar: dict[str, list] = {}
        self._kilit = threading.Lock()

    def _sirayla(self, liste, ad):
        with self._kilit:
            i = self.sayac.get(ad, 0)
            self.sayac[ad] = i + 1
        return liste[min(i, len(liste) - 1)]

    def __call__(self, mesajlar, sicaklik):
        r = rol(mesajlar)
        with self._kilit:
            self.gorulen.append((r, sicaklik))
            self.mesajlar.setdefault(r, []).append(mesajlar)
        if r == "planner":
            return "1. ebob(a, b) -> int\n2. Kenar: sıfır, negatif\n3. Öklid, O(log n)"
        if r == "test_writer":
            return self.tests
        if r in ("coder", "coder_program"):
            return self._sirayla(self.coder, "coder")
        if r == "zorlama_uretici":
            return self.zorlama or "OK"
        if r == "debugger":
            return self._sirayla(self.debugger, "debugger")
        if r == "verifier":
            return self._sirayla(self.verifier, "verifier")
        if r == "distinguish_inputs":
            return self.inputs
        if r == "adjudicate":
            return self.adjudicate
        if r == "research_queries":
            return '["retry decorator", "http client"]'
        if r == "research_notes":
            return '{"notes": ["utils/retry.py içinde retry(n) dekoratörü var"], "done": true}'
        if r == "rag_multi_query":
            return '["retry", "tekrar deneme dekoratörü", "backoff sleep"]'
        if r == "rag_hyde":
            return "def retry(n=3):\n    '''Hata olursa tekrar dener.'''\n    time.sleep(1)"
        if r == "rag_rerank":
            return self.rerank or "[1, 0]"
        if r == "rag_context":
            return "Bu parça yeniden deneme yardımcılarının parçasıdır."
        if r == "agent":
            return self._sirayla(self.agent, "agent")
        return "OK"


class SahteSunucu:
    """/v1/models, /v1/chat/completions, /v1/embeddings, /v1/rerank sunan mini sunucu.

    native_tools=True ise beyin "agent" rolünde dict dönerse tool_calls olarak yollar.
    """

    def __init__(self, beyin: Beyin, native_tools: bool = False):
        beyin_ = beyin
        self.istekler: list[dict] = []
        istekler = self.istekler

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, veri, kod=200):
                govde = json.dumps(veri).encode()
                self.send_response(kod)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(govde)))
                self.end_headers()
                self.wfile.write(govde)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._json({"data": [{"id": "qwen-sahte:7b"}, {"id": "deepseek-sahte:6.7b"}]})
                else:
                    self._json({"error": "yok"}, 404)

            def do_POST(self):
                uzunluk = int(self.headers.get("Content-Length", 0))
                istek = json.loads(self.rfile.read(uzunluk))
                istekler.append(istek)
                if self.path == "/v1/chat/completions":
                    cevap = beyin_(istek["messages"], istek.get("temperature", 0.2))
                    if isinstance(cevap, dict):  # native tool çağrısı
                        mesaj = {"role": "assistant", "content": cevap.get("content", ""),
                                 "tool_calls": [{"id": f"c{len(istekler)}", "type": "function",
                                                 "function": {"name": cevap["name"],
                                                              "arguments": json.dumps(cevap["arguments"])}}]}
                    else:
                        mesaj = {"role": "assistant", "content": cevap}
                    self._json({"choices": [{"message": mesaj, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
                elif self.path == "/v1/embeddings":
                    girdiler = istek["input"]
                    self._json({"data": [{"index": i, "embedding": [float(len(g) % 7), 1.0, float("retry" in g)]}
                                         for i, g in enumerate(girdiler)]})
                elif self.path == "/v1/rerank":
                    docs = istek["documents"]
                    self._json({"results": [{"index": i, "relevance_score": float("retry" in d)}
                                            for i, d in enumerate(docs)]})
                else:
                    self._json({"error": "yok"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def kapat(self):
        self.httpd.shutdown()
