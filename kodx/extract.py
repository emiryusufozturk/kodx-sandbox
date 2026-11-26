"""Model çıktısından kod, JSON ve araç çağrısı ayıklama. Dağınık formatlara toleranslı."""

from __future__ import annotations

import json
import re

from .llm import strip_think

_KOD_BLOK = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def extract_code(metin: str, dil: str = "python") -> str:
    """En uygun kod bloğunu döndürür: istenen dildeki son blok, yoksa en uzunu.
    Hiç blok yoksa ve metin kod gibiyse metnin kendisi."""
    metin = strip_think(metin)
    bloklar = _KOD_BLOK.findall(metin)
    if not bloklar:
        m = re.search(r"```[ \t]*[\w+-]*[^\n]*\n(.*)$", metin, re.DOTALL)  # kapanmamış blok
        if m:
            return m.group(1).strip()
        return metin.strip()
    uygun = [kod for etiket, kod in bloklar if etiket.lower() in (dil, "py", "python3", "")]
    if uygun:
        return uygun[-1].strip()
    return max((kod for _, kod in bloklar), key=len).strip()


def extract_json(metin: str, varsayilan=None):
    """Metindeki ilk geçerli JSON nesnesini/listesini bulur."""
    metin = strip_think(metin)
    for _, kod in _KOD_BLOK.findall(metin):
        try:
            return json.loads(kod)
        except json.JSONDecodeError:
            pass
    cozucu = json.JSONDecoder()
    for i, ch in enumerate(metin):
        if ch in "[{":
            try:
                nesne, _ = cozucu.raw_decode(metin[i:])
                return nesne
            except json.JSONDecodeError:
                continue
    return varsayilan


def extract_tool_calls(metin: str) -> list[dict]:
    """`<tool_call>{...}</tool_call>` bloklarını ayıklar (Qwen/Hermes formatı).

    Bozuk JSON onarılmaya çalışılır. Olmazsa {"name": "__bozuk__", "raw": ...} döner."""
    metin = strip_think(metin)
    cagrilar = []
    for ham in _TOOL_CALL.findall(metin):
        ham = ham.strip()
        if ham.startswith("```"):
            ham = re.sub(r"^```\w*\n?|```$", "", ham).strip()
        nesne = _json_onar(ham)
        if not isinstance(nesne, dict) or "name" not in nesne:
            cagrilar.append({"name": "__bozuk__", "raw": ham[:500]})
            continue
        argumanlar = nesne.get("arguments", nesne.get("parameters", {}))
        if isinstance(argumanlar, str):
            argumanlar = _json_onar(argumanlar) or {}
        cagrilar.append({"name": str(nesne["name"]), "arguments": argumanlar or {}})
    return cagrilar


def _json_onar(ham: str):
    denemeler = [ham]
    # Kaçırılmamış gerçek satır sonları (modeller kod yazarken sık yapar)
    denemeler.append(_string_ici_satir_sonu_kacir(ham))
    # Sondaki virgüller
    denemeler.append(re.sub(r",\s*([}\]])", r"\1", denemeler[-1]))
    for d in denemeler:
        try:
            return json.loads(d)
        except json.JSONDecodeError:
            continue
    try:
        nesne, _ = json.JSONDecoder().raw_decode(denemeler[-1])
        return nesne
    except json.JSONDecodeError:
        return None


def _string_ici_satir_sonu_kacir(s: str) -> str:
    """JSON string'lerinin içindeki ham \\n ve \\t karakterlerini kaçırır."""
    sonuc, string_ici, kacis = [], False, False
    for ch in s:
        if string_ici:
            if kacis:
                kacis = False
            elif ch == "\\":
                kacis = True
            elif ch == '"':
                string_ici = False
            elif ch == "\n":
                sonuc.append("\\n")
                continue
            elif ch == "\t":
                sonuc.append("\\t")
                continue
        elif ch == '"':
            string_ici = True
        sonuc.append(ch)
    return "".join(sonuc)


def top_level_functions(kod: str) -> list[str]:
    """Koddaki modül seviyesi fonksiyon adları (sırayla)."""
    import ast
    try:
        return [d.name for d in ast.parse(kod).body
                if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))]
    except SyntaxError:
        return []
