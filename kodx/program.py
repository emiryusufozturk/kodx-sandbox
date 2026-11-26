"""Program (stdin/stdout) ve LeetCode tarzı sınıf metodu görevleri için testler.

Programlar ayrı süreçte koşar. Linux/Mac'te süre CPU zamanıyla ölçülür, Windows'ta
duvar saatiyle. Çıktı karşılaştırması LiveCodeBench'teki gibi.
"""

from __future__ import annotations

import json

ISARET = "@@KODX_CAGRI@@"

# Test dosyasının başına konan yardımcılar (sandbox içinde çalışır; kodx'u içe aktarmaz)
YARDIMCI = r'''
import json as _json, os as _os, subprocess as _sp, sys as _sys, time as _time
from decimal import Decimal as _Decimal, InvalidOperation as _InvalidOperation
_BURADA = _os.path.dirname(_os.path.abspath(__file__))


def _kisa(m, n=400):
    m = m if isinstance(m, str) else repr(m)
    return m if len(m) <= n else m[:n] + "... (%d karakter)" % len(m)


def _kodx_kos(dosya, girdi, sure, argv=()):
    """Alt süreçte çalıştırır: (durum, stdout, stderr, süre). durum: ok | hata | sure"""
    try:
        import resource
    except ImportError:  # Windows
        resource = None
    cpu_ile = resource is not None and _os.environ.get("KODX_DUVAR_SAATI") != "1"
    komut = [_sys.executable, _os.path.join(_BURADA, dosya), *argv]
    ortam = dict(_os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if cpu_ile:
        def _sinir():
            s = max(1, int(sure + 0.999)) + 1
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (s, s + 1))
            except (ValueError, OSError):
                pass

        once = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            p = _sp.run(komut, input=girdi.encode("utf-8"), stdout=_sp.PIPE, stderr=_sp.PIPE, env=ortam,
                        timeout=sure * 4 + 5, preexec_fn=_sinir, cwd=_BURADA)
        except _sp.TimeoutExpired:
            return "sure", "", "", float("inf")
        sonra = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (sonra.ru_utime + sonra.ru_stime) - (once.ru_utime + once.ru_stime)
    else:  # CPU ölçülemiyor, duvar saati
        t0 = _time.perf_counter()
        try:
            p = _sp.run(komut, input=girdi.encode("utf-8"), stdout=_sp.PIPE, stderr=_sp.PIPE, env=ortam,
                        timeout=sure + 1, cwd=_BURADA)
        except _sp.TimeoutExpired:
            return "sure", "", "", _time.perf_counter() - t0
        cpu = _time.perf_counter() - t0
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    if cpu > sure or p.returncode == -24:  # -24: SIGXCPU (CPU sınırı)
        return "sure", out, err, cpu
    if p.returncode != 0:
        return "hata", out, err, cpu
    return "ok", out, err, cpu


def _kodx_satirlar(m):
    return [s.strip() for s in m.strip().split("\n")]


def _kodx_stdin_esit(gelen, beklenen):
    a, b = _kodx_satirlar(gelen), _kodx_satirlar(beklenen)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if [_Decimal(t) for t in x.split()] != [_Decimal(t) for t in y.split()]:
                return False
        except (_InvalidOperation, ValueError):
            return False
    return True


def _kodx_listele(x):
    if isinstance(x, (list, tuple)):
        return [_kodx_listele(y) for y in x]
    return x


def _kodx_cagri_esit(gelen, beklenen):
    return _kodx_listele(gelen) == _kodx_listele(beklenen)


def _kodx_stdin_testi(girdi, beklenen, sure):
    durum, out, err, cpu = _kodx_kos("program.py", girdi, sure)
    if durum == "sure":
        raise AssertionError("SÜRE SINIRI: %.1f sn CPU (sınır %.1f sn)\ngirdi: %s" % (cpu, sure, _kisa(girdi)))
    if durum == "hata":
        raise AssertionError("ÇALIŞMA HATASI:\n%s\ngirdi: %s" % (err[-1500:], _kisa(girdi)))
    assert _kodx_stdin_esit(out, beklenen), "YANLIŞ CEVAP\ngirdi: %s\ngelen: %s\nbeklenen: %s" % (
        _kisa(girdi), _kisa(out), _kisa(beklenen))


def _kodx_zorlama_girdisi():
    durum, girdi, err, _ = _kodx_kos("_kodx_zorlama.py", "", 10.0)
    if durum != "ok" or not girdi.strip() or len(girdi) > 30_000_000:
        raise AssertionError("ÜRETİCİ HATASI: zorlama girdisi üretilemedi (%s)\n%s" % (durum, err[-500:]))
    return girdi
'''


def _python_literali(json_metni: str):
    return repr(json.loads(json_metni))


def stdin_ornek_testleri(ornekler: list[tuple[str, str]], sure: float) -> str:
    """(girdi, beklenen çıktı) çiftlerinden test dosyası."""
    govde = [YARDIMCI]
    for n, (girdi, cikti) in enumerate(ornekler, 1):
        govde.append(f"def test_ornek_{n}():\n    _kodx_stdin_testi({girdi!r}, {cikti!r}, {sure!r})\n")
    return "\n".join(govde)


def cagri_argumanlari(girdi: str) -> list:
    return [json.loads(s) for s in girdi.split("\n") if s.strip()]


def cagri_ornek_testleri(ornekler: list[tuple[str, str]], metod: str, sinif: str = "Solution") -> str:
    """LeetCode tarzı: girdi satır başına bir JSON argüman, çıktı JSON. Çağrı süreç içinde
    yapılır (çalışma izi çıkabilsin); süre sınırı sandbox'ın test süresi."""
    govde = ["from solution import *", YARDIMCI]
    for n, (girdi, cikti) in enumerate(ornekler, 1):
        args = repr(cagri_argumanlari(girdi))
        beklenen = _python_literali(cikti)
        govde.append(
            f"def test_ornek_{n}():\n"
            f"    args = {args}\n"
            f"    beklenen = {beklenen}\n"
            f"    gelen = {sinif}().{metod}(*args)\n"
            f"    assert _kodx_cagri_esit(gelen, beklenen), \"YANLIŞ CEVAP\\nargümanlar: %s\\ngelen: %s\\n"
            f"beklenen: %s\" % (_kisa(args), _kisa(gelen), _kisa(beklenen))\n")
    return "\n".join(govde)


def zorlama_testi(tur: str, sure: float, metod: str | None = None, sinif: str = "Solution") -> str:
    """Maksimum boyutlu girdiyle hız/çökme testi (beklenen çıktı yok). _kodx_zorlama.py ek dosyası
    girdiyi üretir; test dosyasında YARDIMCI bulunmalı."""
    if tur == "program":
        return (
            "def test_zorlama():\n"
            "    girdi = _kodx_zorlama_girdisi()\n"
            f"    durum, out, err, cpu = _kodx_kos('program.py', girdi, {sure!r})\n"
            "    if durum == 'sure':\n"
            f"        raise AssertionError('SÜRE SINIRI (maksimum boyutlu girdi): %.1f sn CPU, sınır {sure} sn. '\n"
            "                             'Algoritma kısıtlar için çok yavaş; daha düşük karmaşıklık gerekli.' % cpu)\n"
            "    if durum == 'hata':\n"
            "        raise AssertionError('ÇALIŞMA HATASI (maksimum boyutlu girdi):\\n' + err[-1500:])\n")
    return (
        "def test_zorlama():\n"
        "    metin = _kodx_zorlama_girdisi()\n"
        "    try:\n"
        "        args = [_json.loads(s) for s in metin.split('\\n') if s.strip()]\n"
        "    except ValueError as e:\n"
        "        raise AssertionError('ÜRETİCİ HATASI: girdi JSON değil: %s' % e)\n"
        "    t0 = _time.process_time()\n"
        f"    {sinif}().{metod}(*args)\n"
        "    cpu = _time.process_time() - t0\n"
        f"    if cpu > {sure!r}:\n"
        f"        raise AssertionError('SÜRE SINIRI (maksimum boyutlu girdi): %.1f sn CPU, sınır {sure} sn. '\n"
        "                             'Algoritma kısıtlar için çok yavaş; daha düşük karmaşıklık gerekli.' % cpu)\n")


CAGRI_KOSUCU = r'''
import json, os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SURE, METOD, SINIF = float(sys.argv[1]), sys.argv[2], sys.argv[3]
ISARET = "@@KODX_CAGRI@@"


class _Zaman(BaseException):
    pass


def _h(*a):
    raise _Zaman()


def _listele(x):
    return [_listele(y) for y in x] if isinstance(x, (list, tuple)) else x


def bitir(**k):
    sys.stdout.write("\n" + ISARET + json.dumps(k) + "\n")
    sys.stdout.flush()
    os._exit(0)


# Linux/Mac: CPU zamanlayıcı. Windows: duvar saatiyle kesen iş parçacığı.
if hasattr(signal, "SIGPROF") and os.environ.get("KODX_DUVAR_SAATI") != "1":
    signal.signal(signal.SIGPROF, _h)

    def kur(sn):
        signal.setitimer(signal.ITIMER_PROF, sn)
else:
    import _thread, threading
    signal.signal(signal.SIGINT, _h)
    _saat = [None]

    def kur(sn):
        if _saat[0] is not None:
            _saat[0].cancel()
            _saat[0] = None
        if sn > 0:
            _saat[0] = threading.Timer(sn * 2 + 1, _thread.interrupt_main)
            _saat[0].daemon = True
            _saat[0].start()

try:
    import solution
    sinif = getattr(solution, SINIF)
except BaseException as e:
    bitir(ok=False, i=-1, neden="YÜKLEME HATASI: %r" % (e,))
testler = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kodx_gizli.json"), encoding="utf-8"))
for i, t in enumerate(testler):
    args = [json.loads(s) for s in t["input"].split("\n") if s.strip()]
    beklenen = json.loads(t["output"])
    t0 = time.process_time()
    kur(SURE)
    try:
        gelen = getattr(sinif(), METOD)(*args)
    except _Zaman:
        bitir(ok=False, i=i, neden="SÜRE SINIRI")
    except BaseException as e:
        kur(0)
        bitir(ok=False, i=i, neden="ÇALIŞMA HATASI: %r" % (e,))
    kur(0)
    if time.process_time() - t0 > SURE:
        bitir(ok=False, i=i, neden="SÜRE SINIRI")
    if _listele(gelen) != _listele(beklenen):
        bitir(ok=False, i=i, neden="YANLIŞ CEVAP")
bitir(ok=True, n=len(testler))
'''


def gizli_test(tur: str, testler: list[dict], sure: float, metod: str | None = None,
               sinif: str = "Solution") -> tuple[str, dict[str, str]]:
    """Puanlama: tüm testler, ilk hatada dur. (test dosyası, ek dosyalar)."""
    ek = {"_kodx_gizli.json": json.dumps(testler, ensure_ascii=False)}
    if tur == "program":
        kod = YARDIMCI + (
            "\n\ndef test_gizli():\n"
            "    testler = _json.load(open(_os.path.join(_BURADA, '_kodx_gizli.json'), encoding='utf-8'))\n"
            "    for t in testler:\n"
            f"        _kodx_stdin_testi(t['input'], t['output'], {sure!r})\n")
        return kod, ek
    ek["_kodx_cagri_kosucu.py"] = CAGRI_KOSUCU
    toplam = min(900.0, sure * len(testler) + 30)
    kod = YARDIMCI + (
        "\n\ndef test_gizli():\n"
        f"    durum, out, err, cpu = _kodx_kos('_kodx_cagri_kosucu.py', '', {toplam!r},\n"
        f"                                     ({str(sure)!r}, {metod!r}, {sinif!r}))\n"
        f"    satir = [s for s in out.splitlines() if s.startswith({ISARET!r})]\n"
        "    assert satir, 'koşucu sonuç vermedi (%s): %s' % (durum, err[-800:])\n"
        f"    r = _json.loads(satir[-1][{len(ISARET)}:])\n"
        "    assert r['ok'], 'test %s: %s' % (r.get('i'), r.get('neden'))\n")
    return kod, ek
