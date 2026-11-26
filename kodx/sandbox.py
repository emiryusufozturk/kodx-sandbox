"""Model kodunu ayrı süreçte çalıştırır.

run: test_* fonksiyonlarını süreli koşar, istenirse ilk hatada çalışma izi çıkarır.
call: fonksiyonu girdilerle çağırır (adayları kümelemek için).
run_project: projenin geçici kopyasında komut çalıştırır.

"yerel" gerçek izolasyon değil, kazaları önler. Güvenmediğin kod için "docker".
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

try:  # Windows'ta yok
    import resource
except ImportError:  # pragma: no cover
    resource = None

ISARET = "@@KODX@@"
MAKS_CIKTI = 20_000

# Aynı anda en fazla CPU sayısı kadar sandbox, fazlası sırada bekler
ESZAMANLI = int(os.environ.get("KODX_SANDBOX_ESZAMANLI", "0")) or max(1, os.cpu_count() or 2)
_kuyruk = threading.BoundedSemaphore(ESZAMANLI)

# Sandbox içinde çalışan koşucu. Kendi başına, sadece stdlib.
RUNNER = r'''
import ast, collections, contextlib, copy, inspect, io, json, linecache, operator, os, reprlib, signal, sys, time, traceback, types
KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
ISARET = "@@KODX@@"
MOD = sys.argv[1] if len(sys.argv) > 1 else "test"
TEST_SURESI = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
EK = sys.argv[3] if len(sys.argv) > 3 else ""
sonuc = {"import_error": None, "tests": []}

def bitir():
    veri = json.dumps(sonuc).replace(json.dumps(KLASOR + os.sep)[1:-1], "")
    sys.__stdout__.write("\n" + ISARET + veri + "\n")
    sys.__stdout__.flush()
    os._exit(0)

class Zaman(Exception):
    pass

def _alarm(*_):
    raise Zaman()

# Linux/Mac: süre CPU zamanıyla ölçülür, makine meşgulken doğru kod cezalanmaz.
# Windows: sinyal yok, duvar saatiyle bekleyen bir iş parçacığı ana akışı keser.
DUVAR = os.environ.get("KODX_DUVAR_SAATI") == "1"
if not DUVAR and hasattr(signal, "ITIMER_PROF") and hasattr(signal, "SIGPROF"):
    ZAMANLAYICI, TIMER, SINYAL = "cpu", signal.ITIMER_PROF, signal.SIGPROF
    signal.signal(SINYAL, _alarm)
elif hasattr(signal, "SIGINT"):
    import _thread, threading
    ZAMANLAYICI, _saat = "duvar", [None]
    signal.signal(signal.SIGINT, _alarm)
else:
    ZAMANLAYICI = None

def sure(sn):
    if ZAMANLAYICI == "cpu":
        signal.setitimer(TIMER, sn)
    elif ZAMANLAYICI == "duvar":
        if _saat[0] is not None:
            _saat[0].cancel()
            _saat[0] = None
        if sn > 0:  # duvar saati daha oynak, payı geniş tut
            _saat[0] = threading.Timer(sn * 2 + 1, _thread.interrupt_main)
            _saat[0].daemon = True
            _saat[0].start()

def kisa(x, n=300):
    try:
        r = repr(x)
    except Exception as e:
        r = "<repr hatası: %s>" % e
    return r if len(r) <= n else r[:n] + "..."

def iz(e, tb):
    return "".join(traceback.format_exception(type(e), e, tb.tb_next if tb else None, limit=-5))

# `assert a == b` satırları karşılaştırma anındaki değerleri kaydedecek şekilde yeniden yazılır
# (pytest gibi). Sonradan tekrar hesaplamıyoruz, kod girdiyi değiştirmişse yanlış değer çıkar.
_KODX_SON = []
_KARSILASTIRMA = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt",
                  ast.GtE: "ge", ast.Is: "is_", ast.IsNot: "is_not", ast.In: "in", ast.NotIn: "not in"}

def _kodx_cmp(sol, sag, op):
    _KODX_SON[:] = [sol, sag]
    if op == "in":
        return sol in sag
    if op == "not in":
        return sol not in sag
    return getattr(operator, op)(sol, sag)

class _AssertYakala(ast.NodeTransformer):
    def visit_Assert(self, n):
        t = n.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and type(t.ops[0]) in _KARSILASTIRMA:
            cagri = ast.Call(func=ast.Name(id="_kodx_cmp", ctx=ast.Load()),
                             args=[t.left, t.comparators[0], ast.Constant(_KARSILASTIRMA[type(t.ops[0])])],
                             keywords=[])
            n.test = ast.copy_location(cagri, t)
        return n

def test_modulu_yukle():
    yol = os.path.join(KLASOR, "test_solution.py")
    try:
        kaynak = open(yol, encoding="utf-8").read()
        agac = ast.fix_missing_locations(_AssertYakala().visit(ast.parse(kaynak, yol)))
        derlenmis = compile(agac, yol, "exec")
    except BaseException:
        derlenmis = None
    if derlenmis is None:  # sözdizimi hatası vb.: normal içe aktarma hatayı raporlar
        import test_solution
        return test_solution
    mod = types.ModuleType("test_solution")
    mod.__file__ = yol
    mod.__dict__["_kodx_cmp"] = _kodx_cmp
    sys.modules["test_solution"] = mod
    exec(derlenmis, mod.__dict__)
    return mod

def assert_detay(tb, modul):
    try:
        cerceve = None
        while tb is not None:
            if tb.tb_frame.f_globals.get("__name__") == modul.__name__:
                cerceve, satir = tb.tb_frame, tb.tb_lineno
            tb = tb.tb_next
        if cerceve is None:
            return ""
        agac = ast.parse(inspect.getsource(modul))
        for dugum in ast.walk(agac):
            if isinstance(dugum, ast.Assert) and dugum.lineno <= satir <= (dugum.end_lineno or dugum.lineno):
                ifade = ast.unparse(dugum.test)
                t = dugum.test
                if (isinstance(t, ast.Compare) and len(t.ops) == 1 and type(t.ops[0]) in _KARSILASTIRMA
                        and len(_KODX_SON) == 2):
                    sol, sag = _KODX_SON
                    return "assert %s\n  sol taraf (gelen): %s\n  sağ taraf (beklenen): %s" % (ifade, kisa(sol), kisa(sag))
                return "assert %s" % ifade
    except BaseException:
        pass
    return ""

_IZ_REPR = reprlib.Repr()
_IZ_REPR.maxlist = _IZ_REPR.maxtuple = _IZ_REPR.maxset = _IZ_REPR.maxfrozenset = 12
_IZ_REPR.maxdict, _IZ_REPR.maxstring, _IZ_REPR.maxother, _IZ_REPR.maxlevel = 8, 80, 80, 3

def _iz_repr(v):
    try:
        return _IZ_REPR.repr(v)
    except BaseException:
        return "<repr hatası>"

def calisma_izi(f, bas_sinir=15, son_sinir=55, maks_olay=20000):
    """LDB tarzı iz: solution.py içinde her satırdan SONRA değişen yerel değişkenler.

    İlk `bas_sinir` olay sabit tutulur, sonrakiler halka tamponda: hatadan hemen önceki
    son `son_sinir` olay her zaman görünür (döngünün sonunda patlayan hatalar için)."""
    hedef = os.path.join(KLASOR, "solution.py")
    bas, son = [], collections.deque(maxlen=son_sinir)
    durum = {"n": 0, "dolu": False, "zaman": False}
    acik = {}  # frame id -> (son satır kaydı, snapshot)

    def snap(fr):
        return {k: _iz_repr(v) for k, v in fr.f_locals.items() if not k.startswith("__")}

    def ekle(kayit):
        durum["n"] += 1
        (bas if len(bas) < bas_sinir else son).append(kayit)
        if durum["n"] >= maks_olay:
            durum["dolu"] = True

    def yerel(fr, olay, arg):
        if durum["dolu"]:
            return None
        fid = id(fr)
        if fid in acik:
            kayit, eski = acik[fid]
            yeni = snap(fr)
            degisen = {k: v for k, v in yeni.items() if eski.get(k) != v}
            if degisen and kayit is not None:
                kayit["sonra"] = degisen
            acik[fid] = (kayit, yeni)
        if olay == "line":
            kayit = {"satir": fr.f_lineno, "kod": linecache.getline(hedef, fr.f_lineno).rstrip()}
            ekle(kayit)
            acik[fid] = (kayit, acik[fid][1] if fid in acik else snap(fr))
        elif olay == "return":
            ekle({"donus": fr.f_code.co_name, "deger": kisa(arg, 120)})
            acik.pop(fid, None)
        elif olay == "exception":
            ekle({"istisna": getattr(arg[0], "__name__", "?"), "deger": kisa(arg[1], 120), "satir": fr.f_lineno})
        return yerel

    def genel(fr, olay, arg):
        if durum["dolu"] or fr.f_code.co_filename != hedef:
            return None
        if olay == "call":
            ekle({"cagri": fr.f_code.co_name, "arg": {k: kisa(v, 80) for k, v in fr.f_locals.items()}})
            acik[id(fr)] = (None, snap(fr))
        return yerel

    sure(min(TEST_SURESI, 3.0))
    sys.settrace(genel)
    try:
        f()
    except Zaman:
        durum["zaman"] = True
    except BaseException:
        pass
    finally:
        sys.settrace(None)
        sure(0)

    def yaz(g):
        if "cagri" in g:
            return "call %s(%s)" % (g["cagri"], ", ".join("%s=%s" % kv for kv in g["arg"].items()))
        if "donus" in g:
            return "return %s -> %s" % (g["donus"], g["deger"])
        if "istisna" in g:
            return "L%-3d !! %s: %s" % (g["satir"], g["istisna"], g["deger"])
        ek = ("   → " + ", ".join("%s=%s" % kv for kv in g["sonra"].items())) if g.get("sonra") else ""
        return "L%-3d %s%s" % (g["satir"], g["kod"].strip(), ek)

    satirlar = [yaz(g) for g in bas]
    atlanan = durum["n"] - len(bas) - len(son)
    if atlanan > 0:
        satirlar.append("... (%d olay atlandı; aşağıda hatadan önceki son %d olay) ..." % (atlanan, len(son)))
    satirlar += [yaz(g) for g in son]
    if durum["dolu"]:
        satirlar.append("... (iz %d olayda kesildi)" % maks_olay)
    elif durum["zaman"]:
        satirlar.append("... (iz süre sınırında kesildi; son satırlar o andaki durum)")
    return satirlar

tampon = io.StringIO()
try:
    with contextlib.redirect_stdout(tampon):
        import solution
except BaseException as e:
    sonuc["import_error"] = iz(e, e.__traceback__)
    bitir()

# ---------------------------------------------------------------- çağrı modu
if MOD == "cagri":
    fonk = getattr(solution, EK, None)
    if fonk is None:
        sonuc["import_error"] = "Fonksiyon bulunamadı: %s" % EK
        bitir()
    try:
        ns = {}
        exec(open(os.path.join(KLASOR, "_kodx_girdiler.py"), encoding="utf-8").read(), ns)
        girdiler = list(ns["INPUTS"])
    except BaseException as e:
        sonuc["import_error"] = "GİRDİLER YÜKLENEMEDİ:\n" + iz(e, e.__traceback__)
        bitir()
    # INPUTS her çağrı için konumsal argüman tuple'ı. Fonksiyon tek argüman alıyorsa ve
    # girdi birden çok elemanlı bir tuple ise, tuple'ın kendisi o tek argümandır.
    try:
        _p = inspect.signature(fonk).parameters.values()
        _konumsal = [p for p in _p if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        tek_arg = len(_konumsal) == 1 and not any(p.kind == p.VAR_POSITIONAL for p in _p)
    except (TypeError, ValueError):
        tek_arg = False
    ciktilar = []
    for g in girdiler:
        if isinstance(g, tuple) and not (tek_arg and len(g) != 1):
            args = g
        else:
            args = (g,)
        try:
            sure(TEST_SURESI)
            with contextlib.redirect_stdout(tampon):
                r = fonk(*copy.deepcopy(args))
            ciktilar.append(kisa(r, 200))
        except Zaman:
            ciktilar.append("!ZAMAN_ASIMI")
        except BaseException as e:
            ciktilar.append("!HATA:" + type(e).__name__)
        finally:
            sure(0)
    sonuc["outputs"] = ciktilar
    sonuc["inputs"] = [kisa(g, 150) for g in girdiler]
    bitir()

# ---------------------------------------------------------------- test modu
if not os.path.exists(os.path.join(KLASOR, "test_solution.py")):
    bitir()

try:
    with contextlib.redirect_stdout(tampon):
        T = test_modulu_yukle()
except BaseException as e:
    sonuc["import_error"] = "TEST DOSYASI YÜKLENEMEDİ:\n" + iz(e, e.__traceback__)
    bitir()

ilk_hatali = None
for ad, f in list(vars(T).items()):
    if not (ad.startswith("test") and callable(f)):
        continue
    kayit = {"name": ad, "status": "pass", "message": "", "time": 0.0}
    t0 = time.perf_counter()
    _KODX_SON[:] = []
    try:
        sure(TEST_SURESI)
        with contextlib.redirect_stdout(tampon):
            f()
    except Zaman:
        kayit["status"] = "timeout"
        kayit["message"] = "%.1f sn içinde bitmedi (sonsuz döngü / çok yavaş algoritma?)" % TEST_SURESI
    except AssertionError as e:
        sure(min(TEST_SURESI, 2.0))  # yeniden değerlendirme de süreli
        kayit["status"] = "fail"
        detay = assert_detay(sys.exc_info()[2], T)
        mesaj = str(e).strip()
        if detay and mesaj:
            detay += "\n  " + mesaj
        kayit["message"] = (detay or ("AssertionError: %s" % mesaj)).strip()
    except BaseException as e:
        kayit["status"] = "error"
        kayit["message"] = iz(e, e.__traceback__)
    finally:
        sure(0)
    kayit["time"] = round(time.perf_counter() - t0, 4)
    sonuc["tests"].append(kayit)
    if ilk_hatali is None and kayit["status"] in ("fail", "error"):
        ilk_hatali = (ad, f)

if EK == "izle" and ilk_hatali is not None:
    with contextlib.redirect_stdout(io.StringIO()):
        sonuc["trace"] = {"test": ilk_hatali[0], "lines": calisma_izi(ilk_hatali[1])}

sonuc["stdout"] = tampon.getvalue()[-4000:]
bitir()
'''


@dataclass
class TestSonucu:
    name: str
    status: str          # pass | fail | error | timeout
    message: str = ""
    time: float = 0.0


@dataclass
class RunResult:
    tests: list[TestSonucu] = field(default_factory=list)
    import_error: str | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration: float = 0.0
    backend: str = ""
    trace: dict | None = None            # {"test": ad, "lines": [...]}

    @property
    def total(self) -> int:
        return len(self.tests)

    @property
    def passed(self) -> int:
        return sum(t.status == "pass" for t in self.tests)

    @property
    def score(self) -> float:
        if self.import_error or self.timed_out or not self.tests:
            return 0.0
        return self.passed / self.total

    @property
    def ok(self) -> bool:
        return (not self.import_error and not self.timed_out
                and self.total > 0 and self.passed == self.total)

    def passed_names(self) -> set[str]:
        return {t.name for t in self.tests if t.status == "pass"}

    def feedback(self, maks_test: int = 5, maks_karakter: int = 5000, etiket=None) -> str:
        """Debugger modeline gidecek kısa, bilgi yoğun özet."""
        if self.timed_out:
            return "TÜM ÇALIŞTIRMA ZAMAN AŞIMINA UĞRADI (muhtemelen import sırasında sonsuz döngü)."
        if self.import_error:
            return "KOD YÜKLENEMEDİ:\n" + self.import_error[-maks_karakter:]
        satirlar = [f"{self.passed}/{self.total} test geçti."]
        hatali = [t for t in self.tests if t.status != "pass"]
        if etiket is not None:  # en güvenilir testlerin hataları önce
            hatali.sort(key=lambda t: 0 if "EXAMPLE" in etiket(t.name) else 1)
        for t in hatali[:maks_test]:
            ek = f"  ({etiket(t.name)})" if etiket is not None else ""
            satirlar.append(f"\n[{t.status.upper()}] {t.name}{ek}\n{t.message.strip()}")
        if self.trace and self.trace.get("lines"):
            satirlar.append(f"\nEXECUTION TRACE of {self.trace['test']} "
                            "(line executed → locals that changed after it):")
            satirlar.extend(self.trace["lines"])
        if self.stderr.strip():
            satirlar.append("\nSTDERR:\n" + self.stderr.strip()[-800:])
        return "\n".join(satirlar)[:maks_karakter]

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(score=self.score, passed=self.passed, total=self.total)
        return d


@dataclass
class CagriSonucu:
    outputs: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class ProjeSonucu:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration: float

    def ozet(self, maks: int = 6000) -> str:
        bas = "ZAMAN AŞIMI\n" if self.timed_out else f"çıkış kodu: {self.returncode}\n"
        govde = (self.stdout + ("\n--- stderr ---\n" + self.stderr if self.stderr.strip() else ""))
        if len(govde) > maks:  # baş ve son en değerli kısım
            govde = govde[:maks // 3] + "\n...[kısaltıldı]...\n" + govde[-2 * maks // 3:]
        return bas + govde


@lru_cache(maxsize=1)
def _unshare_calisiyor() -> bool:
    if not shutil.which("unshare"):
        return False
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def docker_var() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


PROJE_YOKSAY = shutil.ignore_patterns(".git", "node_modules", "__pycache__", ".venv", "venv",
                                      ".mypy_cache", ".pytest_cache", "*.pyc", "calismalar")


@dataclass
class Sandbox:
    backend: str = "yerel"            # yerel | docker
    test_timeout: float = 5.0         # test başına sn
    total_timeout: float = 60.0       # tüm çalıştırma için sn
    memory_mb: int = 512
    network: bool = False             # False = ağı kapatmaya çalış
    docker_image: str = "python:3.12-slim"

    # ------------------------------------------------------------------
    def run(self, kod: str, testler: str | None = None, izle: bool = False, program: bool = False,
            ek_dosyalar: dict[str, str] | None = None) -> RunResult:
        """program=True: kod stdin/stdout programı, program.py'ye yazılır ve testler onu
        ayrı süreçte çalıştırır. ek_dosyalar: testlerin okuyacağı dosyalar."""
        if program:
            dosyalar = {"solution.py": "# program modu: kod program.py içinde\n", "program.py": kod}
            izle = False  # alt süreçteki kod izlenemez
        else:
            dosyalar = {"solution.py": kod}
        if testler:
            dosyalar["test_solution.py"] = testler
        for ad, icerik in (ek_dosyalar or {}).items():
            if ad in dosyalar or ad.startswith("_kodx_runner") or "/" in ad or ad.startswith("."):
                raise ValueError(f"geçersiz ek dosya adı: {ad}")
            dosyalar[ad] = icerik
        veri, out, err, zaman_asimi, sure = self._kos(dosyalar, ["test", str(self.test_timeout),
                                                                "izle" if izle else ""])
        sonuc = RunResult(stderr=err, timed_out=zaman_asimi, duration=sure, backend=self.backend)
        if veri is None:
            if not zaman_asimi:
                sonuc.import_error = ("Koşucu sonuç üretemedi (bellek limiti, çökme veya "
                                      "os._exit?).\nSTDERR:\n" + err[-2000:])
            sonuc.stdout = out[-MAKS_CIKTI:]
            return sonuc
        sonuc.import_error = veri.get("import_error")
        sonuc.stdout = veri.get("stdout", "")
        sonuc.tests = [TestSonucu(**t) for t in veri.get("tests", [])]
        sonuc.trace = veri.get("trace")
        return sonuc

    def call(self, kod: str, fonk: str, girdiler_kodu: str) -> CagriSonucu:
        veri, _, err, zaman_asimi, _ = self._kos(
            {"solution.py": kod, "_kodx_girdiler.py": girdiler_kodu},
            ["cagri", str(min(self.test_timeout, 3.0)), fonk])
        if veri is None:
            return CagriSonucu(error="zaman aşımı" if zaman_asimi else err[-500:])
        if veri.get("import_error"):
            return CagriSonucu(error=veri["import_error"])
        return CagriSonucu(outputs=veri.get("outputs", []), inputs=veri.get("inputs", []))

    def run_project(self, kaynak_klasor: str, argv: list[str], timeout: float | None = None) -> ProjeSonucu:
        """Projenin geçici kopyasında `python <argv...>` çalıştırır. Orijinale dokunmaz."""
        gecici = tempfile.mkdtemp(prefix="kodx_proje_")
        hedef = os.path.join(gecici, "w")
        try:
            shutil.copytree(kaynak_klasor, hedef, ignore=PROJE_YOKSAY, symlinks=False)
            if self.backend == "docker":
                _izinleri_ac(gecici)
                komut = self._docker_on_ek(hedef, rw=True) + ["python", "-B", *argv]
            else:
                komut = [sys.executable, "-B", *argv]
                if not self.network and _unshare_calisiyor():
                    komut = ["unshare", "-rn"] + komut
            out, err, zaman_asimi, sure, kod = self._popen(
                komut, hedef, timeout or self.total_timeout, ek_ortam={"PYTHONPATH": hedef})
            return ProjeSonucu(kod, out[-MAKS_CIKTI:], err[-MAKS_CIKTI:], zaman_asimi, sure)
        finally:
            shutil.rmtree(gecici, ignore_errors=True)

    # ------------------------------------------------------------------
    def _kos(self, dosyalar: dict[str, str], argv: list[str]):
        klasor = tempfile.mkdtemp(prefix="kodx_")
        try:
            for ad, icerik in {**dosyalar, "_kodx_runner.py": RUNNER}.items():
                with open(os.path.join(klasor, ad), "w", encoding="utf-8") as f:
                    f.write(icerik)
            if self.backend == "docker":
                _izinleri_ac(klasor)
                komut = self._docker_on_ek(klasor, rw=False) + [
                    "python", "-I", "-B", "_kodx_runner.py", *argv]
            else:
                komut = [sys.executable, "-I", "-B", "_kodx_runner.py", *argv]
                if not self.network and _unshare_calisiyor():
                    komut = ["unshare", "-rn"] + komut
            out, err, zaman_asimi, sure, _ = self._popen(komut, klasor, self.total_timeout)
            veri = None
            for satir in reversed(out.splitlines()):
                if satir.startswith(ISARET):
                    try:
                        veri = json.loads(satir[len(ISARET):])
                    except json.JSONDecodeError:
                        pass
                    break
            return veri, out, err[-MAKS_CIKTI:], zaman_asimi, sure
        finally:
            shutil.rmtree(klasor, ignore_errors=True)

    def _docker_on_ek(self, klasor: str, rw: bool) -> list[str]:
        return [
            "docker", "run", "--rm",
            "--network", "bridge" if self.network else "none",
            "--memory", f"{self.memory_mb}m", "--cpus", "1", "--pids-limit", "64",
            "--read-only", "--tmpfs", "/tmp:size=64m",
            "--user", "65534:65534", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{klasor}:/w:{'rw' if rw else 'ro'}", "-w", "/w",
            self.docker_image,
        ]

    def _limitler(self):  # pragma: no cover - alt süreçte çalışır
        if resource is None:
            return
        bayt = self.memory_mb * 1024 * 1024
        # Asıl sınır RLIMIT_DATA. AS geniş tutuluyor, yoksa numpy gibi kütüphaneler
        # baştan büyük alan ayırıp çöküyor.
        sanal = max(bayt * 4, 8 * 1024 ** 3)
        for ad, deger in (("RLIMIT_DATA", bayt), ("RLIMIT_AS", sanal), ("RLIMIT_CPU", int(self.total_timeout) + 1),
                          ("RLIMIT_FSIZE", 20 * 1024 * 1024), ("RLIMIT_CORE", 0)):
            sabit = getattr(resource, ad, None)
            if sabit is not None:
                try:
                    resource.setrlimit(sabit, (deger, deger))
                except (ValueError, OSError):
                    pass

    def _popen(self, komut, cwd, timeout, ek_ortam=None):
        ortam = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONIOENCODING": "utf-8",
                 "PYTHONUTF8": "1", "HOME": cwd, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
                 "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        # Windows'ta Python bunlar olmadan açılmıyor
        for ad in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT", "COMSPEC", "KODX_DUVAR_SAATI"):
            if ad in os.environ:
                ortam[ad] = os.environ[ad]
        ortam.update(ek_ortam or {})
        yerel = self.backend != "docker"
        with _kuyruk:  # süre, sıra gelip süreç başladıktan sonra işlemeye başlar
            t0 = time.perf_counter()
            p = subprocess.Popen(
                komut, cwd=cwd, env=ortam,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                preexec_fn=self._limitler if (yerel and os.name == "posix") else None,
                start_new_session=(os.name == "posix"))
            zaman_asimi = False
            try:
                out, err = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                zaman_asimi = True
                _oldur(p)
                out, err = p.communicate()
            sure = round(time.perf_counter() - t0, 3)
        return (out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                zaman_asimi, sure, p.returncode)


def _izinleri_ac(kok: str):
    for dizin, klasorler, dosyalar in os.walk(kok):
        os.chmod(dizin, 0o777)
        for d in dosyalar:
            os.chmod(os.path.join(dizin, d), 0o666)


def _oldur(p: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(p.pid, signal.SIGKILL)
        else:  # pragma: no cover
            p.kill()
    except (ProcessLookupError, PermissionError):
        p.kill()
