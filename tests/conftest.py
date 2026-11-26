import sys
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK / "tests"))

from sahte import Beyin, SahteSunucu  # noqa: E402

# Bellek sınırı sadece Linux'ta uygulanıyor (Mac RLIMIT_DATA'yı yok sayıyor, Windows'ta hiç yok).
# Bu testler başka sistemde gerçekten GB'larca bellek ayırmasın.
sadece_linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bellek sınırı sadece Linux'ta")


@pytest.fixture
def sunucu():
    s = SahteSunucu(Beyin())
    yield s
    s.kapat()


@pytest.fixture
def proje(tmp_path):
    kok = tmp_path / "proje"
    (kok / "utils").mkdir(parents=True)
    (kok / "utils" / "retry.py").write_text(
        '"""Yeniden deneme yardımcıları."""\nimport time\n\n'
        "def retry(n=3, bekleme=0.5):\n    '''Hata olursa n kez tekrar dener.'''\n"
        "    def sar(f):\n        return f\n    return sar\n\n"
        "class HttpClient:\n    '''Basit HTTP istemcisi.'''\n    @retry(n=5)\n    def get(self, url):\n"
        "        return normalize(url)\n\n"
        "def normalize(u):\n    return u.strip('/')\n", encoding="utf-8")
    (kok / "README.md").write_text("# Proje\n\n## Veritabanı\nOturum yönetimi db.py içinde.\n", encoding="utf-8")
    (kok / "node_modules").mkdir()
    (kok / "node_modules" / "cop.js").write_text("function retry(){}", encoding="utf-8")
    (kok / "web").mkdir()
    (kok / "web" / "app.js").write_text(
        "export async function fetchUser(id) {\n  const r = await api.get(id);\n  return parseUser(r);\n}\n\n"
        "function parseUser(raw) {\n  return { id: raw.id };\n}\n", encoding="utf-8")
    return kok
