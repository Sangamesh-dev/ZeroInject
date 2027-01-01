"""
No key may reach a browser bundle.

Gate statement: the behaviour under test is how the two frontends get their keys --
frontend-business (NovaCart) through the Vite dev proxy, frontend (the dashboard) by asking the
person and holding the key in memory. No existing test file covers the frontends at all. The
user's instruction: "11. No key may reach a browser bundle. NovaCart goes through the Vite dev
proxy, which adds the chat key on the server side. The dashboard asks for the admin key and keeps
it in memory only. Test that neither build contains a key."

The source checks always run. The built-bundle checks need a build, so they skip when dist is not
there; the CI workflow builds NovaCart with a sentinel key and greps the bundle for it, which is
the check that can actually catch a leak.
"""
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD, NOVACART = ROOT / "frontend", ROOT / "frontend-business"
SENTINEL = os.getenv("ZEROINJECT_BUNDLE_SENTINEL", "ZZTESTKEYZZ")
# A key from tools/keys.py is 43 URL-safe characters. Anything that long in a bundle is suspect.
LONG_TOKEN = re.compile(r"[A-Za-z0-9_-]{40,}")


def code(path: Path) -> str:
    """The file without its comments: a comment that says "not in localStorage" is not a use of it."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text("utf-8"), flags=re.S)
    return "\n".join(line.split("//")[0] for line in text.splitlines())


def sources(app: Path) -> list[Path]:
    return [p for p in (app / "src").rglob("*.js*") if p.is_file()]


def bundles(app: Path) -> list[Path]:
    dist = app / "dist"
    return [p for p in dist.rglob("*") if p.is_file() and p.suffix in {".js", ".css", ".html"}]


# --- NovaCart: the key is added by the dev server, not by the page ---

def test_novacart_never_names_a_key_in_its_source():
    for path in sources(NOVACART):
        text = code(path)
        assert "API_KEY" not in text, f"{path.name} mentions a key"
        assert "X-API-Key" not in text, f"{path.name} sets the key header itself"


def test_novacart_calls_the_api_through_its_own_origin():
    chatbot = (NOVACART / "src" / "components" / "Chatbot.jsx").read_text("utf-8")
    assert "'/api/secure-chat'" in chatbot
    assert "localhost:8000" not in chatbot, "a direct call would skip the proxy that adds the key"


def test_the_proxy_reads_the_key_outside_the_bundle():
    config = (NOVACART / "vite.config.js").read_text("utf-8")  # comments included: the names matter
    assert "CHAT_API_KEY" in config and "proxyReq.setHeader('X-API-Key'" in config
    assert "VITE_CHAT_API_KEY" not in config, "a VITE_ name would be compiled into the bundle"


# --- the dashboard: asked for, kept in memory ---

def test_the_dashboard_keeps_the_admin_key_in_memory_only():
    api = code(DASHBOARD / "src" / "api.js")
    assert "let adminKey = ''" in api
    for store in ("localStorage", "sessionStorage", "document.cookie", "indexedDB"):
        assert store not in api, f"the key must not be put in {store}"


def test_no_dashboard_file_stores_a_key_anywhere():
    for path in sources(DASHBOARD):
        text = code(path)
        for store in ("localStorage", "sessionStorage", "document.cookie"):
            assert store not in text, f"{path.name} uses {store}"


def test_the_dashboard_has_no_key_written_into_it():
    for path in sources(DASHBOARD):
        text = code(path)
        assert not re.search(r"""(?i)api[_-]?key\s*[:=]\s*['"][^'"]{8,}""", text), f"{path.name}"


# --- the built bundles ---

@pytest.mark.parametrize("app", [DASHBOARD, NOVACART], ids=["dashboard", "novacart"])
def test_no_built_bundle_holds_a_key(app):
    built = bundles(app)
    if not built:
        pytest.skip(f"{app.name} is not built; the CI workflow builds it and runs this test")
    for path in built:
        text = path.read_text("utf-8", errors="ignore")
        assert SENTINEL not in text, f"{path.name} contains the sentinel key"
        assert "CHAT_API_KEY" not in text
        for token in LONG_TOKEN.findall(text):
            assert "api" not in token.lower() or "key" not in token.lower(), f"{path.name}: {token[:12]}..."
