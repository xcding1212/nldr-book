"""Validate local site links, public notebook, and downloadable archive."""

from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
import zipfile

from version_assets import version_asset_urls

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, "Duplicate id: " + attrs["id"]
            self.ids.add(attrs["id"])
        for attribute in ("href", "src"):
            if attribute in attrs:
                self.links.append(attrs[attribute])
        if tag == "img":
            assert attrs.get("alt"), "An image lacks alternative text"


def check():
    assert not version_asset_urls(DOCS, write=False), "Stale stylesheet or script version in page URLs"
    page = Page()
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    page.feed(html)
    assert html.index('class="byline"') < html.index('class="code-credit"') < html.index('class="hero-description"')
    assert 'aria-labelledby="code-credit-heading"' in html
    assert "Code Review and Testing" in html and "<strong>Liyi Ding</strong>" in html
    for link in page.links:
        parsed = urlsplit(link)
        if parsed.scheme or parsed.netloc:
            continue
        if parsed.path:
            target = (DOCS / unquote(parsed.path)).resolve()
            assert target.is_relative_to(DOCS), "Link leaves site: " + link
            assert target.is_file(), "Missing linked file: " + link
        elif parsed.fragment:
            assert parsed.fragment in page.ids, "Missing section: " + link
    notebook_path = DOCS / "examples/figure-1-1/figure_1_1.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 3
    assert all("C:\\" not in "".join(cell.get("source", [])) for cell in notebook["cells"])
    with zipfile.ZipFile(DOCS / "downloads/figure-1-1.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"figure_1_1.py", "figure_1_1.ipynb", "requirements.txt", "README.txt"}
        for name in archive.namelist():
            assert archive.read(name) == (DOCS / "examples/figure-1-1" / name).read_bytes()
    assert not list(ROOT.rglob("*.tex"))
    assert not list(ROOT.rglob("*.pdf")), "Book PDFs must not be published"
    print(f"PASS: {len(page.links)} links/assets checked, public notebook and ZIP validated; no manuscript files.")


if __name__ == "__main__":
    check()
