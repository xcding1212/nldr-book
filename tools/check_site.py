"""Validate local site links, public notebook, and downloadable archive."""

from html.parser import HTMLParser
from hashlib import sha256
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
    examples = {
        "figure-1-1": ("figure_1_1", {"figure_1_1.py", "figure_1_1.ipynb", "requirements.txt", "README.txt"}),
        "figure-1-2": ("figure_1_2", {"figure_1_2.py", "figure_1_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/intro_embedding_coordinates.npz", "data/intro_embedding_coordinates.json"}),
    }
    for folder, (stem, expected) in examples.items():
        assert folder in page.ids
        notebook = json.loads((DOCS / "examples" / folder / (stem + ".ipynb")).read_text(encoding="utf-8"))
        assert len(notebook["cells"]) == 3
        assert all("C:\\" not in "".join(cell.get("source", [])) for cell in notebook["cells"])
        with zipfile.ZipFile(DOCS / "downloads" / (folder + ".zip")) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == expected
            for name in archive.namelist():
                assert archive.read(name) == (DOCS / "examples" / folder / name).read_bytes()
    manifest = json.loads((DOCS / "assets/figure-1-2-manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        assert sha256((DOCS / name).read_bytes()).hexdigest() == digest, name
    assert not list((DOCS / "examples").rglob("matrix.mtx*")), "Do not bundle raw counts"
    assert not list(ROOT.rglob("*.tex"))
    assert not list(ROOT.rglob("*.pdf")), "Book PDFs must not be published"
    print(f"PASS: {len(page.links)} links/assets checked; both notebooks, ZIPs, and the Figure 1.2 manifest validated; no manuscript files.")


if __name__ == "__main__":
    check()
