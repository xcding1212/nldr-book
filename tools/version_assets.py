"""Give browser-cached site assets a new URL when their content changes."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

ASSETS = ("styles.css", "site.js")
DOCS = Path(__file__).resolve().parents[1] / "docs"


def asset_version(path):
    return sha256(path.read_bytes()).hexdigest()[:12]


def version_asset_urls(directory=DOCS, *, write=True):
    index = directory / "index.html"
    original = index.read_text(encoding="utf-8")
    html = original
    for asset in ASSETS:
        version = asset_version(directory / asset)
        pattern = r'((?:href|src)=")' + re.escape(asset) + r'(?:\?[^"\s]*)?(\")'
        html, count = re.subn(pattern, lambda match: f'{match[1]}{asset}?v={version}{match[2]}', html)
        if count != 1:
            raise ValueError(f"Expected one reference to {asset}; found {count}.")
    changed = html != original
    if changed and write:
        index.write_text(html, encoding="utf-8", newline="\n")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    changed = version_asset_urls(write=not args.check)
    if args.check and changed:
        raise SystemExit("Asset URLs are stale. Run python tools/version_assets.py.")
    print("Asset URLs updated." if changed else "Asset URLs are current.")
