"""Package the sensitivity study and both uneven-sampling supplements."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import nbformat


DOCS = Path(__file__).resolve().parents[1] / "docs"
SLUG = "figure-14-7"
FILES = ("figure_14_7.py", "figure_14_7.ipynb", "swiss_methods.py",
         "uneven.py", "uneven.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
         "data/scores.csv", "data/summary.csv", "data/uneven.npz")


def prepare(source, artwork):
    destination = DOCS / "examples" / SLUG
    published = []
    for stem, sources in (
        ("figure_14_7", ["comparison_sensitivity"]),
        ("uneven", ["comparison_uneven_embeddings_1", "comparison_uneven_embeddings_2"]),
    ):
        doc = nbformat.read(source / (stem + ".ipynb"), as_version=4)
        nbformat.validate(doc)
        images = [b64decode(out.data["image/png"]) for cell in doc.cells
                  for out in cell.get("outputs", []) if out.output_type == "display_data"
                  and "image/png" in out.data]
        if images != [(artwork / (s + ".png")).read_bytes() for s in sources]:
            raise ValueError(f"Notebook outputs do not match artwork for {stem}")
        for i, data in enumerate(images, 1):
            suffix = "" if stem == "figure_14_7" else f"-uneven-{i}"
            path = DOCS / "assets" / f"{SLUG}{suffix}.png"
            path.write_bytes(data)
            published.append(path)

    archive = DOCS / "downloads" / f"{SLUG}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as package:
        for name in FILES:
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".npz"):
                shutil.copyfile(source / name, path)
            else:
                text = (source / name).read_text(encoding="utf-8")
                if "C:\\" in text or "/Users/" in text:
                    raise ValueError(f"Local path in {name}")
                path.write_text(text, encoding="utf-8", newline="\n")
            package.write(path, name)
            published.append(path)
    manifest = dict(figure="14.7", samples_per_condition=20, seed=20261022,
                    conditions=15, q=24, evaluation_neighbors=10,
                    external_download_required=False,
                    files={p.relative_to(DOCS).as_posix():sha256(p.read_bytes()).hexdigest()
                           for p in published})
    (DOCS / "assets" / f"{SLUG}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerical-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.numerical_dir / "figure 14.7", args.figure_dir)
