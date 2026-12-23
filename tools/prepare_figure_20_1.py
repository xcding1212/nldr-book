"""Package the sphere experiment and supplementary embedding for Figure 20.1."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat


DOCS = Path(__file__).resolve().parents[1] / "docs"
SLUG = "figure-20-1"
FILES = ("figure_20_1.py", "figure_20_1.ipynb", "requirements.txt", "README.txt",
         "DATA_SOURCE.txt", "data/sphere.npz", "data/sphere.json",
         "data/replicates.csv", "data/bandwidths.csv")


def prepare(source, preview):
    destination = DOCS / "examples" / SLUG
    notebook = nbformat.read(source / "figure_20_1.ipynb", as_version=4)
    nbformat.validate(notebook)
    images = [output.data["image/png"] for cell in notebook.cells if cell.cell_type == "code"
              for output in cell.outputs if output.output_type == "display_data"
              and "image/png" in output.data]
    if (len(images) != 2 or b64decode(images[0]) != preview.read_bytes()
            or b64decode(images[1]) != (source / "outputs" / "rank_three.png").read_bytes()):
        raise ValueError("Run the matching notebook before packaging the approved image.")

    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".npz"):
            shutil.copyfile(source / name, target)
        else:
            text = (source / name).read_text(encoding="utf-8")
            if "C:\\" in text or "/Users/" in text:
                raise ValueError(f"Unexpected local path in {name}.")
            target.write_text(text, encoding="utf-8", newline="\n")

    image = DOCS / "assets" / f"{SLUG}.png"
    shutil.copyfile(preview, image)
    with zipfile.ZipFile(DOCS / "downloads" / f"{SLUG}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(destination / name, name)
    manifest = json.loads((destination / "data/sphere.json").read_text(encoding="utf-8"))
    manifest["external_download_required"] = False
    manifest["files"] = {
        path.relative_to(DOCS).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in [image, *(destination / name for name in FILES)]
    }
    (DOCS / "assets" / f"{SLUG}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
