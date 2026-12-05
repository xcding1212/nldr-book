"""Package the finalized Figure 1.4 without raw counts or private manuscript files."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat

DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = ("figure_1_4.py", "figure_1_4.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
         "data/intro_tsne_sensitivity_coordinates.npz", "data/intro_tsne_sensitivity_coordinates.json")


def prepare(source, preview):
    destination = DOCS / "examples/figure-1-4"
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".ipynb"):
            continue
        if name.endswith(".npz"):
            shutil.copyfile(source / name, target)
        else:
            target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    notebook = nbformat.read(source / "figure_1_4.ipynb", as_version=4)
    notebook.cells[0].source += "\n\nThis public notebook exports RGB artwork into `outputs/`; Ghostscript is not required for this mode. The complete example includes the archived coordinates and attribution."
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = "from pathlib import Path\nfrom IPython.display import Image, display\nfrom figure_1_4 import make_sensitivity_figure\n\noutput = make_sensitivity_figure(Path('outputs'), cmyk=False)\ndisplay(Image(filename=str(output.with_suffix('.png'))))"
            cell.execution_count = 1
            cell.outputs = [nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(preview.read_bytes()).decode("ascii"),
                "text/plain": "<IPython.core.display.Image object>"}, metadata={})]
    nbformat.validate(notebook)
    (destination / "figure_1_4.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    readme = destination / "README.txt"
    readme.write_text(readme.read_text(encoding="utf-8") + "\nPublic download: this notebook explicitly uses RGB mode and outputs/.\n", encoding="utf-8", newline="\n")
    (DOCS / "assets").mkdir(exist_ok=True)
    shutil.copyfile(preview, DOCS / "assets/figure-1-4.png")
    downloads = DOCS / "downloads"
    downloads.mkdir(exist_ok=True)
    with zipfile.ZipFile(downloads / "figure-1-4.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(destination / name, name)
    manifest = {"figure": "1.2", "observations": 2700, "raw_counts_included": False,
                "files": {f"examples/figure-1-4/{name}": sha256((destination / name).read_bytes()).hexdigest() for name in FILES}}
    manifest["files"]["assets/figure-1-4.png"] = sha256(preview.read_bytes()).hexdigest()
    (DOCS / "assets/figure-1-4-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Prepared portable Figure 1.4 code, notebook, archived coordinates, attribution, and ZIP.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
