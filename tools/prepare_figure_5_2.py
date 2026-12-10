"""Package the approved Figure 5.2 schematic, prompt, and offline export helpers."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat

DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = ("figure_5_2.py", "figure_5_2.ipynb", "requirements.txt", "README.txt",
         "DATA_SOURCE.txt", "PROMPT.txt", "artwork/figure_5_2_source.png", "artwork/asset_manifest.json")


def prepare(source, preview):
    destination = DOCS / "examples/figure-5-2"
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".ipynb"):
            continue
        if name.endswith(".png"):
            shutil.copyfile(source / name, target)
        else:
            target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    notebook = nbformat.read(source / "figure_5_2.ipynb", as_version=4)
    notebook.cells[0].source = notebook.cells[0].source.split("\n\nThis author notebook")[0]
    notebook.cells[0].source += "\n\nThis public notebook exports RGB to local outputs/. It displays the approved stored image, not a numerical reconstruction. No AI service, API key, dataset, simulation, or Ghostscript is used."
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = "from pathlib import Path\nfrom IPython.display import Image, display\nfrom figure_5_2 import main\n\noutput = main(Path('outputs'), cmyk=False)\ndisplay(Image(filename=str(output.with_suffix('.png'))))"
            cell.execution_count = 1
            cell.outputs = [nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(preview.read_bytes()).decode("ascii"),
                "text/plain": "<IPython.core.display.Image object>"}, metadata={})]
    nbformat.validate(notebook)
    (destination / "figure_5_2.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    shutil.copyfile(preview, DOCS / "assets/figure-5-2.png")
    with zipfile.ZipFile(DOCS / "downloads/figure-5-2.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(destination / name, name)
    manifest = {
        "figure": "5.2", "asset_type": "conceptual_schematic", "simulated_data": False,
        "generation_method": "AI-assisted illustration; author-approved stored image.",
        "native_size_pixels": [1774, 887], "raster_not_vector": True,
        "external_download_required": False, "exact_reproduction": "Display/export stored PNG only.",
        "files": {f"examples/figure-5-2/{name}": sha256((destination / name).read_bytes()).hexdigest()
                  for name in FILES},
    }
    manifest["files"]["assets/figure-5-2.png"] = sha256(preview.read_bytes()).hexdigest()
    (DOCS / "assets/figure-5-2-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Prepared Figure 5.2 artwork, prompt, provenance, export helpers, and ZIP; no simulation data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
