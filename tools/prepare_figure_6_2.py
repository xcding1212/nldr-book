"""Package the approved Figure 6.2 as a standalone, allowlisted example."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat

DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = ("figure_6_2.py", "figure_6_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
         "data/simulation_inputs.npz", "data/simulation_inputs.json")


def prepare(source, preview):
    destination = DOCS / "examples/figure-6-2"
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".ipynb"):
            continue
        if name.endswith(".npz"):
            shutil.copyfile(source / name, target)
        else:
            target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    notebook = nbformat.read(source / "figure_6_2.ipynb", as_version=4)
    notebook.cells[0].source = notebook.cells[0].source.split("\n\nThis author notebook")[0]
    notebook.cells[0].source += "\n\nThis public notebook uses RGB mode and local outputs/. No Ghostscript, external dataset, or other book module is required. Reference data/ files are preserved; new arrays and metadata go to outputs/data/."
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = "from pathlib import Path\nfrom IPython.display import Image, display\nfrom figure_6_2 import main\n\noutput = main(Path('outputs'), data_dir=Path('outputs/data'), cmyk=False)\ndisplay(Image(filename=str(output.with_suffix('.png'))))"
            cell.execution_count = 1
            cell.outputs = [nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(preview.read_bytes()).decode("ascii"),
                "text/plain": "<IPython.core.display.Image object>"}, metadata={})]
    nbformat.validate(notebook)
    (destination / "figure_6_2.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    shutil.copyfile(preview, DOCS / "assets/figure-6-2.png")
    with zipfile.ZipFile(DOCS / "downloads/figure-6-2.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(destination / name, name)
    manifest = {
        "figure": "6.2", "seed": 29, "n_observations": 72,
        "ambient_dimension": 4, "embedding_dimension": 2, "unique_pairs": 2556,
        "retained_eigenvalues": 72, "displayed_eigenvalues": 72,
        "positive_eigenvalues": 33, "negative_eigenvalues": 38, "roundoff_eigenvalues": 1,
        "spectrum": "Full signed symmetric-log spectrum; roundoff threshold affects colors only.",
        "data_source": "synthetic four-dimensional vectors, Manhattan dissimilarities, and classical MDS diagnostics",
        "external_download_required": False,
        "files": {f"examples/figure-6-2/{name}": sha256((destination / name).read_bytes()).hexdigest()
                  for name in FILES},
    }
    manifest["files"]["assets/figure-6-2.png"] = sha256(preview.read_bytes()).hexdigest()
    (DOCS / "assets/figure-6-2-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Prepared Figure 6.2 script, notebook, simulation and fit data, preview, and ZIP.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
