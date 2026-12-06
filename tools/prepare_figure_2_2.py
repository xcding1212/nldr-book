"""Package the approved Figure 2.2 as a portable, allowlisted public example."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat

DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = ("figure_2_2.py", "figure_2_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
         "data/simulation_inputs.npz", "data/simulation_inputs.json")


def prepare(source, preview):
    destination = DOCS / "examples/figure-2-2"
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".ipynb"):
            continue
        if name.endswith(".npz"):
            shutil.copyfile(source / name, target)
        else:
            target.write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    notebook = nbformat.read(source / "figure_2_2.ipynb", as_version=4)
    notebook.cells[0].source += "\n\nThis public notebook uses RGB mode and local `outputs/`. No Ghostscript or external dataset is required. The complete example includes the approved simulation reference files."
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = "from pathlib import Path\nfrom IPython.display import Image, display\nfrom figure_2_2 import main\n\noutput = main(Path('outputs'), data_dir=Path('outputs/data'), cmyk=False)\ndisplay(Image(filename=str(output.with_suffix('.png'))))"
            cell.execution_count = 1
            cell.outputs = [nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(preview.read_bytes()).decode("ascii"),
                "text/plain": "<IPython.core.display.Image object>"}, metadata={})]
    nbformat.validate(notebook)
    (destination / "figure_2_2.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    shutil.copyfile(preview, DOCS / "assets/figure-2-2.png")
    with zipfile.ZipFile(DOCS / "downloads/figure-2-2.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(destination / name, name)
    manifest = {
        "figure": "2.2", "data_seed": 2026,
        "pair_dimensions": [2, 10, 50, 200], "pairs_per_dimension": 50000,
        "ratio_observations": 280, "ratio_repetitions": 20,
        "data_source": "locally simulated unit-hypercube distances", "external_download_required": False,
        "files": {f"examples/figure-2-2/{name}": sha256((destination / name).read_bytes()).hexdigest()
                  for name in FILES},
    }
    manifest["files"]["assets/figure-2-2.png"] = sha256(preview.read_bytes()).hexdigest()
    (DOCS / "assets/figure-2-2-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Prepared Figure 2.2 code, notebook, simulated samples, preview, and ZIP.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
