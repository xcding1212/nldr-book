"""Package an approved Chapter 24 figure and its executed numerical examples."""


import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat


DOCS = Path(__file__).resolve().parents[1] / "docs"
PACKAGES = {
    "autoencoder_surface_layouts": ("figure-24-1", "figure_24_1", "experiment", (
        "figure_24_1.py",
        "figure_24_1.ipynb",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/fit.npz",
        "data/coordinates.csv",
        "data/runs.csv",
        "data/table_24_1.csv",
        "data/history.csv",
        "data/retention.csv",
        "data/rescaling.csv",
    )),
    "autoencoder_populations_layouts": ("figure-24-2", "figure_24_2", "experiment", (
        "figure_24_2.py",
        "figure_24_2.ipynb",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/fit.npz",
        "data/coordinates.csv",
        "data/runs.csv",
        "data/table_24_1.csv",
        "data/history.csv",
        "data/retention.csv",
    )),
}


def prepare(source, preview):
    slug, stem, data_name, files = PACKAGES[preview.stem]
    destination = DOCS / "examples" / slug
    for name in files:
        if name.endswith(".ipynb"):
            notebook = nbformat.read(source / name, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    if cell.execution_count is None or any(o.output_type == "error" for o in cell.outputs):
                        raise ValueError(f"Execute {name} successfully before packaging it.")
            if name == stem + ".ipynb":
                images = [output.data["image/png"] for cell in notebook.cells if cell.cell_type == "code"
                          for output in cell.outputs if output.output_type == "display_data"
                          and "image/png" in output.data]
                if len(images) != 1 or b64decode(images[0]) != preview.read_bytes():
                    raise ValueError(f"Preview does not match {name}.")

    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".npz"):
            shutil.copyfile(source / name, target)
        else:
            text = (source / name).read_text(encoding="utf-8")
            if "C:\\" in text or "/Users/" in text:
                raise ValueError(f"Unexpected local path in {name}.")
            target.write_text(text, encoding="utf-8", newline="\n")

    image = DOCS / "assets" / f"{slug}.png"
    shutil.copyfile(preview, image)
    with zipfile.ZipFile(DOCS / "downloads" / f"{slug}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(destination / name, name)
    manifest = json.loads((destination / f"data/{data_name}.json").read_text(encoding="utf-8"))
    manifest["external_download_required"] = False
    manifest["files"] = {
        path.relative_to(DOCS).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in [image, *(destination / name for name in files)]
    }
    (DOCS / "assets" / f"{slug}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
