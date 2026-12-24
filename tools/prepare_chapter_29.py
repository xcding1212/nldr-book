"""Package an approved Chapter 29 figure and its executed numerical examples."""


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
    "spatial_data_audit": ("figure-29-1", "figure_29_1", "experiment", (
        "figure_29_1.py",
        "figure_29_1.ipynb",
        "reanalysis.py",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/table_29_1.csv",
        "data/table_29_2.csv",
        "data/scores.csv",
        "data/display.npz",
        "requirements-refit.txt",
    )),
    "spatial_embeddings": ("figure-29-2", "figure_29_2", "experiment", (
        "figure_29_2.py",
        "figure_29_2.ipynb",
        "reanalysis.py",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/table_29_1.csv",
        "data/table_29_2.csv",
        "data/scores.csv",
        "data/display.npz",
        "requirements-refit.txt",
    )),
    "spatial_tissue_domains": ("figure-29-3", "figure_29_3", "experiment", (
        "figure_29_3.py",
        "figure_29_3.ipynb",
        "reanalysis.py",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/table_29_1.csv",
        "data/table_29_2.csv",
        "data/scores.csv",
        "data/display.npz",
        "requirements-refit.txt",
    )),
    "spatial_parameter_sensitivity": ("figure-29-4", "figure_29_4", "experiment", (
        "figure_29_4.py",
        "figure_29_4.ipynb",
        "reanalysis.py",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/table_29_1.csv",
        "data/table_29_2.csv",
        "data/scores.csv",
        "requirements-refit.txt",
    )),
    "spatial_second_section": ("figure-29-5", "figure_29_5", "experiment", (
        "figure_29_5.py",
        "figure_29_5.ipynb",
        "reanalysis.py",
        "README.txt",
        "DATA_SOURCE.txt",
        "requirements.txt",
        "data/experiment.json",
        "data/table_29_1.csv",
        "data/table_29_2.csv",
        "data/scores.csv",
        "data/display.npz",
        "requirements-refit.txt",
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
    manifest["external_download_required"] = slug == "figure-29-1"
    manifest["files"] = {
        path.relative_to(DOCS).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in [image, *(destination / name for name in files)]
    }
    for path, checksum in manifest["files"].items():
        if sha256((DOCS / path).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Resource changed during packaging: {path}")
    (DOCS / "assets" / f"{slug}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
