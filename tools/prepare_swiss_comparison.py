"""Package a reviewed Chapter 14 comparison, without book PDFs."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import nbformat


DOCS = Path(__file__).resolve().parents[1] / "docs"
GROUPS = {
    "swiss": ((1, 2), 600), "hole": ((3, 4), 600),
    "bunny": ((5, 6), 2000), "digits": ((8, 9), 1200),
    "pbmc": ((10, 11), 1200),
    "scale": ((12,), {"swiss": 600, "digits": 1200, "pbmc": 1200}),
}


def prepare(source, preview, number, dataset):
    slug = f"figure-14-{number}"
    stem = f"figure_14_{number}"
    numbers, count = GROUPS[dataset]
    if number not in numbers:
        raise ValueError(f"Unexpected figure 14.{number} for {dataset}")
    base = f"data/{dataset}_comparison_{number}"
    files = (f"{stem}.py", f"{stem}.ipynb", "requirements.txt", "README.txt",
             "DATA_SOURCE.txt", f"{base}.npz", f"{base}.json")
    if dataset == "scale":
        files += ("data/scale_scores.csv", "data/fit_times.csv")
    destination = DOCS / "examples" / slug
    notebook = nbformat.read(source / f"{stem}.ipynb", as_version=4)
    nbformat.validate(notebook)
    images = [output.data["image/png"] for cell in notebook.cells if cell.cell_type == "code"
              for output in cell.outputs if output.output_type == "display_data"
              and "image/png" in output.data]
    if len(images) != 1 or b64decode(images[0]) != preview.read_bytes():
        raise ValueError("Run the matching notebook before packaging the approved image.")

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
    manifest = json.loads((destination / f"{base}.json").read_text(encoding="utf-8"))
    if manifest["figure"] != f"14.{number}" or manifest["n"] != count:
        raise ValueError("Unexpected figure or sample.")
    manifest["external_download_required"] = False
    manifest["files"] = {
        path.relative_to(DOCS).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in [image, *(destination / name for name in files)]
    }
    (DOCS / "assets" / f"{slug}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerical-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(GROUPS), default="swiss")
    args = parser.parse_args()
    numbers, _ = GROUPS[args.dataset]
    for panel, n in enumerate(numbers, start=1):
        image = ("comparison_scale_sensitivity.png" if args.dataset == "scale" else
                 f"comparison_{args.dataset}_embeddings_{panel}.png")
        prepare(args.numerical_dir / f"figure 14.{n}",
                args.figure_dir / image, n, args.dataset)
