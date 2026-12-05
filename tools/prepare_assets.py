"""Copy only approved Figure 1.1 assets and create a portable public notebook."""

import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import nbformat
import numpy as np
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def prepare(figure_dir, preview):
    example = DOCS / "examples" / "figure-1-1"
    example.mkdir(parents=True, exist_ok=True)
    assets = DOCS / "assets"
    assets.mkdir(exist_ok=True)
    for filename in ("figure_1_1.py", "requirements.txt"):
        (example / filename).write_text((figure_dir / filename).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    shutil.copyfile(preview, assets / "figure-1-1.png")
    notes = """Figure 1.1: Ambient data, PCA, and generating coordinates

Use Python 3.12. From this folder:
  python -m pip install -r requirements.txt
  python figure_1_1.py --rgb --output-dir outputs

Open figure_1_1.ipynb in Jupyter or VS Code using the same Python environment.
The notebook calls the same script and displays the PNG it generates.
There are 2,400 simulated observations, with random seed 7. No download is needed.
Panel (c) uses known generating coordinates; it is not a learned embedding.

The public notebook uses RGB export so Ghostscript is not required. To prepare
CMYK print artwork, install Ghostscript on PATH (or set GHOSTSCRIPT_BIN) and run:
  python figure_1_1.py --cmyk --output-dir outputs

The default script output uses a publisher folder only if main.tex and figures/
exist in a parent directory; outside that project it uses this folder's outputs/.
The explicit --output-dir option above always chooses a separate outputs folder.
No LaTeX files are edited. Software license: not yet specified by the author.
"""
    (example / "README.txt").write_text(notes, encoding="utf-8", newline="\n")
    notebook = nbformat.v4.new_notebook(
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.12"}},
        cells=[
            nbformat.v4.new_markdown_cell("# Figure 1.1\n\nAmbient observations, their PCA projection, and the known generating coordinates.\n\nRun this notebook from the extracted example folder with Python 3.12. It uses the adjacent `figure_1_1.py` implementation. The sample has 2,400 observations and seed 7. No external data are required.\n\nInstall dependencies with `python -m pip install -r requirements.txt`. RGB export needs only the listed Python packages; Ghostscript is needed only for optional CMYK export."),
            nbformat.v4.new_code_cell("from pathlib import Path\nfrom IPython.display import Image, display\nfrom figure_1_1 import save_swiss_roll\n\noutput = save_swiss_roll(Path('outputs'), cmyk=False)\ndisplay(Image(filename=str(output.with_suffix('.png'))))", execution_count=1,
                outputs=[nbformat.v4.new_output("display_data", data={"image/png": base64.b64encode(preview.read_bytes()).decode("ascii"), "text/plain": "<IPython.core.display.Image object>"}, metadata={})]),
            nbformat.v4.new_markdown_cell("Panel (a) shows observed points in three dimensions. Panel (b) shows the first two principal-component scores. Panel (c) shows the two generating coordinates, not an estimated nonlinear representation. Color identifies corresponding observations. Axis names are omitted, panels are labeled (a)-(c), and numerical ticks are bold.\n\nFor print-ready CMYK export, configure Ghostscript and call `save_swiss_roll(Path('outputs'), cmyk=True)`."),
        ],
    )
    nbformat.validate(notebook)
    (example / "figure_1_1.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
    spec = importlib.util.spec_from_file_location("approved_figure", figure_dir / "figure_1_1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ambient, _, colors = module.swiss_roll()
    azimuth, elevation = np.radians(-67), np.radians(16)
    horizontal = -np.sin(azimuth) * ambient[:, 0] + np.cos(azimuth) * ambient[:, 1]
    vertical = (-np.sin(elevation) * np.cos(azimuth) * ambient[:, 0]
                - np.sin(elevation) * np.sin(azimuth) * ambient[:, 1] + np.cos(elevation) * ambient[:, 2])
    depth = (np.cos(elevation) * np.cos(azimuth) * ambient[:, 0]
             + np.cos(elevation) * np.sin(azimuth) * ambient[:, 1] + np.sin(elevation) * ambient[:, 2])
    scale = min(500 / np.ptp(horizontal), 425 / np.ptp(vertical))
    horizontal = 310 + scale * (horizontal - (horizontal.max() + horizontal.min()) / 2)
    vertical = 275 - scale * (vertical - (vertical.max() + vertical.min()) / 2)
    palette = colormaps["viridis"]((colors - colors.min()) / np.ptp(colors))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 550" role="img" aria-labelledby="title"><title id="title">Swiss-roll sample in three dimensions</title>']
    for i in np.argsort(depth):
        rgb = "#{:02x}{:02x}{:02x}".format(*(np.array(palette[i, :3]) * 255).astype(int))
        parts.append(f'<circle cx="{horizontal[i]:.2f}" cy="{vertical[i]:.2f}" r="2.4" fill="{rgb}" fill-opacity=".82"/>')
    parts.append('</svg>')
    (assets / "swiss-roll.svg").write_text("\n".join(parts), encoding="utf-8", newline="\n")
    downloads = DOCS / "downloads"
    downloads.mkdir(exist_ok=True)
    with zipfile.ZipFile(downloads / "figure-1-1.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(example.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
    manifest = {"figure": "1.1", "seed": 7, "observations": 2400,
                "files": {str(path.relative_to(DOCS)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in [example / "figure_1_1.py", example / "figure_1_1.ipynb", assets / "figure-1-1.png"]}}
    (assets / "example-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Prepared approved Figure 1.1 downloads and generated Swiss-roll illustration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.figure_dir.resolve(), args.preview.resolve())
