Figure 8.1: Exact local reconstruction under an affine map

Using Python 3.12 from the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_8_1.py --rgb --output-dir outputs

Alternatively, open figure_8_1.ipynb in Jupyter in the same environment.
The notebook calls the script, displays the schematic, and checks that
mapping the original star and reconstructing it from the transformed
neighbors give the same coordinates.

The construction is deterministic. No simulation, data download, LLE fit,
or other chapter files are needed. The PDF and PNG go to outputs/. The
coordinates and transformation are stored under outputs/data/, leaving
the reviewed data/ files unchanged.

Use --cmyk instead of --rgb for a print PDF with Ghostscript on PATH or
set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.
See DATA_SOURCE.txt for the exact geometry and interpretation.
