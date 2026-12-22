Figure 15.1 | Distances on a circle and tangent planes on a sphere

In the extracted folder, using Python 3.12:
    python -m pip install -r requirements.txt
    python figure_15_1.py --rgb --output-dir outputs

Alternatively, run figure_15_1.ipynb in this folder. The notebook imports
the Python script and checks the same geometry used to draw the figure.
No external data or other chapter files are required.

The command produces an RGB PDF and PNG in outputs/ and writes the exact
coordinates and a short report under outputs/data/. The reviewed files in
data/ remain unchanged. For a print PDF, use --cmyk in place of --rgb with
Ghostscript on PATH, or set GHOSTSCRIPT_BIN to the executable.
