Figure 15.2 | Radius graphs on a folded surface

Using Python 3.12 in this folder:
    python -m pip install -r requirements.txt
    python figure_15_2.py --rgb --output-dir outputs

Alternatively, run figure_15_2.ipynb here. It imports the script, displays
the figure and verifies the two path lengths and the angle summaries.
The script reconstructs the sample, graphs, shortest paths and local PCA
estimates. No external dataset or other chapter files are required.

The PNG and PDF are written to outputs/. Recomputed data are saved in
outputs/data/, separate from the supplied reference files in data/.
Use --cmyk in place of --rgb for a print PDF with Ghostscript on PATH
or GHOSTSCRIPT_BIN set to the Ghostscript executable. PNGs remain RGB.
See DATA_SOURCE.txt for the geometry, plotting rules and archive fields.
