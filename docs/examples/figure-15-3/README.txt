Figure 15.3 | Uneven sampling and graph degrees on a cylinder

In this folder, using Python 3.12:
    python -m pip install -r requirements.txt
    python figure_15_3.py --rgb --output-dir outputs

Alternatively, open figure_15_3.ipynb in a Jupyter environment using the
same Python installation and run all cells. The notebook calls the script,
shows the drawing and checks the selected neighbors and degree summaries.

No external downloads or book files are required. The script simulates
the points and rebuilds the graphs. It saves a PNG and PDF in outputs/
and regenerated arrays and summaries in outputs/data/. The reference
files in data/ are not modified. See DATA_SOURCE.txt for field names.

For a CMYK print PDF, replace --rgb with --cmyk and install Ghostscript
on PATH or set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.
