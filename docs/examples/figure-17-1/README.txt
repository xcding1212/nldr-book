Figure 17.1 | Polynomial reproduction on a nine-point patch

In the folder containing the script, run:
    python -m pip install -r requirements.txt
    python figure_17_1.py --rgb

Or run figure_17_1.ipynb with the same Python environment. It calls the
script, displays the figure and verifies the scale dependence for u^2.
All inputs are constructed locally, without random sampling or downloads.

New results are written to outputs/:
    local_reconstruction_flat.png and local_reconstruction_flat.pdf
    data/residuals.csv      panel (b), using the display zero threshold
    data/flat_patch.json    numerical checks and unrounded residuals
    data/flat_patch.npz     points, operators and arrays for 31 scales

The supplied data/ directory holds the reference results. Select a different
output folder with --output-dir PATH. For a CMYK print PDF use --cmyk
instead of --rgb and install Ghostscript on PATH or set GHOSTSCRIPT_BIN.
See DATA_SOURCE.txt for score definitions and array ordering.
