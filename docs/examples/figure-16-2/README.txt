Figure 16.2 and Table 16.1 | Two relaxation scales on a graph with a bottleneck

Run from this folder in a Python environment:
    python -m pip install -r requirements.txt
    python figure_16_2.py --rgb --output-dir outputs

Alternatively, run all cells in figure_16_2.ipynb with the same environment.
The notebook calls the same script and displays the figure and table.

The script writes graph_operator_bottleneck.png and .pdf under outputs/
and the CSV, JSON and NumPy archive under outputs/data/. The supplied data/
folder contains reference values. No downloads or random seeds are needed.
For a print PDF use --cmyk instead of --rgb. This option needs Ghostscript
on PATH or the executable path in GHOSTSCRIPT_BIN.

The last table column multiplies the unrounded gap and half-excess time.
The relative excess in panel (d) is 100 * (cut_bound / spectral_gap - 1).
See DATA_SOURCE.txt for definitions and checks.
