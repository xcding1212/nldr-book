Figure 15.4 and Table 15.1 | Directional coverage and tangent-plane error

In this folder, using Python 3.12:
    python -m pip install -r requirements.txt
    python figure_15_4.py --rgb --output-dir outputs

Or run all cells of figure_15_4.ipynb with the same Python environment.
The notebook calls the script, checks the diagnostics and displays the
figure and table. The script reconstructs both samples and all five
graphs. No external data or files from other chapters are required.

The screen PNG and PDF are in outputs/. Regenerated summary statistics,
per-patch arrays and table_15_1.csv are in outputs/data/. The supplied
data/ files are reference copies. See DATA_SOURCE.txt for definitions.

For a CMYK print PDF, use --cmyk in place of --rgb with Ghostscript
on PATH or GHOSTSCRIPT_BIN set to its executable. PNGs remain RGB.
