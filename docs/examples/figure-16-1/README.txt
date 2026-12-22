Figure 16.1 | Heat flow on a cycle and a circle

In this folder, using Python 3.12:
    python -m pip install -r requirements.txt
    python figure_16_1.py --rgb --output-dir outputs

Alternatively, run all cells in figure_16_1.ipynb with the same Python
environment. It imports the script and independently checks the variance,
energy and relative errors. The experiment requires no external data,
random seed or files from other chapters.

The PNG and PDF appear in outputs/. The regenerated data are written
to outputs/data/ without changing the supplied reference files in data/.
See DATA_SOURCE.txt for formulas, field names and display conventions.

For a CMYK print PDF, use --cmyk instead of --rgb and install Ghostscript
on PATH or set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.
