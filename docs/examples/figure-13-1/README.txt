Figure 13.1: LTSA and Hessian LLE on two Swiss rolls

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_13_1.py --rgb --output-dir outputs

The default command draws the figure from the supplied coordinates.
To regenerate both samples and recompute all four embeddings:
  python figure_13_1.py --recompute --rgb --output-dir outputs

Alternatively, run figure_13_1.ipynb in Jupyter with the same Python
environment. The notebook imports the script and recomputes by default.
This example uses NumPy and SciPy for the eigendecomposition.
Roundoff can affect the ordering of nearly tied neighbors. Use the
archived coordinates to reproduce the reviewed view without fitting.

The PDF and PNG, plus a supplementary PNG showing the normalized
reference grids, go to outputs/. Numerical arrays and
diagnostics go to outputs/data/. The supplied data/ directory is
unchanged. No external data or other book modules are required.

For print, use --cmyk instead of --rgb with Ghostscript on PATH, or
set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, fitting and diagnostic details.
