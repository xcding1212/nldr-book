Figure 11.2: UMAP on the clustered cylindrical strip

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_11_2.py --rgb --output-dir outputs

The default command draws the figure from the supplied coordinates.
To regenerate the 797 points and refit all three UMAP configurations:
  python figure_11_2.py --recompute --rgb --output-dir outputs

Alternatively, run figure_11_2.ipynb in Jupyter with the same Python
environment. The notebook imports the script and refits by default.
The first run can take longer while Numba compiles the UMAP routines.
Different platforms can produce slightly different fits. Use the
archived coordinates to reproduce the reviewed view without fitting.

The PDF and PNG are written to outputs/; the numerical arrays and
diagnostics go to outputs/data/. The supplied data/ directory is
unchanged. No external data or other book modules are required.

For print, use --cmyk instead of --rgb with Ghostscript on PATH, or
set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, fitting and diagnostic details.
