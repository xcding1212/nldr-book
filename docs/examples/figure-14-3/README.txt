Figure 14.3: Swiss roll with a sampling gap: PCA through Laplacian eigenmaps

From this folder with Python 3.12:
  python -m pip install -r requirements.txt
  python figure_14_3.py --rgb --output-dir outputs

To regenerate the sample and fit all five methods:
  python figure_14_3.py --recompute --rgb --output-dir outputs/refit

Alternatively, open figure_14_3.ipynb in Jupyter with the same
Python environment. It runs both calculations. Use the supplied
coordinates for the exact book view; floating-point differences,
eigenvector signs and optimizer behavior can vary across systems.

The output folder contains the PDF, PNG and a data subfolder with
coordinates and scores. Use an output folder separate from the example.
For print, use --cmyk with Ghostscript on PATH or set GHOSTSCRIPT_BIN.
See DATA_SOURCE.txt for the sampling and fitting protocol.
