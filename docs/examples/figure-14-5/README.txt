Figure 14.5: PCA, classical MDS, Isomap, LLE and Laplacian eigenmaps on the Stanford Bunny

From the extracted folder with Python 3.12:
  python -m pip install -r requirements.txt
  python figure_14_5.py --rgb --output-dir outputs

To resample the mesh, refit and compute all scores from scratch:
  python figure_14_5.py --recompute --rgb --output-dir outputs/refit

The Jupyter notebook figure_14_5.ipynb executes both options using
the accompanying script. The refit can take several minutes. For the
reviewed view use the supplied coordinates: numerical environments
can affect eigenvector signs or stochastic optimization.

Each command writes a PDF, an RGB PNG, numerical arrays and scores
inside the chosen output folder. The supplied data are self-contained.
For print use --cmyk instead of --rgb with Ghostscript on PATH or
set GHOSTSCRIPT_BIN to its executable.

Bunny mesh: Stanford University Computer Graphics Laboratory.
See DATA_SOURCE.txt for attribution, conditions and numerical details.
