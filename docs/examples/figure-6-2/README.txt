Figure 6.2: Classical MDS fit diagnostics

Implementation: figure_6_2.py; matching notebook: figure_6_2.ipynb.
Reviewed data and fit: data/simulation_inputs.npz.
Model and calculation: DATA_SOURCE.txt and data/simulation_inputs.json.

Install using Python 3.12:
  python -m pip install -r requirements.txt

Reproduce the approved display from its archived fit:
  python figure_6_2.py --rgb --output-dir outputs

Regenerate the simulation and MDS fit:
  python figure_6_2.py --recompute --rgb --output-dir outputs

The 72 synthetic observations have four measured coordinates and three known
simulation groups. Classical MDS uses their Manhattan (L1) dissimilarities,
without taking the square root, and retains two positive eigen-directions.
Colors identify the known simulation groups, not clusters inferred by MDS.

The four panels show the input matrix, two-dimensional MDS coordinates,
all 2,556 distinct pairs in a Shepard diagram, and all 72 signed eigenvalues
of the doubly centered squared-dissimilarity matrix. Equal coordinate units
are used in the MDS and Shepard panels. No coordinates or dissimilarities
are rescaled, smoothed, or aligned for display.

The spectrum uses a symmetric-log axis with linear threshold 1.0 and linear
scale 0.7. The separate n * eps * max(abs(eigenvalues)) roundoff threshold
affects marker colors only. No signed eigenvalues are clamped or replaced
by absolute values. This tolerance is not a statistical selection rule.
For the reviewed fit, 33 eigenvalues are positive, 38 negative, and one is
at floating-point roundoff level. All 72 remain saved and plotted.

Substantive negative eigenvalues rule out an exact Euclidean realization
of these input dissimilarities in any dimension. Shepard deviations assess
the chosen two-dimensional Euclidean fit, including both truncation and
non-Euclidean input geometry. Manhattan distance is still a valid metric.

Reference data/ files are preserved. Newly generated arrays and metadata go
to outputs/data/ beside the script; --data-dir overrides this destination.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script; --output-dir overrides it.

The author script and notebook default to CMYK. Ghostscript must be on PATH
or specified by GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen export.
The public notebook uses RGB and local outputs/, without Ghostscript.
No external dataset or other book module is required. Eigenvector orientation
may vary across environments; archived coordinates preserve the reviewed view.
No LaTeX is edited. The software license is not yet specified.
