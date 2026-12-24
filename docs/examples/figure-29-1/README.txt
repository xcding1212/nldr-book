Figure 29.1. Tissue morphology and molecular measurements
Compare the same field of view in histology, RNA depth, cortical annotations and expression of a reserved gene.

Python 3.12. Extract the entire package and run from that directory:
  python -m pip install -r requirements.txt
  python figure_29_1.py --rgb
Alternatively open figure_29_1.ipynb and run all cells.
The notebook imports this same plotting script. Outputs are written to outputs/.
The first redraw retrieves one histology image. A verified local copy can be supplied in DLPFC_RAW.
For a CMYK PDF use --cmyk instead of --rgb with Ghostscript installed.

For a new analysis, run:
  python -m pip install -r requirements-refit.txt
  python figure_29_1.py --recompute --output-dir outputs/fresh
This retrieves the pinned study files and verifies SHA-256 checksums before
fitting all settings. If downloaded already, set DLPFC_RAW to the raw directory.
Allow several minutes and ample disk space. Numerical libraries can change
fitted coordinates. Publication data stay unchanged in data/.

Tables 29.1 and 29.2 are in CSV format. data/scores.csv covers all 66
section/setting/dimension combinations, including three positional disruptions.
eta denotes spatial weight; ks is spatial neighbor count before symmetrization.
K-means uses all retained coordinates, not just the two shown in a projection.
Read each panel at the same tissue location. WM means white matter; L1 to L6 are cortical layers.
The histology panel comes from the HumanPilot study. Redrawing this panel retrieves its original image and verifies the published package checksum.
