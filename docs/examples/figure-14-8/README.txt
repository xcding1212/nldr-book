Figure 14.8 | Handwritten digits: PCA through Laplacian eigenmaps

With Python 3.12, unzip this example and run in its folder:
  python -m pip install -r requirements.txt
  python figure_14_8.py --rgb --output-dir outputs

Alternatively run figure_14_8.ipynb from the same folder.
Both entry points use the reviewed fits and scikit-learn's bundled digits.
No additional dataset download is required. The PDF and PNG go to outputs/.
The coordinates, neighbor scores and metadata go to outputs/data/.

To refit from the pixels at the chapter's central parameter settings:
  python figure_14_8.py --recompute --rgb --output-dir outputs/refit
Numerical libraries may change signs, rotations or optimization paths.
Inset boxes are chosen for the reviewed maps. A refit with no free corner
omits the inset rather than obscuring points. Use the supplied coordinates
to recover the published views. For CMYK PDFs use --cmyk instead of --rgb
and install Ghostscript on PATH or set GHOSTSCRIPT_BIN.
See DATA_SOURCE.txt for provenance and the scoring protocol.
