Figure 7.2: Neighborhood selection on a Swiss roll

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_7_2.py --rgb --output-dir outputs

To regenerate all 378 points and six graphs instead of loading data/:
  python figure_7_2.py --recompute --rgb --output-dir outputs

Open figure_7_2.ipynb in Jupyter with the same environment to run the
reconstruction and inspect the component, edge, and cross-fold counts.
The script and notebook share one implementation. No download is needed.

The PDF and PNG go to outputs/. Rebuilt arrays and summary counts go to
outputs/data/, leaving the reviewed data/ intact. Use --cmyk in place of
--rgb for a print PDF with Ghostscript on PATH, or set GHOSTSCRIPT_BIN to
the Ghostscript executable. The PNG remains RGB.

See DATA_SOURCE.txt for the construction and array keys.
