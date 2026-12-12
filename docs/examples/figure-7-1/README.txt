Figure 7.1: Geodesic distance on a Swiss roll

Use Python 3.12. From the extracted example directory:
  python -m pip install -r requirements.txt
  python figure_7_1.py --rgb --output-dir outputs

Rebuild the sample, the weighted radius graph, and the shortest path:
  python figure_7_1.py --recompute --rgb --output-dir outputs

The matching notebook figure_7_1.ipynb uses the same Python functions and
recomputes the example. Run it with a Jupyter frontend in this environment.
The default script uses the archived example in data/. No external dataset
or book module is needed. Outputs include the PDF, a screen PNG, the arrays
and a numerical summary. All new data go under the output directory.

Use --cmyk in place of --rgb to prepare a CMYK PDF with Ghostscript on PATH
or set GHOSTSCRIPT_BIN to the Ghostscript executable. The PNG remains RGB.

See DATA_SOURCE.txt for the construction, interpretation and array keys.
