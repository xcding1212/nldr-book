Figure 29.4. How spatial weight changes the comparison
Follow four criteria as the spatial contribution increases from zero to one in each cortical section.

Python 3.12. Extract the entire package and run from that directory:
  python -m pip install -r requirements.txt
  python figure_29_4.py --rgb
Alternatively open figure_29_4.ipynb and run all cells.
The notebook imports this same plotting script. Outputs are written to outputs/.
No download is needed for this redraw.
For a CMYK PDF use --cmyk instead of --rgb with Ghostscript installed.

For a new analysis, run:
  python -m pip install -r requirements-refit.txt
  python figure_29_4.py --recompute --output-dir outputs/fresh
This retrieves the pinned study files and verifies SHA-256 checksums before
fitting all settings. If downloaded already, set DLPFC_RAW to the raw directory.
Allow several minutes and ample disk space. Numerical libraries can change
fitted coordinates. Publication data stay unchanged in data/.

Tables 29.1 and 29.2 are in CSV format. data/scores.csv covers all 66
section/setting/dimension combinations, including three positional disruptions.
eta denotes spatial weight; ks is spatial neighbor count before symmetrization.
K-means uses all retained coordinates, not just the two shown in a projection.
Spatial smoothing can reduce both fragmentation and boundary resolution. Read the lower two panels together.
The scores file also gives dimension, neighbor-count and coordinate-permutation checks for both sections.
