Figure 14.7 | Sensitivity of ten-neighbor overlap on a Swiss roll

Keep this folder intact. Use Python 3.12 in a fresh environment:
  python -m pip install -r requirements.txt
  python figure_14_7.py --rgb --output-dir outputs
  python uneven.py --rgb --output-dir outputs

The first command after installation redraws Figure 14.7, the three enlarged
single-factor views and a CSV summary. The second draws BOTH companion panels
for uneven sampling; these are supplements, not Figures 14.8 and 14.9.
Run figure_14_7.ipynb and uneven.ipynb for the same analysis in Jupyter.
The shared implementation is in swiss_methods.py. No download is needed.
To make CMYK PDFs instead, replace --rgb with --cmyk and install Ghostscript
on PATH or set GHOSTSCRIPT_BIN. PNG previews always stay in RGB.

To repeat the simulations instead of reading the supplied results:
  python uneven.py --recompute --output-dir outputs/refit
  python figure_14_7.py --recompute --output-dir outputs/refit

The first refits the ten maps for the illustrated sample. The second runs
3,000 fits (15 settings x 20 samples x 10 methods) and can take a long time.
Use a separate output directory. Floating point differences can affect
eigenspaces and stochastic optimization, even with the same seeds.
See DATA_SOURCE.txt for sampling, settings and score definitions.
