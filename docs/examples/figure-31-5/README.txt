Figure 31.5: What changes when measurements are removed?

Left: original training neighbors retained across 48 test windows. Right: normalized reconstruction error on the 47 windows with creatinine. Each retention probability below one uses 30 paired draws.

Python 3.12. Extract the folder first. For an offline redraw after installation:
python -m pip install -r requirements.txt
python figure_31_5.py --rgb --output-dir outputs
Or run figure_31_5.ipynb in this folder with the same environment.
For a CMYK PDF, replace --rgb with --cmyk and install Ghostscript on PATH
or set GHOSTSCRIPT_BIN. PNG files are always RGB.

The notebook uses the script beside it. The archive includes derived inputs
and summaries, not raw patient records. See DATA_SOURCE.txt and ODbL.txt.
Table 31.1 counts distinct people and units per split; readmissions apply
only to UCI. Table 31.2 lists test scores, with the last two columns averaged
over 30 paired thinnings at q=0.5. R15 is a fraction. The input baseline
uses 30 PCs (encounters) or 15 PCs (windows); PCA, Diffusion and UMAP use
ten coordinates for assessment. Content and Joint are uncompressed.
weights.csv: gamma, mean R15 vs gamma=1, and matches for query one.
replicates.csv: one row per method at q=1, then 30 per q below one;
the same event draws are used across methods and nested across q.
NRMSE is log-creatinine RMSE divided by its observed training SD.
The maps are training-only displays, not test projections or classifiers.

Optional: run the full analysis from the two public data sources using curl:
python -m pip install -r requirements-refit.txt
python figure_31_5.py --recompute --rgb --output-dir outputs/fresh
This downloads study archives and fits both studies in outputs/fresh.
Use an empty directory for each fresh run. It writes additional intermediate
files locally; do not publish those source records. Floating-point libraries
and systems can affect fitted coordinates. See reanalysis.py for seeds.
