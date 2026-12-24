Figure 28.2: RNA-only embeddings and held-out CD3
Compare four displays of the same 2,500 cells. The CD3 protein measurements supply the colors only after the RNA maps are fixed.

Offline replay (Python 3.12):
  python -m pip install -r requirements.txt
  python figure_28_2.py --rgb
Or run figure_28_2.ipynb in the extracted folder. It imports the adjacent
script to keep all plot settings in sync. PNG and PDF files go to outputs/.
Use --cmyk with Ghostscript installed to create the print PDF.

The CD3 pattern is visible across all four displays. No protein measurement determined the map or the cells shown.
On these cells, t-SNE retains 28.4% of the input neighbors and UMAP 19.3%. Their protein concordances are much closer: 0.647 and 0.645.

data/experiment.json records the settings, all scores, versions and source hashes.
data/scores.csv contains one row for each of 56 method/condition combinations.
data/table_28_1.csv and data/table_28_2.csv give both tables and the 30-PC baseline.
data/display.npz contains only the derived inputs needed for this figure.

Optional full reanalysis (slow):
  python -m pip install -r requirements-refit.txt
  python figure_28_2.py --recompute --rgb --output-dir fresh
This uses reanalysis.py to fetch the two original GEO archives and validate
their SHA-256 hashes. To work offline, put both originals in fresh/reanalysis/raw/.
All 14 pipelines are run, including 3 thinning seeds per probability. Reuse
fresh/reanalysis/raw/ across runs if desired. It does not overwrite the bundled
data. Stochastic results can change with software versions and hardware.
See DATA_SOURCE.txt for attribution. Do not redistribute the local raw cache.
