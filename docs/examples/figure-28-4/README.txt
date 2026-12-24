Figure 28.4: How gene scaling changes a display
Compare protein concordance and depth association with and without gene standardization, holding the cells and gene list fixed.

Offline replay (Python 3.12):
  python -m pip install -r requirements.txt
  python figure_28_4.py --rgb
Or run figure_28_4.ipynb in the extracted folder. It imports the adjacent
script to keep all plot settings in sync. PNG and PDF files go to outputs/.
Use --cmyk with Ghostscript installed to create the print PDF.

For UMAP, omitting gene scaling changes the linear depth association from 0.103 to 0.034, while protein concordance changes from 0.645 to 0.649.
For diffusion maps, both measures increase. A higher protein score does not imply a smaller association with RNA depth.

data/experiment.json records the settings, all scores, versions and source hashes.
data/scores.csv contains one row for each of 56 method/condition combinations.
data/table_28_1.csv and data/table_28_2.csv give both tables and the 30-PC baseline.
The plot summarizes saved diagnostics, without individual cell measurements.

Optional full reanalysis (slow):
  python -m pip install -r requirements-refit.txt
  python figure_28_4.py --recompute --rgb --output-dir fresh
This uses reanalysis.py to fetch the two original GEO archives and validate
their SHA-256 hashes. To work offline, put both originals in fresh/reanalysis/raw/.
All 14 pipelines are run, including 3 thinning seeds per probability. Reuse
fresh/reanalysis/raw/ across runs if desired. It does not overwrite the bundled
data. Stochastic results can change with software versions and hardware.
See DATA_SOURCE.txt for attribution. Do not redistribute the local raw cache.
