Figure 28.1: RNA quality and explained variance
Inspect the human RNA fraction, the quality filters and the variance retained by 30 principal components in the CBMC cohort.

Offline replay (Python 3.12):
  python -m pip install -r requirements.txt
  python figure_28_1.py --rgb
Or run figure_28_1.ipynb in the extracted folder. It imports the adjacent
script to keep all plot settings in sync. PNG and PDF files go to outputs/.
Use --cmyk with Ghostscript installed to create the print PDF.

The 8,617 matched barcodes yield 8,003 eligible barcodes. A fixed random sample of 2,500 cells supplies the embedding input.
The 30 retained PCs explain 11.8% of the variance in the 2,000 standardized genes. The red dashed lines mark the human-fraction and detected-gene cutoffs.

data/experiment.json records the settings, all scores, versions and source hashes.
data/scores.csv contains one row for each of 56 method/condition combinations.
data/table_28_1.csv and data/table_28_2.csv give both tables and the 30-PC baseline.
data/display.npz contains only the derived inputs needed for this figure.

Optional full reanalysis (slow):
  python -m pip install -r requirements-refit.txt
  python figure_28_1.py --recompute --rgb --output-dir fresh
This uses reanalysis.py to fetch the two original GEO archives and validate
their SHA-256 hashes. To work offline, put both originals in fresh/reanalysis/raw/.
All 14 pipelines are run, including 3 thinning seeds per probability. Reuse
fresh/reanalysis/raw/ across runs if desired. It does not overwrite the bundled
data. Stochastic results can change with software versions and hardware.
See DATA_SOURCE.txt for attribution. Do not redistribute the local raw cache.
