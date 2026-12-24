Figure 28.5: Sensitivity to RNA count thinning
Compare frozen and refitted feature pipelines after keeping RNA molecules with probabilities 0.50 and 0.25.

Offline replay (Python 3.12):
  python -m pip install -r requirements.txt
  python figure_28_5.py --rgb
Or run figure_28_5.ipynb in the extracted folder. It imports the adjacent
script to keep all plot settings in sync. PNG and PDF files go to outputs/.
Use --cmyk with Ghostscript installed to create the print PDF.

At 25% retention, t-SNE keeps 14.8% of its initial neighbors with frozen preprocessing and 7.9% after refitting. The protein scores are 0.620 and 0.572.
The error bars represent sample standard deviations over three thinnings of the same matrix. They do not measure uncertainty across donors.

data/experiment.json records the settings, all scores, versions and source hashes.
data/scores.csv contains one row for each of 56 method/condition combinations.
data/table_28_1.csv and data/table_28_2.csv give both tables and the 30-PC baseline.
The plot summarizes saved diagnostics, without individual cell measurements.

Optional full reanalysis (slow):
  python -m pip install -r requirements-refit.txt
  python figure_28_5.py --recompute --rgb --output-dir fresh
This uses reanalysis.py to fetch the two original GEO archives and validate
their SHA-256 hashes. To work offline, put both originals in fresh/reanalysis/raw/.
All 14 pipelines are run, including 3 thinning seeds per probability. Reuse
fresh/reanalysis/raw/ across runs if desired. It does not overwrite the bundled
data. Stochastic results can change with software versions and hardware.
See DATA_SOURCE.txt for attribution. Do not redistribute the local raw cache.
