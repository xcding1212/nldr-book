Figure 28.3: RNA and protein on the same UMAP
Compare CD3E, CD19 and CD14 RNA with the corresponding protein channels, keeping every cell at the same position across all six panels.

Offline replay (Python 3.12):
  python -m pip install -r requirements.txt
  python figure_28_3.py --rgb
Or run figure_28_3.ipynb in the extracted folder. It imports the adjacent
script to keep all plot settings in sync. PNG and PDF files go to outputs/.
Use --cmyk with Ghostscript installed to create the print PDF.

Read down each column. CD3E RNA and CD3 protein are related measurements, not identical molecular quantities.
Cells with detected transcripts are drawn last. The protein scale is the same as in Figure 28.2. Color limits affect the display only.

data/experiment.json records the settings, all scores, versions and source hashes.
data/scores.csv contains one row for each of 56 method/condition combinations.
data/table_28_1.csv and data/table_28_2.csv give both tables and the 30-PC baseline.
data/display.npz contains only the derived inputs needed for this figure.

Optional full reanalysis (slow):
  python -m pip install -r requirements-refit.txt
  python figure_28_3.py --recompute --rgb --output-dir fresh
This uses reanalysis.py to fetch the two original GEO archives and validate
their SHA-256 hashes. To work offline, put both originals in fresh/reanalysis/raw/.
All 14 pipelines are run, including 3 thinning seeds per probability. Reuse
fresh/reanalysis/raw/ across runs if desired. It does not overwrite the bundled
data. Stochastic results can change with software versions and hardware.
See DATA_SOURCE.txt for attribution. Do not redistribute the local raw cache.
