Figure 1.2: PCA and t-SNE for PBMC 3K

Finalized implementation: figure_1_2.py
Matching notebook: figure_1_2.ipynb
Required archived coordinates and provenance: data/
Dataset attribution and license: DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display without downloading raw data:
  python figure_1_2.py --rgb --output-dir outputs

The script and notebook share one implementation. The default output goes to
bookpub/figures when the code is in the publisher project, otherwise to outputs/
beside the script. An explicit --output-dir always overrides that default.

CMYK is the default for the author notebook and script. It requires Ghostscript
on PATH or GHOSTSCRIPT_BIN pointing to its executable. For an RGB preview and
PDF with no Ghostscript requirement, use --rgb or cmyk=False in the notebook.

The two panels use the same 2,700 cells and eight unsupervised clusters. The
reviewed coordinates are preserved from the original vector artwork so that
formatting revisions do not change the displayed embedding. The JSON file
records provenance and hashes; these are display coordinates, not raw counts.
Cluster numbers are not definitive cell-type annotations.

To refit from the original public count matrix instead of using the archive:
  python figure_1_2.py --recompute --rgb --output-dir outputs

The unchanged pipeline library-normalizes to 10,000 counts, applies log1p,
selects 2,000 genes by variance, and fits 30 principal components. K-means uses
eight clusters, 20 starts, and seed 7. t-SNE uses the 30 PCs, perplexity 35,
PCA initialization, automatic learning rate, 1,000 iterations, and seed 7.
Small numerical differences can change a refitted t-SNE configuration.

Recomputation reuses the existing shared PBMC matrix in the book project when
available; outside it, raw files are downloaded under data/raw/. Raw counts
are not bundled. Refer to DATA_SOURCE.txt for original data and reuse terms.
No LaTeX file is edited. The software license has not yet been specified.

Public download: this notebook explicitly uses RGB mode and outputs/.
