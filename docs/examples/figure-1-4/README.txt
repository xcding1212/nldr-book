Figure 1.4: Sensitivity of PBMC t-SNE displays to perplexity

Implementation: figure_1_4.py
Matching notebook: figure_1_4.ipynb
Reviewed coordinates and provenance: data/
Dataset attribution and reuse information: DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display without downloading raw data:
  python figure_1_4.py --rgb --output-dir outputs

The three panels display the same 2,700 PBMC cells at perplexities 5, 35, and
75. Colors are eight unsupervised clusters, not definitive cell-type labels.
Only perplexity changes; preprocessing, PCA input, colors, and random seed
are fixed. Each panel has its own coordinate scale. Changes in apparent
spacing should not automatically be interpreted as changes in biology.

The script and notebook share one implementation. Archived display coordinates
were recovered from the original vector artwork at finite PDF precision.
The middle panel matches the t-SNE display in Figure 1.2.

To download the original public counts if needed and refit all three displays:
  python figure_1_4.py --recompute --rgb --output-dir outputs

The original pipeline normalizes each cell to 10,000 counts, applies log1p,
selects 2,000 genes by variance, and fits 30 principal components. K-means uses
eight clusters, 20 starts, and seed 7. t-SNE uses the same 30 PCs, PCA
initialization, automatic learning rate, 1,000 iterations, and seed 7.
Numerical and optimization differences can affect a refitted display.

Inside the publisher project, default output goes to bookpub/figures and
refitting can reuse the shared PBMC raw-data cache. Elsewhere, output goes to
outputs/ beside the script and refitting downloads counts under data/raw/.
An explicit --output-dir overrides the default. Raw counts are not bundled.

The author notebook and script default to CMYK PDF export, which requires
Ghostscript on PATH or GHOSTSCRIPT_BIN pointing to its executable. Use --rgb
or cmyk=False for screen export without Ghostscript. The public notebook uses
RGB mode and local outputs/. No LaTeX file is edited by this example.

The software license has not yet been specified.

Public download: this notebook explicitly uses RGB mode and outputs/.
