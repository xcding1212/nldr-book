Figure 14.12 | Sensitivity to fitting scale

In this folder run:
    python -m pip install -r requirements.txt
    python figure_14_12.py --rgb
Or open figure_14_12.ipynb in the same folder and run all cells.
Use --cmyk instead of --rgb for a print PDF (requires Ghostscript).

The example recomputes exact Euclidean ten-neighbor lists from the
archived coordinates. Self is excluded and distance ties are broken by
row index. It does not refit the embeddings. No additional data download
is needed. The outputs folder receives the artwork and a CSV of scores.

data/scale_comparison_12.npz: reference arrays and unaligned embeddings
named dataset_method_scale_seed. The main display uses seed zero where
applicable. Extra t-SNE and UMAP fits at q=24 use seeds 1 and 2.
data/scale_comparison_12.json: reference scores, between-scale overlap,
and the three pairwise seed comparisons (0/1, 0/2, 1/2).
data/scale_scores.csv: eight methods on each of the three samples.
data/fit_times.csv: original measured seconds for the ten methods at
the main settings, including the two baselines. No repeated timing
averages. Single thread; includes method-specific graphs and operators;
excludes shared preprocessing, scoring, plotting, cache access and
first-call compilation. These are implementation-specific measurements,
not estimates of asymptotic cost. See the JSON for the recorded environment.
