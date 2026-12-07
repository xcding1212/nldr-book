Figure 4.2: Random noise, neighborhood changes, and batch shift

Implementation: figure_4_2.py
Matching notebook: figure_4_2.ipynb
Reviewed simulation: data/simulation_inputs.npz
Construction: data/simulation_inputs.json and DATA_SOURCE.txt

Install with Python 3.12:
  python -m pip install -r requirements.txt

Reproduce the approved display from the archived inputs:
  python figure_4_2.py --rgb --output-dir outputs

Regenerate the original simulation, full-dimensional graphs, and PCA fits:
  python figure_4_2.py --recompute --rgb --output-dir outputs

The 108 observations share one latent curve in 40-dimensional space.
Panel (b) adds independent Gaussian coordinate noise with SD 0.15.
Panel (c) adds a batch shift to the SAME noisy vectors. Batches alternate
along state, with 54 observations each; this balanced construction is not
randomized allocation. It is synthetic data, not a real patient analysis.

PCA is used only to display panels (b) and (c), with separate fits, column
centering, and no standardization. The display limits and aspect ratios
match, but the principal axes differ. Neither display supplies the 3-NN
graph: distances are calculated in all 40 dimensions with self excluded.

Red dashed edges are 12 deterministically selected noisy-graph edges that
are absent from the latent graph. They show neighborhood disagreements,
not necessarily large latent separations or scientific errors. The display
is not an error-rate estimate. The actual graph counts and selection rule
are recorded in DATA_SOURCE.txt and data/simulation_inputs.json.

All panels share one color normalization. Marker sizes are 16 in (a) and
44 in (b) and (c), in Matplotlib points squared, for legibility only.
The colorbar and graph/batch keys are outside the data panels.

Reference data/ files are not overwritten. New data and metadata go to
outputs/data/ beside the script; --data-dir overrides this destination.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

The author script and notebook default to CMYK. This requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen export.
The public notebook uses RGB mode and local outputs/ without Ghostscript.
No other book modules or external data downloads are required.

PCA signs can differ across numerical environments. The archived input
coordinates preserve the reviewed orientations. Exact rendering requires
the recorded library versions. The software license is not yet specified.
No LaTeX or Word document is edited by this example.
