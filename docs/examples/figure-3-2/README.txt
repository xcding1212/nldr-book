Figure 3.2: Ambient and effective dimension

Implementation: figure_3_2.py
Matching notebook: figure_3_2.ipynb
Approved simulated observations and PCA: data/simulation_inputs.npz
Parameters and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display:
  python figure_3_2.py --rgb --output-dir outputs

Regenerate the original observations and PCA:
  python figure_3_2.py --recompute --rgb --output-dir outputs

The seed-31 simulation has 360 observations and 50 measured variables,
with a two-factor signal plus independent Gaussian noise. Both factors
are correlated; the second includes an independent Gaussian innovation.
PCA uses column-centered observations divided by sample SD (ddof=1).

Panel (a) shows all 50 variables and 360 standardized observations.
Columns are sorted by the known first generating factor, not by PCA.
The horizontal positions are ordered display positions, not original IDs.
Heatmap colors outside +/-2.4 are clipped, as indicated by the colorbar
extensions. Panel (b) shows the first two PCA scores, colored by the known
first generating factor. It is not an estimated biological or latent label.
Panel (c) shows all 50 explained-variance proportions. The first two account
for 78.9963% (displayed as 79.0%) of total standardized variance. Noise adds
variation beyond them; the observed matrix is not exactly rank two.

The observations, PCA scores, explained-variance values, and approved layout
are preserved. Only heatmap columns are reordered. Both colorbars and the
combined-variance annotation are below the plotting areas. Panel headings,
axis labels, and tick numbers are bold, with no overall title.

Reference data/ files are not overwritten. Generated data and metadata go
to outputs/data/ beside the script; --data-dir overrides this location.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

CMYK is the author script and notebook default. It requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen artwork
without Ghostscript. The public notebook uses RGB and local outputs/.

No external data or other book modules are required. The notebook calls
the same implementation. SVD signs and rendering can vary across library
versions; the included approved coordinates avoid an unnecessary PCA refit.
No LaTeX is edited. The software license is not yet specified.
