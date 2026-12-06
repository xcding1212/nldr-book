Figure 3.1: Geometric patterns in data

Implementation: figure_3_1.py
Matching notebook: figure_3_1.ipynb
Approved simulated observations: data/simulation_inputs.npz
Parameters and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved figure:
  python figure_3_1.py --rgb --output-dir outputs

Regenerate the original observations:
  python figure_3_1.py --recompute --rgb --output-dir outputs

Panel (a) has three anisotropic Gaussian groups with 260 points each.
Panel (b) has 780 noisy observations along a sinusoidal curve; color denotes
the generating factor. Panel (c) has a shared trunk of 220 observations
and two branches of 270 observations each. These are three separate
simulated datasets, not three embeddings of the same sample. Coordinates
have arbitrary units. Categorical colors in (a) and (c) do not refer to the
factor shown by the colorbar in (b), or to corresponding observations.
The branching example is geometric, not an inference of time or biology.

The original seed-23 RNG order, observations, categorical colors, and
continuous factor are retained. The figure has no overall title. Panel
headings, axis labels, and tick labels are bold. Legends are in separate
strips below (a) and (c), outside the plotting areas. A horizontal colorbar
below (b) avoids squeezing the middle plot.

Reference data/ files are not overwritten. Generated data and metadata go
to outputs/data/ beside the script; --data-dir overrides this location.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere, it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

CMYK is the author script and notebook default. It requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen artwork
without Ghostscript. The public notebook uses RGB and local outputs/.

No external data or other book modules are required. The notebook calls
the same script. No LaTeX is edited. Exact rendering requires the pinned
numerical and plotting versions. The software license is not yet specified.
