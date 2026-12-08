Figure 5.1: The noiseless manifold hypothesis

Implementation: figure_5_1.py
Matching notebook: figure_5_1.ipynb
Reviewed coordinates and drawing mesh: data/simulation_inputs.npz
Construction: data/simulation_inputs.json and DATA_SOURCE.txt

Install with Python 3.12:
  python -m pip install -r requirements.txt

Reproduce the approved display from the archived coordinates:
  python figure_5_1.py --rgb --output-dir outputs

Regenerate the deterministic grid and analytic mapping:
  python figure_5_1.py --recompute --rgb --output-dir outputs

This is a constructed forward mapping, not an embedding algorithm fitted
to data or a claim that latent coordinates can be recovered in practice.
The same 608 points are shown before and after a smooth map from a latent
square in two dimensions to a curved surface in three dimensions. No noise,
random sampling, external dataset, or other book module is used.

The 192-by-32 background mesh draws the analytic surface. It is not
additional observed data and is not a surface estimated from the dots.
Point color represents the first latent coordinate, using one shared
normalization and colormap. Depth shading is disabled. Marker sizes are
18 in the latent panel and 5 in the observed panel, in points squared.
These sizes improve legibility and do not encode data.

The 3D camera uses elevation 25 degrees and azimuth -135 degrees, with
equal coordinate units. The bounding-box frame is removed. A separate
three-arrow key follows the positive coordinate directions in that camera
view. Its shared origin is a direction guide, not the numerical data origin
or a coordinate scale. All labels are outside the plotted samples.

Reference data/ files are not overwritten. New arrays and metadata go to
outputs/data/ beside the script; --data-dir overrides this destination.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

The author script and notebook default to CMYK. This requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen export.
The public notebook uses RGB mode and local outputs/ without Ghostscript.
Exact rendering requires the recorded library versions. No LaTeX or Word
document is edited. The software license is not yet specified.
