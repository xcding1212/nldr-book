Figure 3.3: Representation and neighborhoods

Implementation: figure_3_3.py
Matching notebook: figure_3_3.ipynb
Approved simulation and neighborhoods: data/simulation_inputs.npz
Parameters and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display:
  python figure_3_3.py --rgb --output-dir outputs

Regenerate the observations, all neighbor sets, and original focal choice:
  python figure_3_3.py --recompute --rgb --output-dir outputs

The seed-44 simulation has 120 observations and three measured variables:
two informative biomarkers and a high-range laboratory measurement that is
independent of the generating factors. Both Euclidean five-neighbor sets
use all three variables. Standardization uses column means and sample SDs
(ddof=1). Self is excluded exactly once.

Panels (a) and (b) show only biomarker A and the laboratory measurement;
biomarker B is included in distance but is not displayed. The third panel
uses known generating coordinates for reference only, not a learned embedding.
Those coordinates are not used to choose neighbors or the focal observation.

The focal observation is the first one attaining minimum overlap between
the two neighbor sets. It is observation 1 (zero-based index 0) here, with
zero overlap. The case is deliberately selected to illustrate a contrast,
not a random or representative performance comparison. Standardization
does not always give scientifically preferable neighborhoods.

All approved observations, the focal point, and neighbor sets are preserved.
White panels use larger bold labels and markers. Raw-data links are orange
and dashed; standardized-data links are teal and solid, consistently in all
panels. A shared legend is below the plotting areas without overlap.

Reference data/ files are not overwritten. Generated data and metadata go
to outputs/data/ beside the script; --data-dir overrides this location.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

CMYK is the author script and notebook default. It requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen artwork
without Ghostscript. The public notebook uses RGB and local outputs/.

No external data or other book modules are required. The notebook calls
the same implementation. Exact regeneration and rendering require the
recorded library versions. No LaTeX is edited. The software license is not
yet specified.
