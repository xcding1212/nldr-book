Figure 4.1: Technical variation in imaging

Implementation: figure_4_1.py
Matching notebook: figure_4_1.ipynb
Reviewed schematic data: data/simulation_inputs.npz
Construction and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display:
  python figure_4_1.py --rgb --output-dir outputs

Regenerate the schematic with seed 20260906:
  python figure_4_1.py --recompute --rgb --output-dir outputs

This is a constructed illustration, not real imaging data. Forty-four
equally spaced clinical-state values define a hypothetical latent curve.
Independent Gaussian coordinate perturbations and a fixed site-2 shift
produce the observed configuration. Sites alternate along the state range,
giving 22 observations per site. This is a balanced construction, not
randomized site allocation or a claim about empirical clinical case mix.

All sites and panels use one color normalization. A given state has the
same color everywhere. Circle/square identities match between panels.
The coordinate limits and aspect ratio are also shared. No neighborhood
graph is drawn, and no neighborhood-error calculation is performed.

Markers have size 30 in (a) and 50 in (b), in Matplotlib points squared.
The difference improves visibility only; marker size does not encode data.
The Technical variation label is 12.5 pt bold in dark navy. Both the
colorbar and imaging-site legend are outside the data panels.

Reference data/ files are not overwritten. Generated data and metadata go
to outputs/data/ beside the script; --data-dir overrides this location.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
the artwork destination.

CMYK is the author script and notebook default. It requires Ghostscript
on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen artwork
without Ghostscript. The public notebook uses RGB and local outputs/.

No external data or other book modules are needed. The notebook calls
the same implementation. No LaTeX is edited. Exact rendering requires
the recorded library versions. The software license is not yet specified.
