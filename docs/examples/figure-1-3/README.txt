Figure 1.3: Six dimension-reduction methods on the same Swiss-roll sample

Implementation: figure_1_3.py
Matching notebook: figure_1_3.ipynb
Reviewed coordinates and provenance: data/
Simulation and numerical settings: DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the approved display without an external data download:
  python figure_1_3.py --rgb --output-dir outputs

The script and notebook share one implementation. The archive preserves all
six displayed embeddings from the original vector artwork at PDF precision.
Color consistently identifies the Swiss-roll parameter, not cluster labels.
The figure illustrates different objectives, not a universal method ranking.

To regenerate the simulation and refit the original algorithms:
  python figure_1_3.py --recompute --rgb --output-dir outputs

Refitting may differ from the archived display because of numerical library
versions, optimization, eigenvector signs, or rotations. The full numerical
pipeline and parameter settings remain unchanged. See DATA_SOURCE.txt.

The default output goes to bookpub/figures inside the publisher project,
otherwise to outputs/ beside the script. An explicit --output-dir overrides
this default. The notebook distributed on the website explicitly uses local
outputs/ and RGB mode; the author notebook uses the publisher CMYK default.

CMYK PDF export requires Ghostscript on PATH or GHOSTSCRIPT_BIN pointing to
its executable. Use --cmyk for CMYK or --rgb for screen export. RGB export
does not require Ghostscript. No LaTeX file is edited by this example.

The software license has not yet been specified.
