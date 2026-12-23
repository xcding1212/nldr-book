Figure 19.2 | Sampling toward a fixed population target

Extract the ZIP. Use a Python 3.12 virtual environment and work in
the directory containing figure_19_2.py. Run:

  python -m pip install -r requirements.txt
  python figure_19_2.py --rgb

Alternatively, open figure_19_2.ipynb in Jupyter using the same
environment and run both code cells. The notebook imports the script,
recomputes the medians and checks the projector errors in (b) and (c)
directly from the curve table.

The script writes statistical_consistency_sampling.pdf, a 300 dpi PNG,
and numerical results under outputs/. Use --output-dir to select a
different folder. The supplied data/ directory contains the reference
calculation. For a CMYK PDF, use --cmyk instead of --rgb and install
Ghostscript on PATH or set GHOSTSCRIPT_BIN to its executable.

No external download is required. See DATA_SOURCE.txt for the sampling
design, kernel, quadrature, file formats and plotting conventions.
