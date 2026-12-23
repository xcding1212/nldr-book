Figure 19.1 | Identical observations under two latent parameterizations

Extract the ZIP and work in the directory containing figure_19_1.py.
Use a Python 3.12 virtual environment and run:

  python -m pip install -r requirements.txt
  python figure_19_1.py --rgb

Alternatively, open figure_19_1.ipynb in Jupyter with that environment
and run both code cells. The notebook imports the script and checks
the observation coordinates and the probability in the shaded region.

The script writes statistical_consistency_identifiability.pdf, a 300 dpi
PNG, and numerical data under outputs/. Use --output-dir to select
a different folder. For a CMYK PDF, use --cmyk instead of --rgb with
Ghostscript on PATH or GHOSTSCRIPT_BIN set to its executable.
The PNG remains RGB.

No external data or random seed is needed. Reference results are in
data/. See DATA_SOURCE.txt for equations and column definitions.
