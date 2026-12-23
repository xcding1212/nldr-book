Figure 20.1 | Finite-sample generator errors on the unit sphere

Extract the ZIP. From the folder containing figure_20_1.py, run in a
Python 3.12 virtual environment:

  python -m pip install -r requirements.txt
  python figure_20_1.py --rgb

Alternatively open figure_20_1.ipynb in Jupyter using this environment.
Run both code cells. The notebook imports the script, verifies all grid
medians and displays the separate rank-three example.

The default outputs/ folder contains finite_sample_sphere.pdf, a 300 dpi
PNG, a supplementary rank_three.png, and the regenerated data/ files.
To change the output location use --output-dir. Use --cmyk instead of
--rgb with Ghostscript on PATH (or GHOSTSCRIPT_BIN set to its executable)
to generate the CMYK PDF. The PNG files remain RGB.

No external data are needed. The supplied data/ directory contains the
reference calculation. See DATA_SOURCE.txt for the design and files.
