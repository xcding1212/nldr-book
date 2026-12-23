Figure 18.2 | Spectral stability of a three-group graph

Extract the ZIP and work in the directory containing figure_18_2.py.
Use Python 3.12 and a virtual environment. From that directory run:

  python -m pip install -r requirements.txt
  python figure_18_2.py --rgb

Alternatively open figure_18_2.ipynb in Jupyter with the same Python
environment and run both code cells in order. The notebook imports the
script, checks the gap condition and counts nearly coincident vertices.
No external data or random seed is needed.

The script writes spectral_approximation_groups.pdf, a 300 dpi PNG and
data files under outputs/. Use --output-dir to choose a different folder.
For a CMYK PDF, run with --cmyk instead of --rgb and install Ghostscript
on PATH or set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the graph, conventions and file formats.
The included data/ directory contains the reference calculation.
