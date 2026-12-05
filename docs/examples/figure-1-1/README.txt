Figure 1.1: Ambient data, PCA, and generating coordinates

Use Python 3.12. From this folder:
  python -m pip install -r requirements.txt
  python figure_1_1.py --rgb --output-dir outputs

Open figure_1_1.ipynb in Jupyter or VS Code using the same Python environment.
The notebook calls the same script and displays the PNG it generates.
There are 2,400 simulated observations, with random seed 7. No download is needed.
Panel (c) uses known generating coordinates; it is not a learned embedding.

The public notebook uses RGB export so Ghostscript is not required. To prepare
CMYK print artwork, install Ghostscript on PATH (or set GHOSTSCRIPT_BIN) and run:
  python figure_1_1.py --cmyk --output-dir outputs

The default script output uses a publisher folder only if main.tex and figures/
exist in a parent directory; outside that project it uses this folder's outputs/.
The explicit --output-dir option above always chooses a separate outputs folder.
No LaTeX files are edited. Software license: not yet specified by the author.
