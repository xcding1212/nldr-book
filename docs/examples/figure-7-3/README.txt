Figure 7.3: Isomap recovery on a Swiss roll

Using Python 3.12 from the extracted example directory, run:
  python -m pip install -r requirements.txt
  python figure_7_3.py --rgb --output-dir outputs

The default command reproduces the reviewed view from the supplied data.
To generate the grid and fit all three embeddings from scratch, run:
  python figure_7_3.py --recompute --rgb --output-dir outputs

Alternatively, open figure_7_3.ipynb in Jupyter with the same environment.
The notebook uses the same functions, recomputes the fits, and reports both
graph and embedding distance errors. The figure labels show only the latter.
No external data, book modules, or network connection are needed to run it.

The PDF and PNG go to outputs/. Arrays and a numerical summary go to
outputs/data/, leaving the reviewed data/ unchanged. Use --cmyk instead of
--rgb to prepare a print PDF with Ghostscript on PATH or set GHOSTSCRIPT_BIN
to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the grid, alignment, error definitions, and array keys.
