Figure 7.4: Isomap on an open cylindrical strip

Using Python 3.12 from the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_7_4.py --rgb --output-dir outputs

This reproduces the figure from the included coordinates. To regenerate
the 797 points and fit both embeddings from scratch, run:
  python figure_7_4.py --recompute --rgb --output-dir outputs

Alternatively, open figure_7_4.ipynb in Jupyter in the same environment.
The notebook uses the same implementation, reruns both fits, and prints
the shortcut counts and errors. No external data or book files are needed.

The PDF and PNG go to outputs/. Arrays and a numerical summary go to
outputs/data/, leaving the reference data/ unchanged. For a print PDF,
use --cmyk instead of --rgb with Ghostscript on PATH or GHOSTSCRIPT_BIN
set to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, array keys, and error definitions.
