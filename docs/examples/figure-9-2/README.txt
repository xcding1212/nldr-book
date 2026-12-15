Figure 9.2: Laplacian Eigenmaps on a clustered cylindrical strip

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_9_2.py --rgb --output-dir outputs

The default command draws the figure using the archived coordinates.
To regenerate the 797 observations and refit all three embeddings, run:
  python figure_9_2.py --recompute --rgb --output-dir outputs

Alternatively, open figure_9_2.ipynb in Jupyter in the same environment.
The notebook calls the same functions and recomputes the fits. No other
book modules or external data are required.

The PDF and PNG go to outputs/ and the numerical summaries and arrays go
to outputs/data/. The supplied data/ folder is unchanged. For a print PDF,
use --cmyk instead of --rgb with Ghostscript on PATH or set GHOSTSCRIPT_BIN
to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, weighting rules and diagnostics.
