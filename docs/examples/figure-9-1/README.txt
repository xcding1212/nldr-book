Figure 9.1: Laplacian Eigenmaps on an elongated Swiss roll

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_9_1.py --rgb --output-dir outputs

The default command uses the archived coordinates to draw the figure.
To generate the 378 points and fit all three eigenmaps, run:
  python figure_9_1.py --recompute --rgb --output-dir outputs

Alternatively, open figure_9_1.ipynb in Jupyter in the same environment.
The notebook calls the same functions and recomputes the fits. No other
book modules or external data are required.

The script writes PDF and PNG files to outputs/ and the numerical summaries
and arrays to outputs/data/. The supplied data/ folder is unchanged.
For a print PDF, use --cmyk instead of --rgb with Ghostscript on PATH
or set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the grid, weighting rules and highlighted column.
