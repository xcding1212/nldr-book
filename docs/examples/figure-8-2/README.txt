Figure 8.2: LLE on an elongated Swiss roll

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_8_2.py --rgb --output-dir outputs

The default command draws the reviewed figure from the supplied coordinates.
To regenerate the 378 points and refit all three embeddings, run:
  python figure_8_2.py --recompute --rgb --output-dir outputs

Alternatively, open figure_8_2.ipynb in Jupyter using the same environment.
The notebook uses the same functions and refits k = 5, 8, and 12 with
alpha = 1e-5. No external data or other book modules are required.
Add --sweep to the script command to write the separate exploratory
231-setting comparison to outputs/parameter_sweep.csv.

The PDF and PNG go to outputs/. The numerical summaries and arrays go to
outputs/data/, leaving the reference data/ intact. Use --cmyk instead of
--rgb to generate a print PDF with Ghostscript on PATH or GHOSTSCRIPT_BIN
set to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the grid, fitting procedure, and error definition.
