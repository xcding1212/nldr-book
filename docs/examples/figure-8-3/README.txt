Figure 8.3: LLE on a clustered cylindrical strip

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_8_3.py --rgb --output-dir outputs

The default command uses the archived coordinates to draw the figure.
To generate the sample and recompute all three LLE fits, run:
  python figure_8_3.py --recompute --rgb --output-dir outputs

Alternatively, open figure_8_3.ipynb in Jupyter in the same environment.
The notebook calls the same functions and refits the embeddings. No other
book modules or external data are required.

The script writes the PDF and PNG to outputs/ and the arrays and numerical
summaries to outputs/data/. The original data/ directory is unchanged.
To generate a print PDF, use --cmyk instead of --rgb with Ghostscript on
PATH or set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, fitting procedure, and error definition.
