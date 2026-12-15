Figure 10.2: t-SNE on the clustered cylindrical strip

Use Python 3.12. From the extracted example folder:
  python -m pip install -r requirements.txt
  python figure_10_2.py --rgb --output-dir outputs

The default command uses the archived coordinates to draw the figure.
To generate the 797 points and fit t-SNE at perplexities 10, 30, and 100:
  python figure_10_2.py --recompute --rgb --output-dir outputs

Alternatively, open figure_10_2.ipynb in Jupyter using the same environment.
The notebook calls the same functions and refits all three embeddings.
No external datasets or other book modules are required. Small numerical
differences can change t-SNE optimization. Use the archived coordinates
to reproduce the reviewed figure without refitting.

The script writes the PDF and PNG to outputs/ and the arrays and numerical
summaries to outputs/data/. The supplied data/ directory is unchanged.
For a print PDF, use --cmyk instead of --rgb with Ghostscript on PATH or
set GHOSTSCRIPT_BIN to its executable. The PNG remains RGB.

See DATA_SOURCE.txt for the simulation, optimization and diagnostics.
