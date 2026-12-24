Figure 21.3 and Table 21.1: Two populations joined by a bridge

Use Python 3.12. From the extracted directory, run:
    python -m pip install -r requirements.txt
    python figure_21_3.py --rgb

Or open figure_21_3.ipynb in Jupyter with these dependencies. Run all
cells to regenerate the plot and verify Table 21.1 from point-level data.
Keep figure_21_3.py beside the notebook. No external input is required.

Outputs: outputs/noise_population_embedding.{png,pdf} and outputs/data/.
Use --output-dir PATH to write elsewhere. The bundled data/ directory
contains reference outputs and is not used for fitting. For a CMYK PDF,
install Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN if needed.

The graph_summary.csv file contains the underlying table values and
coordinates.csv includes removed points. The displayed experiment
is a single imbalanced, contaminated replicate. See DATA_SOURCE.txt.
