Figure 20.2: Selecting spectral features for reconstruction

Use Python 3.12 and run in the extracted directory:
    python -m pip install -r requirements.txt
    python figure_20_2.py --rgb

Alternatively, run figure_20_2.ipynb in a Jupyter environment with the same
dependencies. The notebook calls the script and independently computes the
two validation scores from the predictions. No external data are required.

Outputs: outputs/finite_sample_selection_embedding.{png,pdf} and outputs/data/.
Use --output-dir PATH to choose a different folder. The data/ folder contains
the reference results, not an input to fitting. For a CMYK print PDF, install
Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN if needed.

The selected h = 1.2, r = 3 minimizes validation error over a finite grid.
This is a reconstruction task, not a claim that rank three reduces dimension
or would perform best for a new validation sample. See DATA_SOURCE.txt.
