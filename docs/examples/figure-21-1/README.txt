Figure 21.1: Normal noise and local-line projection

In the extracted directory, use Python 3.12 and run:
    python -m pip install -r requirements.txt
    python figure_21_1.py --rgb

Alternatively, open figure_21_1.ipynb in a Jupyter environment with the
same dependencies and run all cells. The notebook calls the script and
recomputes both displayed losses from the paired coordinates. No downloads
or files from other examples are needed to reproduce the results.

Outputs: outputs/noise_circle_embedding.{png,pdf} and outputs/data/.
Use --output-dir PATH to write elsewhere. The bundled data/ folder contains
the reference results, not inputs to the estimation. For CMYK output,
install Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN to the executable
path if needed.

The figure shows one replicate, not medians across replicates. See
DATA_SOURCE.txt for the design, normalizations and field definitions.
