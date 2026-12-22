Figure 17.2 | One cylinder patch, two coordinate descriptions

From the directory containing the script:
    python -m pip install -r requirements.txt
    python figure_17_2.py --rgb

Or run all cells in figure_17_2.ipynb with the same Python environment.
The notebook calls the script and verifies the four angular curves.
No external data or random sampling are required.

Outputs in outputs/:
    local_reconstruction_cylinder.png and local_reconstruction_cylinder.pdf
    data/angular_curves.csv     the four curves at z = 0
    data/cylinder.json         grid and error diagnostics
    data/cylinder.npz          points, chart derivatives and Hessian arrays

The supplied data/ directory contains reference values. To select another
destination use --output-dir PATH. For a vector CMYK print PDF, run with
--cmyk instead of --rgb and install Ghostscript on PATH or specify the
executable in GHOSTSCRIPT_BIN. See DATA_SOURCE.txt for the array layout.
