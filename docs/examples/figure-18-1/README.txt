Figure 18.1 | Spectral approximation and basis rotation on the circle

In the directory containing the script, run:
    python -m pip install -r requirements.txt
    python figure_18_1.py --rgb

Or run all cells of figure_18_1.ipynb using the same Python environment.
The notebook calls the same script and tests the projector identity
using weighted quadrature coordinates. No external data are required.

Results are written under outputs/:
    spectral_approximation_circle.png and spectral_approximation_circle.pdf
    data/mesh_errors.csv       discretization errors for five meshes
    data/basis_rotation.csv    basis errors at 81 rotation angles
    data/circle.json           error and solver diagnostics
    data/circle.npz            matrices, quadrature and basis arrays

The supplied data/ folder contains reference results. Use --output-dir PATH
to write new outputs elsewhere. For a print PDF use --cmyk instead of --rgb
and install Ghostscript on PATH or set GHOSTSCRIPT_BIN to its executable.
See DATA_SOURCE.txt for the normalization, array names and error definitions.
