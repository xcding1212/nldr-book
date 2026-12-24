Figure 22.1: Spectral separation and loading recovery

Use Python 3.12. From the extracted directory:
    python -m pip install -r requirements.txt
    python figure_22_1.py --rgb

Or run figure_22_1.ipynb in a Jupyter kernel with the same packages.
The notebook uses the script beside it. No external data are needed.
Outputs: outputs/highdim_spike_calibration.{png,pdf} and outputs/data/.
Use --output-dir PATH for a different location. For a print PDF, install
Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN if needed.

The bundled data/ directory contains reference results, not fitting
inputs. See DATA_SOURCE.txt for seeds, array axes and column definitions.
