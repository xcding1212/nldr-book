Figure 22.2: Spectral coordinates versus local neighbors

Use Python 3.12. From the extracted directory:
    python -m pip install -r requirements.txt
    python figure_22_2.py --rgb

Or run figure_22_2.ipynb in a Jupyter kernel with the same packages.
The notebook uses the script beside it. No external data are needed.
Outputs: outputs/highdim_circle.{png,pdf} and outputs/data/.
Use --output-dir PATH for a different location. For a print PDF, install
Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN if needed.

For Table 22.1 and the supplementary bandwidth comparison:
    python table_22_1.py
Or run table_22_1.ipynb. Keep both .py files together. This generates
outputs/bandwidth.png and data under outputs/data/.

The bundled data/ directory contains reference results, not fitting
inputs. See DATA_SOURCE.txt for seeds, array axes and column definitions.
