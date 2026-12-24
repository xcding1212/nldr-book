Figure 21.2: Normal and tangential noise on a circle

Use Python 3.12. From the extracted directory, run:
    python -m pip install -r requirements.txt
    python figure_21_2.py --rgb

Alternatively, open figure_21_2.ipynb in a Jupyter environment with these
dependencies and run all cells. The notebook imports the accompanying
script, regenerates the figure, and checks the medians independently.
No external data or other figure packages are required.

Outputs: outputs/noise_circle_metrics.{png,pdf} and outputs/data/.
Use --output-dir PATH to write elsewhere. The bundled data/ directory
contains reference results, not inputs to fitting. For a CMYK PDF, install
Ghostscript and pass --cmyk. Set GHOSTSCRIPT_BIN if needed.

The study uses paired noise directions and amplitudes within each sample.
Figure 21.1 shows the first replicate at sigma = 0.18 for normal noise;
Figure 21.2 shows medians across six replicates. See DATA_SOURCE.txt for
the comparison targets and data layout.
