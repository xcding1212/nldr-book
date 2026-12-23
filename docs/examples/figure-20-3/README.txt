Figure 20.3: Validation risk and population risk

In the extracted directory, use Python 3.12 and run:
    python -m pip install -r requirements.txt
    python figure_20_3.py --rgb

Alternatively, run figure_20_3.ipynb in a Jupyter environment with the same
dependencies. The notebook calls the script and recomputes the plotted
risks from the pointwise losses. The experiment is self-contained: it uses
the same sample and fitting procedure as Figure 20.2 but does not need its
files. No external data are required.

Outputs: outputs/finite_sample_selection.{png,pdf} and outputs/data/.
Use --output-dir PATH to write elsewhere. The bundled data/ folder contains
reference results. For CMYK output, install Ghostscript and pass --cmyk.
Set GHOSTSCRIPT_BIN to the executable path if needed.

Select the candidate with the lowest validation risk. The population risk is
used only to evaluate the fitted rules. The two minima need not agree for
a new sample. See DATA_SOURCE.txt for column definitions.
