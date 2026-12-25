Figure 29.4: Which images remain neighbors?

Within each panel, the training library and query are fixed. Orange frames mark images that occur among the four nearest in the 30-PC row, regardless of rank.

Unzip and use Python 3.12. From the extracted directory:
python -m pip install -r requirements.txt
python figure_29_4.py --rgb --output-dir outputs

The same program is called by figure_29_4.ipynb. Open with a matching
Jupyter kernel. PNG and PDF redraws need no network access. For a print
PDF use --cmyk instead of --rgb with Ghostscript installed on PATH.
The notebook displays the RGB screen version. See DATA_SOURCE.txt.

Optional full refit on CPU, with several GB of free space:
python -m pip install -r requirements-refit.txt
python figure_29_4.py --recompute --rgb --output-dir outputs/fresh
This downloads both MedMNIST+ archives and pretrained weights. New fits
stay in the output directory. Numerical libraries may change coordinates.

table_29_1.csv: source and retained image counts by split.
table_29_2.csv: test balanced accuracy under original and altered inputs.
scores.csv: Q10 uses training displays. Q20 and R20 use test-to-training
retrieval in codes of dimension ten. All overlaps are fractions, not percents.
experiment.json: selection policy, URLs, checksums, settings and diagnostics.
display.npz: the plotted subset; IDs index retained split arrays starting at zero.
Labels never enter the geometry. The probe penalty is chosen on validation data.
