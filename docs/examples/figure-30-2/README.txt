Figure 30.2: Imagery task or participant identity?

Each column uses the same training coordinates twice. The top percentages average within-task agreement equally across tasks; the bottom percentages report same-participant neighbors.

Use Python 3.12. From the unzipped folder:
python -m pip install -r requirements.txt
python figure_30_2.py --rgb --output-dir outputs
Or run figure_30_2.ipynb with the same environment, in this folder.
The notebook calls the included Python script. For CMYK PDF use --cmyk
instead of --rgb with Ghostscript on PATH or GHOSTSCRIPT_BIN set.

The redraw uses local data only. See DATA_SOURCE.txt. Table 30.1 gives
people and recordings by role. Table 30.2 gives the unaltered and changed
scores plus training-neighbor retention R20 at EEG gain 0.25 or ECG delay
40 ms. No ECG drift or noise is added. sweep.csv has all six settings.
The input rows in the CSV are the 30 PC reference; PCA, Diffusion and
UMAP denote 10-dimensional codes for assessment. The displayed maps are
two-dimensional, with a separate UMAP fit. Neighbor scores here are fractions.
The two task scores are EEG participant-mean balanced accuracy and ECG
five-annotation macro-AUROC. experiment.json records checksums and counts.

Optional refit (requires network, curl, CPU time and several GB of free space):
python -m pip install -r requirements-refit.txt
python figure_30_2.py --recompute --rgb --output-dir outputs/fresh
This obtains selected public recordings and metadata from PhysioNet, verifies
record checksums, fits both studies and reconstructs the data for this plot.
Results remain under outputs/fresh. Numerical libraries and platform may affect
the fitted coordinates. See reanalysis.py for the exact choices and seeds.
