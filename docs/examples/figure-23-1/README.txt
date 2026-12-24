Figure 23.1 and Tables 23.1-23.2 | Stability and uncertainty quantification
Python 3.12. Extract the whole directory, then run:
  python -m pip install -r requirements.txt
  python figure_23_1.py --rgb
  python table_23_2.py
Or run both notebooks in this folder using the same Python environment.

Figure 23.1 and Table 23.1 are regenerated from seed 23041. Figure 23.1
displays the first sample at n=240. The first two panels use the same
12 bootstrap fits; the third uses all 299 distances. Sign matching and
block alignment are for illustration, not for computing confidence radii.
For a CMYK vector PDF use --cmyk with Ghostscript installed.

Table 23.2 defaults to summarizing the archived run-level arrays.
To simulate the data and refit both methods from scratch:
  python table_23_2.py --recompute
In the table notebook, set REFIT = True for the same calculation.
The deterministic spectral layout is reused in the seed comparison.
Library or hardware changes may alter optimization results, even for
fixed seeds. The results are descriptive, conditional on one dataset
per design. No external data or manuscript files are required.

The scripts write to outputs/ and the notebooks to outputs/notebook/.
Use --output-dir PATH to choose a different directory for a script.
The reference results in data/ are not overwritten.
