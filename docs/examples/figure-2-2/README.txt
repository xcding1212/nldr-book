Figure 2.2: Distance concentration in a unit hypercube

Implementation: figure_2_2.py
Matching notebook: figure_2_2.ipynb
Approved simulated samples: data/simulation_inputs.npz
Parameters and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Generate the approved artwork from the included simulated samples:
  python figure_2_2.py --rgb --output-dir outputs

Regenerate the entire original simulation as well:
  python figure_2_2.py --recompute --rgb --output-dir outputs

Panel (a) shows Gaussian KDEs of 50,000 Euclidean distances between independent
uniform points in each unit hypercube, divided by their empirical mean.
Dimensions are 2, 10, 50, and 200. Scott's bandwidth rule is used consistently,
with reflection at zero. These are smoothed empirical densities, not assumed
normal distributions or theoretical density formulas. The displayed range
does not renormalize the curves or discard the broad low-dimensional tails.

Panel (b) uses 20 samples of 280 observations at each of dimensions 2, 5, 10,
20, 50, 100, and 200. For each observation, divide its nearest nonself distance
by its farthest nonself distance, then average these ratios within the sample.
The line averages the sample means; the band is their empirical 10th-90th
percentile range, not a confidence interval. The dimension axis is logarithmic.

The seed is 2026. The RNG order is retained: neighbor-ratio samples first,
then the four normalized-distance samples. No external dataset is needed.

Reference data/ files are preserved. Generated inputs and numerical summaries
go to outputs/data/ beside the script; --data-dir overrides this directory.
Inside the publisher project, default artwork goes to bookpub/figures,
otherwise outputs/ beside the script. --output-dir overrides that default.

The author script and notebook default to CMYK PDF export, requiring
Ghostscript on PATH or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for RGB
without Ghostscript. The public notebook uses local outputs/ in RGB mode.

No LaTeX file is edited. The software license has not yet been specified.
