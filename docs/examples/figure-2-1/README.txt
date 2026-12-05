Figure 2.1: Local coverage versus ambient dimension

Implementation: figure_2_1.py
Matching notebook: figure_2_1.ipynb
Approved sample and numerical results: data/coverage_results.npz
Readable parameters and estimates: data/coverage_results.json
Simulation description: DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Regenerate the experiment and approved screen artwork:
  python figure_2_1.py --rgb --output-dir outputs

The script and notebook share one implementation. Each run uses n=200,
dimensions p=1,...,20, Euclidean radius r=0.08, 200,000 Monte Carlo test
locations, and NumPy default_rng seed 20260831. No external dataset is needed.

The same 200-by-20 sample and test set are used through their first p
coordinates. Thus each dimension has uniform samples in its unit cube, and
the comparison is controlled across dimensions. Coverage is the fraction of
test locations within radius r of at least one sample observation.

The percentage axis is linear, from 0 to 100. Filled markers show positive
estimates; hollow markers indicate no covered test locations, not proof that
the true covered volume is zero. No artificial display floor is used.

The data/ directory contains the approved reference results. Reruns save
generated results under outputs/data/ beside the script, preserving those
reference files. Use --data-dir to select another results directory. The
large test set is regenerated from the seed rather than bundled in full.

The default artwork destination is bookpub/figures inside the publisher
project, otherwise outputs/ beside the script. --output-dir overrides it.
CMYK is the author script and notebook default. It requires Ghostscript on
PATH or GHOSTSCRIPT_BIN pointing to its executable. --rgb and cmyk=False
produce screen artwork without Ghostscript. The public notebook uses RGB
mode with local outputs/ and outputs/data/.

No LaTeX file is edited by this example. The software license has not yet
been specified.
