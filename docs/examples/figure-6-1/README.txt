Figure 6.1: Classical MDS reconstruction from distances

This is the approved numerical MDS example, not an AI-generated schematic.
Implementation: figure_6_1.py; matching notebook: figure_6_1.ipynb.
Reviewed data and fits: data/simulation_inputs.npz.
Model details: DATA_SOURCE.txt and data/simulation_inputs.json.

Install using Python 3.12:
  python -m pip install -r requirements.txt

Reproduce the approved display from its archived fit:
  python figure_6_1.py --rgb --output-dir outputs

Regenerate the simulation and MDS fit:
  python figure_6_1.py --recompute --rgb --output-dir outputs

The top row compares the centered original and orthogonally aligned MDS
coordinates, using identical limits and equal coordinate units. No fitted
scale factor is used. MDS receives only the pairwise distance matrix;
original coordinates are used afterward for display alignment and checking.
Colors show known simulation groups, not clusters inferred by MDS.

The bottom-left panel shows the unchanged distance matrix and object order.
The bottom-right panel displays only the first ten signed eigenvalues divided
by the largest, on a linear scale. Their true component positions are retained.
All 60 eigenvalues remain computed and archived; the remaining ones are at
numerical round-off level. No spectrum values are replaced by absolute values
or clamped to zero. Spectrum normalization does not rescale the configurations.

Reference data/ files are not overwritten. New arrays and metadata go to
outputs/data/ beside the script; --data-dir overrides this destination.
Inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides it.

The author script and notebook default to CMYK. Ghostscript must be on PATH
or specified by GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen export.
The public notebook uses RGB and local outputs/, without Ghostscript.

No external dataset or other book module is required. Small numerical and SVD
orientation differences can occur across environments; the default archived
coordinates preserve the reviewed image. No LaTeX is edited. The manuscript
caption still needs the new panel order and first-ten linear-spectrum wording.
The software license is not yet specified.
