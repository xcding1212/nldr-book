Figure 2.3: Noise and local neighborhoods

Implementation: figure_2_3.py
Matching notebook: figure_2_3.ipynb
Reviewed simulated data, graphs, and fits: data/simulation_inputs.npz
Parameters and provenance: data/simulation_inputs.json and DATA_SOURCE.txt

Use Python 3.12 and install dependencies:
  python -m pip install -r requirements.txt

Reproduce the reviewed four-panel display without refitting:
  python figure_2_3.py --rgb --output-dir outputs

Regenerate the model, corrected graphs, and both t-SNE fits:
  python figure_2_3.py --recompute --rgb --output-dir outputs

The model has 420 observations on a continuous curve, embedded isometrically
in 80 dimensions. Isotropic Gaussian noise has coordinate standard deviation
0.35. Both embeddings use perplexity 30, automatic learning rate, PCA
initialization, 1,200 maximum iterations, and seed 2026.

Panel (a) shows the latent curve. Panel (b) displays noisy observations by
PCA and 60 randomly selected mismatched 4-NN links (selection seed 2027).
Panels (c) and (d) show t-SNE without and with noise. Color is the same latent
position throughout. Embedding orientations and scales are not directly
comparable; some global color ordering survives noise.

The corrected neighbor helper excludes self exactly once and retains the
closest four nonself neighbors. A mismatch is an observed undirected edge
absent from the latent 4-NN graph, not necessarily a large latent separation.
Neighbors are calculated in the full observation space. PCA and red links are
display aids; neither the PCA display nor the drawn graph is supplied as the
t-SNE input. Both t-SNE fits use the full 80-dimensional observations.

Reference data/ files are preserved. Generated results go to outputs/data/
beside the script; --data-dir overrides this. In the publisher project, the
default artwork destination is bookpub/figures; otherwise it is local outputs/.
--output-dir overrides that default. Publisher export also refreshes the
legacy -preview.png image so it cannot show the old three-panel figure.

CMYK is the author script and notebook default, requiring Ghostscript on PATH
or GHOSTSCRIPT_BIN. Use --rgb or cmyk=False for screen artwork without
Ghostscript. The public notebook uses local outputs/ and RGB mode.

Refits can vary slightly across numerical-library versions or environments;
the archived inputs and fits retain the approved display. No external data
are needed. No LaTeX file is edited. The software license is not yet specified.
