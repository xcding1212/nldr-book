Figure 26.1 | Augmentation strength and geometric recovery

Compare two amounts of Gaussian perturbation on a rolled surface. Stronger perturbations improve agreement on common test pairs but reduce the fraction of original neighbors recovered by the encoder.

Extract the entire ZIP, then in that folder use Python 3.12:
  python -m pip install -r requirements.txt
  python figure_26_1.py --rgb
Alternatively, run figure_26_1.ipynb in this environment. Its code imports the
adjacent script. Keep the data/ subdirectory with both files.

The default verifies the archived splits and fitted codes, recomputes Table 26.1
for both designs, and plots the first of three paired initializations.
To train all twelve networks from scratch, use:
  python figure_26_1.py --recompute
or set RETRAIN = True in the notebook. Small differences between numerical
libraries may affect the training path. No network access is required after
installing dependencies. For a print PDF, add --cmyk (requires Ghostscript).

The script writes contrastive_surface_pairs.pdf, contrastive_surface_pairs.png,
diagnostics.svg and data/*.csv beneath outputs/ (outputs/notebook/ for the
notebook). Use --output-dir to specify a different directory. A fresh fit
also saves its arrays in the output data/ directory.

Encoder 12-48-2, head 2-16-8, tanh hidden layers and linear outputs. The head
is unit-normalized. Each minibatch contains two views of 60 training objects.
Symmetric NT-Xent, temperature 0.2. Adam with step 0.001, moments 0.9/0.999,
epsilon 1e-8. Check validation at epoch 1 and every tenth epoch, requiring
improvement above 1e-8. Stop at 800 epochs or after 120 without improvement.
The validation views are fixed within policy. Compare policies on the common
probe within each design, not by comparing their validation losses.
