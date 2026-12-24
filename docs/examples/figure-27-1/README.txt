Figure 27.1 | Agreement and representation collapse

Three training rules give different codes on the same rolled surface. The spread plot shows what the rescaled scatterplots hide: the agreement-only head maps different points to nearly the same direction.

Extract the entire ZIP before running. In this folder, with Python 3.12:
  python -m pip install -r requirements.txt
  python figure_27_1.py --rgb
Or run the adjacent figure_27_1.ipynb notebook in this environment.
The notebook imports the script, so keep the files and data/ together.

The default uses all 36 archived models and checks the held-out encoder
and head outputs, the directional-spread identity, and each metric. It
recomputes both parts of Table 27.1. No external data are required.
To regenerate the samples and retrain all 36 networks, use:
  python figure_27_1.py --recompute
or set RETRAIN = True in the notebook. The optimization path can depend
on the floating-point libraries. Use --cmyk for print (Ghostscript required).

Outputs: self_supervised_surface_spread.pdf, the matching .png, validation
diagnostics.svg and data/*.csv in outputs/ (notebook: outputs/notebook/).
A refit also writes data/fit.npz there. Set --output-dir to change the
output folder without touching the original data.

The 12-48-2 encoder and 2-16-8 head use tanh hidden layers. The SimSiam-style
model adds an 8-4-8 predictor and stops target gradients. No batch normalization.
VICReg weights 25, 25, 1 with margin 1 and variance floor 1e-4. Training
uses two views per object, batches of 60, Adam at 0.001, up to 800 epochs.
Evaluate the fixed validation bank at epoch 1 and every tenth epoch. Stop
after 120 epochs without improvement above 1e-8. Compare validation losses
only within the same task. The first matched start supplies the scatterplots.
