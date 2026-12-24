Figure 24.1 | Geometric recovery on a noisy rolled surface

Extract the entire archive. From the example folder, using Python 3.12:
  python -m pip install -r requirements.txt
  python figure_24_1.py --rgb
Alternatively, run both cells of figure_24_1.ipynb in the same environment.

The default uses saved weights and verifies all seven test layouts and
reconstructions. No downloads are needed. To train instead:
  python figure_24_1.py --rgb --recompute
The notebook option is RETRAIN = True. Fitting can be slow. Differences
in floating-point libraries can affect training trajectories.
Use --cmyk for a print PDF if Ghostscript is installed.

The script writes PDF, PNG, supplementary diagnostics.svg and data to
outputs/ (notebook: outputs/notebook/). Use --output-dir to change this.
The included data/table_24_1.csv covers both designs. Each script computes
its own three rows in outputs/data/table_rows.csv. To run both experiments
download the companion example for Figure 24.2 as well.

All networks use 12-48-2-48-12 layers (tanh, linear, tanh, linear).
Adam: step 0.001, moments 0.9/0.999, epsilon 1e-8, batch size 128,
maximum 1200 epochs. L2 coefficient 1e-5 on weights, not biases.
Checkpoint: validation MSE without extra corruption, checked at epoch
1 and every ten epochs. Stop after 120 epochs without an improvement
greater than 1e-9. DAE adds iid normal noise (SD 0.15 in scaled units)
to each minibatch. Its target is the original noisy observation.
Each seed shares initialization and minibatch order between AE and DAE.
The code never uses either clean signals or labels for model selection.
