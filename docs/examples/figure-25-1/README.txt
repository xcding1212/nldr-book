Figure 25.1 | Posterior means and encoder probability contours

Each row holds the test sample fixed and changes the KL weight from 1 to 4. A contour encloses 90% of the approximate posterior for one observation. It is not a confidence region for the population.

Extract the entire archive. In this folder, with Python 3.12:
  python -m pip install -r requirements.txt
  python figure_25_1.py --rgb
Or run both code cells in figure_25_1.ipynb in this environment.
The notebook uses the adjacent script. Keep data/ next to both files.

The default reconstructs the 12 saved fits, checks the encoder outputs,
reconstructions and prior samples, and recomputes all of Table 25.1.
No downloads are required after installing the dependencies.
To train from scratch instead, run:
  python figure_25_1.py --rgb --recompute
or set RETRAIN = True in the notebook. Training takes longer. Small
numerical differences between linear algebra libraries can affect fits.
--cmyk creates a print PDF if Ghostscript is installed.

Outputs: vae_posterior_comparison.pdf and .png, supplementary diagnostics.svg
and data/*.csv in outputs/ (notebook: outputs/notebook/). Use --output-dir
to choose another output folder. No labels or test scores select checkpoints.

Encoder: 12-48 with separate two-dimensional mean and log-variance heads.
Prior: standard bivariate normal. Decoder: 2-48-12 with fixed Gaussian
standard deviation 0.15 in training-scaled units. Both hidden layers use
tanh. Center by the training mean and divide by one common RMS scale.
KL weights 1 and 4 share each starting seed and minibatch/noise streams.
Adam: step 0.001, beta1 0.9, beta2 0.999, epsilon 1e-8, batch size 128.
The validation score uses eight fixed antithetic draws per observation.
Check the first epoch and every tenth epoch; require improvement above
1e-8. Stop after 200 epochs without improvement or 1500 total epochs.
Test evaluation uses a separate bank of 32 antithetic draws per object.
