# Nonlinear Dimension Reduction

Companion resources for **Nonlinear Dimension Reduction for High-Dimensional
and Noisy Data: Theory, Methods, and Applications**, by Xiucai Ding.

- Website: https://xcding1212.github.io/nldr-book/
- Author: https://xcding1212.github.io/
- Reviewed example currently available: Figure 1.1.

## Website

The website is buildless HTML, CSS, and JavaScript in `docs/`. GitHub Pages
publishes the `docs` folder on the `main` branch. There are no analytics,
external font requests, runtime dependencies, or private manuscript files.

Preview from this repository using `python -m http.server 8000 --directory docs`.
Check files and links using `python tools/check_site.py`.

## Reproduce Figure 1.1

Download the complete example from the website, or open
`docs/examples/figure-1-1/` in this repository. Using Python 3.12:

```sh
python -m pip install -r requirements.txt
python figure_1_1.py --rgb --output-dir outputs
```

The notebook uses the same implementation. All observations are generated
locally with seed 7; no dataset download is required. The third panel shows
known generating coordinates, not an estimated nonlinear embedding.

## Updates

Examples are added after the author reviews them. Each example should document
its dependencies, random seed, source data, preprocessing, and output paths.
Do not commit restricted datasets, credentials, unpublished manuscript files,
publisher correspondence, or machine-specific environment folders.

The software license is not yet specified. No third-party dataset is
redistributed with the current example. Rights to book text and published
artwork are separate from this companion repository.
