# Nonlinear Dimension Reduction

Companion resources for **Nonlinear Dimension Reduction for High-Dimensional
and Noisy Data: Theory, Methods, and Applications**, by Xiucai Ding.

- Website: https://xcding1212.github.io/nldr-book/
- Author: https://xcding1212.github.io/
- Reviewed examples currently available: Figures 1.1-1.4, 2.1-2.3, 3.1-3.3, 4.1-4.2, 5.1-5.2, 6.1-6.2, 7.1-7.4, 8.1-8.3, 9.1-9.2, 10.1-10.2, 11.1-11.2, 12.1-12.4, 13.1-13.2, 14.1-14.12, 15.1-15.4, 16.1-16.2, 17.1-17.2, 18.1-18.2, 19.1-19.2, 20.1-20.3, 21.1-21.3, 22.1-22.2, 23.1, 24.1-24.2, 25.1-25.2, 26.1-26.2, 27.1-27.2, 28.1-28.5, 29.1-29.5, and 30.1-30.5.

## Website

The website is buildless HTML, CSS, and JavaScript in `docs/`. GitHub Pages
publishes the `docs` folder on the `main` branch. There are no analytics,
external font requests, runtime dependencies, or private manuscript files.

Preview from this repository using `python -m http.server 8000 --directory docs`.
Check files and links using `python tools/check_site.py`.

The homepage is a compact chapter directory with one representative illustration.
Each figure opens a separate page under `docs/figures/`; full figure images do
not load on the homepage. Existing download URLs and homepage figure anchors
remain valid.

## Add a Figure to the Directory

After packaging a reviewed example, add its metadata to `docs/data/figures.json`.
Run `python tools/build_catalog.py`, `python tools/version_assets.py`, and
`python tools/check_site.py`. The chapter groups, search fields, and individual
pages are generated from that registry; do not hand-edit generated figure pages.
The homepage content outside its catalog markers is preserved.

Run the regression checks with `python -m unittest discover -s tools -p
"test_*.py"` and `node --test tools/test_catalog_search.cjs`. They include a
100-figure catalog check. Publishing also rebuilds the directory and refreshes
CSS/JavaScript version URLs on all figure pages.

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

## Reproduce Figure 1.3

Download the complete example or open `docs/examples/figure-1-3/`. Install its
requirements, then run `python figure_1_3.py --rgb --output-dir outputs`.
The notebook uses the same implementation and included reviewed coordinates.
Use `--recompute` to regenerate the Swiss-roll sample and refit all six
methods with the original settings. No external dataset is required.
The display illustrates different objectives, not a universal method ranking.

## Reproduce Figure 1.4

Download the complete example or open `docs/examples/figure-1-4/`. Install its
requirements, then run `python figure_1_4.py --rgb --output-dir outputs`.
The script and notebook reproduce the three reviewed t-SNE displays from the
included coordinates without downloading raw counts. Use `--recompute` to
run the original PBMC preprocessing and refit at perplexities 5, 35, and 75.
See DATA_SOURCE.txt for attribution and numerical settings.

## Reproduce Figure 2.1

Download the complete example or open `docs/examples/figure-2-1/`. Install its
requirements, then run `python figure_2_1.py --rgb --output-dir outputs`.
The script and notebook regenerate the same controlled simulation with 200
observations, dimensions 1-20, radius 0.08, and 200,000 Monte Carlo locations.
No external dataset is needed. Approved reference results stay in data/;
generated results go to outputs/data/. Hollow markers denote zero observed
Monte Carlo hits, not proof of zero true coverage.

## Reproduce Figure 2.2

Download the complete example or open `docs/examples/figure-2-2/`. Install its
requirements, then run `python figure_2_2.py --rgb --output-dir outputs`.
The script and notebook use the included simulated samples to reproduce the
approved KDEs and mean neighbor ratios. Use `--recompute` to regenerate the
original simulation with seed 2026. No external dataset is needed. The shaded
band is an empirical 10th-90th percentile range, not a confidence interval.
Reference inputs remain in data/; new results are saved in outputs/data/.

## Reproduce Figure 2.3

Download the complete example or open `docs/examples/figure-2-3/`. Install its
requirements, then run `python figure_2_3.py --rgb --output-dir outputs`.
The script and notebook reproduce the four-panel display from reviewed inputs
and fitted coordinates. Use `--recompute` to regenerate the model and both
t-SNE fits. Corrected nonself 4-NN graphs and the fixed random subset of 60
mismatch links are included. No external dataset is needed. PCA and the
drawn graph are display aids, not explicit t-SNE inputs. This example does
not imply that t-SNE is inherently unreliable.

## Reproduce Figure 3.1

Download the complete example or open `docs/examples/figure-3-1/`. Install its
requirements, then run `python figure_3_1.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce the approved three-panel figure
from the included simulated observations. Use `--recompute` to regenerate
all three datasets with the original seed 23 and RNG call order. These are
separate simulated examples, not different embeddings of one sample. Group
and branch colors are categorical; only the middle panel uses a continuous
factor color scale. No external dataset is needed.

## Reproduce Figure 3.2

Download the complete example or open `docs/examples/figure-3-2/`. Install its
requirements, then run `python figure_3_2.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce the approved full-data heatmap,
PCA scores, and all 50 variance components from the included reference inputs.
The heatmap is ordered by the known first generating factor, not inferred
PCA coordinates. The first two PCs explain 79.0% of standardized variance;
the noisy observed matrix is not exactly rank two. Use `--recompute` to
regenerate the seed-31 simulation and PCA. No external dataset is needed.

## Reproduce Figure 3.3

Download the complete example or open `docs/examples/figure-3-3/`. Install its
requirements, then run `python figure_3_3.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce the approved display from the
included observations and neighbor lists. Both distances use all three
measured variables, although panels (a) and (b) display only two. The focal
case deliberately minimizes overlap; it is not a representative performance
comparison. Panel (c) shows known generating coordinates, not a learned
embedding. Use `--recompute` to regenerate the seed-44 simulation and original
focal selection. No external dataset is needed.

## Reproduce Figure 4.1

Download the complete example or open `docs/examples/figure-4-1/`. Install its
requirements, then run `python figure_4_1.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce a constructed imaging schematic,
not a real imaging analysis. Sites are interleaved across 44 latent states,
with one shared color scale and matching circle/square site identities.
Larger right-panel markers improve visibility only; size does not encode data.
No neighborhood graph is measured or drawn. Use `--recompute` to regenerate
the seed-20260906 coordinate noise and fixed site shift. No external data
are needed.

## Reproduce Figure 4.2

Download the complete example or open `docs/examples/figure-4-2/`. Install its
requirements, then run `python figure_4_2.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce the approved latent trajectory,
noisy observations, and balanced batch-shift example from archived inputs.
Three-neighbor relations are computed in all 40 dimensions. Red links show
12 deterministic neighborhood disagreements, not necessarily scientific
errors or large latent separations. The batch shift is applied to the same
noisy observations. PCA is fitted separately for the two display panels.
Use `--recompute` to regenerate the seed-20260906 simulation, graphs, and PCA.
No external dataset is needed.

## Reproduce Figure 5.1

Download the complete example or open `docs/examples/figure-5-1/`. Install its
requirements, then run `python figure_5_1.py --rgb --output-dir outputs`.
The standalone script and notebook reproduce 608 latent-grid points and their
analytic image on a curved surface in three dimensions. The background mesh
is only a drawing aid, not additional observations or a fitted surface.
The coordinate key indicates orientation, not a numerical data origin or scale.
No embedding algorithm is fitted and no recovery claim is made. Use
`--recompute` to regenerate the deterministic grid and analytic mapping.
No external dataset or random seed is needed.

## Figure 5.2: Conceptual Schematic

The Figure 5.2 package contains the author-approved illustration, its generation
prompt, provenance, and offline display/export helpers. It is not a simulated
dataset or a numerical reconstruction. Download the original PNG directly or
unzip `docs/examples/figure-5-2/`, install its requirements, and run
`python figure_5_2.py --rgb --output-dir outputs`. The helper copies the stored
image and exports a losslessly embedded PDF. It does not regenerate the AI image.
CMYK export uses Pillow and ReportLab without Ghostscript. The native asset is
a 1774-by-887 raster, not vector artwork; no upsampling is performed.

## Reproduce Figure 6.1

Download the Figure 6.1 example or open `docs/examples/figure-6-1/`. Install its
requirements, then run `python figure_6_1.py --rgb --output-dir outputs`.
This is a numerical MDS example, not an AI-generated schematic. The package
contains the seed-17 sample, distance-only MDS fit, and all 60 eigenvalues.
The figure displays only the first ten signed normalized eigenvalues. Both
coordinate displays are centered, with an orthogonal alignment but no fitted
rescaling. Use `--recompute` to regenerate the simulation and full MDS results.
No external dataset is required; reference inputs remain unchanged.

## Reproduce Figure 6.2

Figure 6.2 is available under `docs/examples/figure-6-2/`. Install its
requirements, then run `python figure_6_2.py --rgb --output-dir outputs`.
The notebook calls the same standalone script. The package includes the
seed-29 simulated vectors, Manhattan dissimilarities, reviewed MDS fit,
all 2,556 Shepard pairs, and all 72 signed eigenvalues. Add `--recompute`
to regenerate the simulation and calculation. Known group colors are not
clusters inferred by MDS. Reference inputs remain unchanged.

Repackage using `python tools/prepare_figure_6_2.py --figure-dir PATH
--preview IMAGE`, then run the catalog, asset-version, and site checks.

## Reproduce Figure 7.1

From `docs/examples/figure-7-1/`, install the requirements and run
`python figure_7_1.py --rgb --output-dir outputs`. The notebook and the
`--recompute` option rebuild the full 378-point graph and shortest path.
Only the 42 points at height zero appear in the cross-section.
Package an executed example with `python tools/prepare_figure_7_1.py
--figure-dir PATH --preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 7.2

From `docs/examples/figure-7-2/`, install the requirements and run
`python figure_7_2.py --rgb --output-dir outputs`. Use `--recompute` or the
notebook to rebuild all six graphs on the same 378 points as Figure 7.1.
The download includes the edges, cross-fold flags, and component counts.
Package the executed example with `python tools/prepare_figure_7_2.py
--figure-dir PATH --preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 7.3

From `docs/examples/figure-7-3/`, install the requirements and run
`python figure_7_3.py --rgb --output-dir outputs`. Use `--recompute` or
the notebook to refit the three Isomap embeddings and compare distances
with the known unrolled coordinates. Both graph and embedding errors are
included. Package the executed example with `python tools/prepare_figure_7_3.py
--figure-dir PATH --preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 7.4

From `docs/examples/figure-7-4/`, install the requirements and run
`python figure_7_4.py --rgb --output-dir outputs`. Use `--recompute` or the
notebook to regenerate the cylindrical strip, refit Isomap at k = 8 and 48,
and compare cross-seam edges and distance errors. Package the executed
example with `python tools/prepare_figure_7_4.py --figure-dir PATH
--preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 8.1

From `docs/examples/figure-8-1/`, install the requirements and run
`python figure_8_1.py --rgb --output-dir outputs`. The notebook checks the
same exact reconstruction before and after the affine map. This is a
schematic, not a fitted LLE embedding. Package the executed example with
`python tools/prepare_figure_8_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 8.2

From `docs/examples/figure-8-2/`, install the requirements and run
`python figure_8_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option refit LLE on the 378-point Swiss roll with k = 5, 8,
and 12 at alpha = 1e-5. Use `--sweep` for the exploratory parameter grid.
Package the executed example with `python tools/prepare_figure_8_2.py
--figure-dir PATH --preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 8.3

From `docs/examples/figure-8-3/`, install the requirements and run
`python figure_8_3.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 797 observations from Figure 7.4 and
fit LLE at three combinations of neighborhood size and regularization.
Package the executed example with `python tools/prepare_figure_8_3.py
--figure-dir PATH --preview IMAGE`, then rebuild and check the catalog.

## Reproduce Figure 9.1

From `docs/examples/figure-9-1/`, install the requirements and run
`python figure_9_1.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 378 Swiss-roll observations, compare
three edge weightings on a fixed graph, and measure the spread of the
nine highlighted points. Package the executed example with
`python tools/prepare_figure_9_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 9.2

From `docs/examples/figure-9-2/`, install the requirements and run
`python figure_9_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 797 observations from Figure 8.3,
fit three eigenmaps on the same graph, and compare neighborhood retention
and mean within-group distances. Package the executed example with
`python tools/prepare_figure_9_2.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 10.1

From `docs/examples/figure-10-1/`, install the requirements and run
`python figure_10_1.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 378 Swiss-roll observations, run
exact-gradient t-SNE at perplexities 10, 30, and 100, and compare
ten-neighbor retention. Package the executed example with
`python tools/prepare_figure_10_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 10.2

From `docs/examples/figure-10-2/`, install the requirements and run
`python figure_10_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 797 observations on the clustered
cylindrical strip and refit t-SNE at perplexities 10, 30, and 100.
They report ten-neighbor retention in observed and intrinsic coordinates.
Package the executed example with
`python tools/prepare_figure_10_2.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 11.1

From `docs/examples/figure-11-1/`, install the requirements and run
`python figure_11_1.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 378 Swiss-roll observations and
compare three UMAP fits, varying `n_neighbors` or `min_dist` relative
to the baseline. Package the executed example with
`python tools/prepare_figure_11_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 11.2

From `docs/examples/figure-11-2/`, install the requirements and run
`python figure_11_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 797 observations on the cylindrical
strip and compare three UMAP fits with different `n_neighbors` or
`min_dist` settings. Package the executed example with
`python tools/prepare_figure_11_2.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 12.1

From `docs/examples/figure-12-1/`, install the requirements and run
`python figure_12_1.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 378 Swiss-roll observations and
compare intrinsic neighbor retention with the retained diffusion
fraction at three settings. Package the executed example with
`python tools/prepare_figure_12_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 12.2

From `docs/examples/figure-12-2/`, install the requirements and run
`python figure_12_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the 797 observations on the cylindrical
strip and compare intrinsic neighbor retention and the retained diffusion
fraction at three settings. Package the executed example with
`python tools/prepare_figure_12_2.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 12.3

From `docs/examples/figure-12-3/`, install the requirements and run
`python figure_12_3.py --rgb --output-dir outputs`. The notebook and
`--recompute` option generate the Swiss roll and compare the full
Gaussian with its restriction to a symmetric 6-NN graph. A supplement
compares four profiles on that fixed graph. Package the example with
`python tools/prepare_figure_12_3.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 12.4

From `docs/examples/figure-12-4/`, install the requirements and run
`python figure_12_4.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the clustered cylindrical strip and
compare four weight profiles on the same symmetric 8-NN graph.
The book figure shows the global and local Gaussian maps. Package the
example with `python tools/prepare_figure_12_4.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 13.1

From `docs/examples/figure-13-1/`, install the requirements and run
`python figure_13_1.py --rgb --output-dir outputs`. The notebook and
`--recompute` option generate both Swiss rolls and fit LTSA and Hessian
LLE. A supplement compares all four fits with normalized references.
Package the executed example with
`python tools/prepare_figure_13_1.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figure 13.2

From `docs/examples/figure-13-2/`, install the requirements and run
`python figure_13_2.py --rgb --output-dir outputs`. The notebook and
`--recompute` option regenerate the clustered cylinder and fit LTSA and
Hessian LLE at four neighborhood sizes. The supplement includes all
eight maps and full-range views of both zoomed panels.
Package the executed example with
`python tools/prepare_figure_13_2.py --figure-dir PATH --preview IMAGE`,
then rebuild and check the catalog.

## Reproduce Figures 14.1 and 14.2

From `docs/examples/figure-14-1/` or `docs/examples/figure-14-2/`,
install the requirements and run `python figure_14_1.py --rgb` or
`python figure_14_2.py --rgb`, respectively. Each package includes
the same 600 observations and five fitted maps. Use `--recompute`
to regenerate the sample and refit the methods. Each executed notebook
compares the saved and recomputed neighborhood scores.
Package both with
`python tools/prepare_swiss_comparison.py --numerical-dir PATH --figure-dir PATH`,
then rebuild and check the catalog.

## Reproduce Figures 14.3 and 14.4

The two examples share 600 points on a Swiss roll with a rectangular
sampling gap. In `docs/examples/figure-14-3/` or `docs/examples/figure-14-4/`,
install the requirements and run `python figure_14_3.py --rgb` or
`python figure_14_4.py --rgb`. Add `--recompute` to regenerate the
sample and fit the five methods. Scores use straight-line distances
in the unrolled sheet rather than paths around the missing region.
Package both with
`python tools/prepare_swiss_comparison.py --dataset hole --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figures 14.5 and 14.6

The Stanford Bunny is courtesy of the [Stanford University Computer Graphics
Laboratory](https://graphics.stanford.edu/data/3Dscanrep/). Each example
contains the reconstructed mesh, sample indices, scores and five fits.
Install the requirements in `docs/examples/figure-14-5/` or
`docs/examples/figure-14-6/` and run `python figure_14_5.py --rgb` or
`python figure_14_6.py --rgb`, respectively. Use `--recompute` to repeat
the sampling, fitting and full-mesh shortest-path evaluation.
Package both with
`python tools/prepare_swiss_comparison.py --dataset bunny --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figure 14.7 and its two supplements

In `docs/examples/figure-14-7/`, install the requirements and run
`python figure_14_7.py --rgb` to plot the sensitivity curves and
`python uneven.py --rgb` to draw both uneven-sampling comparisons.
The notebooks use the same scripts. Add `--recompute` to refit the full
study (3,000 fits) or the single uneven sample (10 fits), respectively.
Package the three images and both executed notebooks with
`python tools/prepare_figure_14_7.py --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figures 14.8 and 14.9

In `docs/examples/figure-14-8/` or `docs/examples/figure-14-9/`,
install the requirements and run `python figure_14_8.py --rgb` or
`python figure_14_9.py --rgb`, respectively. Both examples use the same
1,200 handwritten digits from scikit-learn. Add `--recompute` to refit
from the pixels. The second notebook identifies the shared and replaced
neighbors of one handwritten seven.
Package both examples with
`python tools/prepare_swiss_comparison.py --dataset digits --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figures 14.10 and 14.11

In `docs/examples/figure-14-10/` or `docs/examples/figure-14-11/`,
install the requirements and run `python figure_14_10.py --rgb` or
`python figure_14_11.py --rgb`. Both use derived measurements from the
[10x Genomics PBMC 3k dataset](https://www.10xgenomics.com/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0).
Use `--recompute` to refit from the 30 PC scores, or `--counts-dir PATH`
with the filtered hg19 files to repeat the preprocessing. No raw count
matrix is included. See DATA_SOURCE.txt in each package for attribution.
Package both with
`python tools/prepare_swiss_comparison.py --dataset pbmc --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figure 14.12

Install the requirements in `docs/examples/figure-14-12/` and run
`python figure_14_12.py --rgb` there. The example uses archived coordinates
to recompute overlaps for 72 fits and the additional seed comparisons.
The two CSV files provide scale scores and recorded single-thread fit times.
Build the download with
`python tools/prepare_swiss_comparison.py --dataset scale --numerical-dir PATH --figure-dir PATH`.

## Reproduce Figure 15.1

Install the requirements in `docs/examples/figure-15-1/` and run
`python figure_15_1.py --rgb` there. The notebook checks the two
affine tangent planes in three dimensions before projection. No
external data are required. To package an executed example, run
`python tools/prepare_figure_15_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 15.2

Install the requirements in `docs/examples/figure-15-2/` and run
`python figure_15_2.py --rgb` there. The Python script and notebook
reconstruct the radius graphs, shortest paths and tangent estimates
without external data. To package an executed example, run
`python tools/prepare_figure_15_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 15.3

Install the requirements in `docs/examples/figure-15-3/` and run
`python figure_15_3.py --rgb` there. The script and notebook regenerate
the cylinder sample, both graphs and the two Gaussian degree profiles.
To package the reviewed result, run
`python tools/prepare_figure_15_3.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 15.4 and Table 15.1

Install the requirements in `docs/examples/figure-15-4/` and run
`python figure_15_4.py --rgb` there. The script regenerates the two
surfaces, the patch diagnostics and `outputs/data/table_15_1.csv`.
The notebook displays both the figure and the five table rows.
To package the reviewed result, run
`python tools/prepare_figure_15_4.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 16.1

Install the requirements in `docs/examples/figure-16-1/` and run
`python figure_16_1.py --rgb` there. The script and notebook regenerate
the heat profiles on the 128-vertex cycle, the analytic circle reference
and the 201 time points in `outputs/data/heat_flow.csv`.
To package the reviewed result, run
`python tools/prepare_figure_16_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 16.2 and Table 16.1

Install the requirements in `docs/examples/figure-16-2/` and run
`python figure_16_2.py --rgb` there. The script and notebook regenerate
the graph diagnostics and the table in `outputs/data/table_16_1.csv`.
To package the reviewed result, run
`python tools/prepare_figure_16_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 17.1

Install the requirements in `docs/examples/figure-17-1/` and run
`python figure_17_1.py --rgb` there. The script and notebook regenerate
the nine-point patch, the matrix in `outputs/data/residuals.csv` and
the separate check of quadratic scaling across 31 patch sizes.
To package the reviewed result, run
`python tools/prepare_figure_17_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 17.2

Install the requirements in `docs/examples/figure-17-2/` and run
`python figure_17_2.py --rgb` there. The script and notebook regenerate
the cylinder, paired coordinate axes, and four angular curves in
`outputs/data/angular_curves.csv` and check the Hessian components.
To package the reviewed result, run
`python tools/prepare_figure_17_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 18.1

Install the requirements in `docs/examples/figure-18-1/` and run
`python figure_18_1.py --rgb` there. The script and notebook regenerate
the circle experiment, including `outputs/data/mesh_errors.csv` and
`outputs/data/basis_rotation.csv`.
To package the reviewed result, run
`python tools/prepare_figure_18_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 18.2

Install the requirements in `docs/examples/figure-18-2/` and run
`python figure_18_2.py --rgb` there. The script and notebook regenerate
the results in `outputs/data/gap_sweep.csv` and `outputs/data/coordinates.csv`.
To package the reviewed result, run
`python tools/prepare_figure_18_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 19.1

Install the requirements in `docs/examples/figure-19-1/` and run
`python figure_19_1.py --rgb` there. The script and notebook regenerate
the latent labels and densities in `outputs/data/observations.csv` and
`outputs/data/densities.csv`. To package the reviewed result, run
`python tools/prepare_figure_19_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 19.2

Install the requirements in `docs/examples/figure-19-2/` and run
`python figure_19_2.py --rgb` there. The script and notebook regenerate
the replicate errors and curve coordinates in `outputs/data/replicates.csv`
and `outputs/data/curves.csv`. To package the reviewed result, run
`python tools/prepare_figure_19_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 20.1

Install the requirements in `docs/examples/figure-20-1/` and run
`python figure_20_1.py --rgb` there. The script and notebook regenerate
the sphere figure, the separate rank-three example, and both tables in
`outputs/data/replicates.csv` and `outputs/data/bandwidths.csv`.
To package the reviewed result, run
`python tools/prepare_figure_20_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 20.2

Install the requirements in `docs/examples/figure-20-2/` and run
`python figure_20_2.py --rgb` there. The script and notebook regenerate
the figure, the 15 candidate scores in `outputs/data/candidates.csv` and
the paired validation predictions in `outputs/data/reconstructions.csv`.
To package the reviewed result, run
`python tools/prepare_figure_20_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 20.3

Install the requirements in `docs/examples/figure-20-3/` and run
`python figure_20_3.py --rgb` there. The script and notebook regenerate
the samples and fits, the risk curves, the candidate scores in
`outputs/data/candidates.csv` and the numerical integration check in
`outputs/data/quadrature.csv`. No files from other examples are required.
To package the reviewed result, run
`python tools/prepare_figure_20_3.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 21.1

Install the requirements in `docs/examples/figure-21-1/` and run
`python figure_21_1.py --rgb` there. The script and notebook regenerate
the three point clouds, their spectral embeddings and the two rows of
losses. The paired coordinates and scores are in `outputs/data/coordinates.csv`
and `outputs/data/scores.csv`. To package the reviewed result, run
`python tools/prepare_figure_21_1.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 21.2

Install the requirements in `docs/examples/figure-21-2/` and run
`python figure_21_2.py --rgb` there. The script and notebook regenerate
the paired circle experiment, the 144 replicate-level records in
`outputs/data/replicates.csv` and the 72 plotted medians in
`outputs/data/medians.csv`. To package the reviewed result, run
`python tools/prepare_figure_21_2.py --figure-dir PATH --preview PNG`.

## Reproduce Figure 21.3 and Table 21.1

Install the requirements in `docs/examples/figure-21-3/` and run
`python figure_21_3.py --rgb` in that directory. The script and notebook
recreate the four graphs and embeddings. The notebook checks the counts
and degree shares in `outputs/data/graph_summary.csv` against the retained
and removed observations in `outputs/data/coordinates.csv`. To package
the reviewed result, run
`python tools/prepare_figure_21_3.py --figure-dir PATH --preview PNG`.

## Reproduce Figures 22.1 and 22.2 and Table 22.1

Install the requirements in the selected example directory and run
`python figure_22_1.py --rgb` or `python figure_22_2.py --rgb` there.
The latter package includes `table_22_1.py` and its executed notebook.
Run `python table_22_1.py` beside `figure_22_2.py` to reproduce the
four table rows and the supplementary bandwidth comparison.

Package each approved image with
`python tools/prepare_chapter_22.py --figure-dir PATH --preview PNG`.
Use the original PNG name, `highdim_spike_calibration.png` or
`highdim_circle.png`, to select the corresponding example.

## Reproduce Figure 23.1 and Tables 23.1 and 23.2

After installing the example requirements, run `python figure_23_1.py --rgb`
for the figure and Table 23.1. Run `python table_23_2.py` for the stability
table or add `--recompute` to refit both methods from scratch. Both scripts
have executed notebooks. The data directory includes per-run results.

Package the reviewed image with
`python tools/prepare_chapter_23.py --figure-dir PATH --preview stability_circle_basis.png`.

## Reproduce Figures 24.1 and 24.2 and Table 24.1

Run `python figure_24_1.py --rgb` or `python figure_24_2.py --rgb`
from the corresponding extracted directory. The default uses saved
models. Add `--recompute` to generate new fits with the published seeds.
Each notebook shows its figure and supplementary diagnostics. Each
script reproduces its own three rows of the combined table.

Package each example with
`python tools/prepare_chapter_24.py --figure-dir PATH --preview PNG`,
using the source image name `autoencoder_surface_layouts.png` or
`autoencoder_populations_layouts.png`.

## Reproduce Figures 25.1 and 25.2 and Table 25.1

In the corresponding extracted directory, run `python figure_25_1.py --rgb`
or `python figure_25_2.py --rgb`. Each example uses the saved fits by default,
reproduces the full four-row table, and provides an executed notebook with
KL diagnostics. Add `--recompute` to regenerate the splits and refit all
twelve models.

To package one example, run
`python tools/prepare_chapter_25.py --figure-dir PATH --preview PNG`
using `vae_posterior_comparison.png` or `vae_generation_gap.png`.

## Reproduce Figures 26.1 and 26.2 and Table 26.1

In the corresponding extracted directory, run `python figure_26_1.py --rgb`
or `python figure_26_2.py --rgb`. Either example reproduces the complete
table from twelve archived models. Use `--recompute` to retrain them.
The supplementary plot compares validation histories and test diagnostics.

To package one example, run
`python tools/prepare_chapter_26.py --figure-dir PATH --preview PNG`
using `contrastive_surface_pairs.png` or `contrastive_population_pairs.png`.

## Reproduce Figures 27.1 and 27.2 and Table 27.1

In the corresponding extracted directory, run `python figure_27_1.py --rgb`
or `python figure_27_2.py --rgb`. Both examples reproduce the complete table
from 36 saved fits. Add `--recompute` to regenerate the data and retrain.
The notebooks also show the validation histories and spread diagnostics.

To package one example, run
`python tools/prepare_chapter_27.py --figure-dir PATH --preview PNG`
using `self_supervised_surface_spread.png` or `self_supervised_nuisance_comparison.png`.

## Reproduce Figures 28.1-28.5 and Tables 28.1-28.2

Each single-cell ZIP includes an executed notebook, its plotting script and derived
inputs for offline use. Run `python figure_28_1.py --rgb` in the first package,
substituting the corresponding number for the others. The optional full analysis
uses `requirements-refit.txt` and `--recompute` to retrieve and verify the
GSE100866 CBMC files. Never commit download caches, barcode IDs or count matrices.
Package each example with
`python tools/prepare_chapter_28.py --figure-dir PATH --preview PNG`.

## Reproduce Figures 30.1-30.5 and Tables 30.1-30.2

Each EEG and ECG download contains one offline plotting script and an executed
notebook, plus both tables and a six-level sensitivity sweep. In the extracted
folder install `requirements.txt`, then run e.g. `python figure_30_5.py --rgb`.
The optional `--recompute` path requires curl and `requirements-refit.txt`;
it obtains selected PhysioNet recordings and refits both studies. See
`DATA_SOURCE.txt` for attribution. The ECG sweep changes delay only.
Maintainers: `python tools/prepare_chapter_30.py --figure-dir PATH --preview PNG`.

## Reproduce Figures 29.1-29.5 and Tables 29.1-29.2

Each Medical Imaging ZIP includes a Python script, an executed notebook,
the offline display data, two tables and neighborhood scores. Use Python
3.12, install `requirements.txt`, then run `python figure_29_1.py --rgb`
with the matching figure number. PathMNIST and OCTMNIST examples are
from [MedMNIST+](https://zenodo.org/records/10519652) (CC BY 4.0).
For an optional full refit outside this repository, install
`requirements-refit.txt` and add `--recompute`. This downloads the original
archives and pretrained weights. Package each reviewed folder with
`python tools/prepare_chapter_29.py --figure-dir PATH --preview PNG`.

## Updates

Examples are added after the author reviews them. Each example should document
its dependencies, random seed, source data, preprocessing, and output paths.
Do not commit restricted datasets, credentials, unpublished manuscript files,
publisher correspondence, or machine-specific environment folders.

The software license is not yet specified. No third-party dataset is
redistributed as raw counts. Figure 1.2 includes derived coordinates and
cluster assignments from the CC BY 4.0 10x Genomics PBMC 3K dataset; see its
DATA_SOURCE.txt for attribution and transformations. Rights to book text and
published artwork are separate from this companion repository.

## Reproduce Figure 1.2

Download its complete example or open `docs/examples/figure-1-2/`. In that folder:

```sh
python -m pip install -r requirements.txt
python figure_1_2.py --rgb --output-dir outputs
```

Archived coordinates reproduce the reviewed figure without a raw-data download.
The notebook calls the same script. Add `--recompute` to fit the documented
pipeline to the original counts; small numerical differences can affect t-SNE.

## Update the Figure 1.2 Download

From this repository, run `python tools/prepare_figure_1_2.py --figure-dir PATH
--preview IMAGE`, pointing to the finalized author folder and its approved PNG.
Then run `python tools/version_assets.py` and `python tools/check_site.py`.
The packager includes only code, notebook, requirements, attribution, and the
two archived data files. Do not add raw counts or manuscript sources.
