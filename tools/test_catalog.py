"""Check that the figure collection scales without a homepage image gallery."""

from copy import deepcopy
import unittest

from build_catalog import DOCS, build_catalog, load_figures, render_catalog, render_figure, validate_figures


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.figures = load_figures()

    def test_catalog_keeps_old_anchors_and_links_to_dedicated_pages(self):
        html = render_catalog(self.figures)
        self.assertNotIn("<img", html)
        for figure in self.figures:
            self.assertIn(f'id="{figure["slug"]}"', html)
            self.assertIn(f'href="figures/{figure["slug"]}.html"', html)
            self.assertIn(f'aria-label="View Figure {figure["number"]}"', html)

    def test_one_hundred_figures_still_have_no_embedded_images(self):
        figures = []
        for chapter in range(1, 11):
            for number in range(1, 11):
                item = deepcopy(self.figures[0])
                item.update(chapter=chapter, chapter_title=f"Test chapter {chapter}",
                            number=f"{chapter}.{number}", slug=f"figure-{chapter}-{number}")
                figures.append(item)
        html = render_catalog(figures)
        self.assertEqual(html.count("data-figure-row "), 100)
        self.assertEqual(html.count("data-chapter-group "), 10)
        self.assertNotIn("<img", html)
        self.assertLess(len(html), 100_000)

    def test_detail_page_has_figure_downloads_and_home_links(self):
        for figure in self.figures:
            html = render_figure(figure, '<header><a href="#code">Catalog</a></header>', '<footer>Book companion</footer>')
            self.assertIn(f'src="../{figure["image"]}"', html)
            self.assertIn(f'../downloads/{figure["slug"]}.zip', html)
            self.assertIn('../index.html#code', html)
            self.assertIn(figure["stem"] + '.py --rgb --output-dir outputs', html)
            self.assertEqual(html.count('<img '), 1)

    def test_duplicate_slugs_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_figures([self.figures[0], deepcopy(self.figures[0])])

    def test_noise_control_page_defines_mismatches_without_overclaiming(self):
        figure = next(item for item in self.figures if item["number"] == "2.3")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("not supplied directly to t-SNE", html)
        self.assertIn("not automatically large latent separations", html)
        self.assertIn("does not establish an inherent failure", html)
        self.assertIn("Regenerate data and embeddings", html)

    def test_geometric_patterns_are_separate_simulations_not_embeddings(self):
        figure = next(item for item in self.figures if item["number"] == "3.1")
        self.assertEqual(figure["chapter"], 3)
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("three separate simulated datasets", html)
        self.assertIn("not three embeddings", html)
        self.assertIn("Only panel (b) uses the continuous factor", html)
        self.assertIn("not inferred temporal or biological direction", html)
        self.assertIn("Regenerate the simulations", html)
        self.assertNotIn("downloads the original counts", html)

    def test_dimension_example_explains_ordering_and_noisy_full_rank_data(self):
        figure = next(item for item in self.figures if item["number"] == "3.2")
        self.assertEqual(figure["chapter"], 3)
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("all 360 observations and 50", html)
        self.assertIn("not an ordering inferred from PCA", html)
        self.assertIn("all 50 variance components", html)
        self.assertIn("79.0% of total standardized variance", html)
        self.assertIn("not imply an exactly rank-two", html)
        self.assertIn("Regenerate data and PCA", html)
        self.assertNotIn("downloads the original counts", html)

    def test_neighborhood_example_explains_full_input_and_deliberate_focal_choice(self):
        figure = next(item for item in self.figures if item["number"] == "3.3")
        self.assertEqual(figure["chapter"], 3)
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("both five-neighbor sets use all three variables", html)
        self.assertIn("deliberately selected", html)
        self.assertIn("not a learned embedding", html)
        self.assertIn("not a guarantee that standardization", html)
        self.assertIn("Regenerate data and neighborhoods", html)
        self.assertNotIn("downloads the original counts", html)

    def test_imaging_schematic_explains_scope_sites_and_marker_sizes(self):
        figure = next(item for item in self.figures if item["number"] == "4.1")
        self.assertEqual(figure["chapter"], 4)
        self.assertEqual(figure["chapter_title"], "Statistical Noise and Measurement Error")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("constructed schematic", html)
        self.assertIn("not an analysis of real imaging data", html)
        self.assertIn("not randomized site allocation", html)
        self.assertIn("Marker size does not encode data", html)
        self.assertIn("No neighborhood graph is computed", html)
        self.assertIn("Regenerate the schematic", html)
        self.assertNotIn("downloads the original counts", html)

    def test_noise_and_batch_example_explains_graphs_and_separate_pca(self):
        figure = next(item for item in self.figures if item["number"] == "4.2")
        self.assertEqual(figure["chapter"], 4)
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("full 40-dimensional", html)
        self.assertIn("12 deterministically selected", html)
        self.assertIn("not automatically scientific errors", html)
        self.assertIn("not randomized allocation", html)
        self.assertIn("independently fitted PCA bases", html)
        self.assertIn("same noisy observations", html)
        self.assertIn("Regenerate data, graphs, and PCA", html)
        self.assertNotIn("downloads the original counts", html)

    def test_manifold_example_distinguishes_forward_mapping_from_recovery(self):
        figure = next(item for item in self.figures if item["number"] == "5.1")
        self.assertEqual(figure["chapter"], 5)
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("608", html)
        self.assertIn("not additional observations", html)
        self.assertIn("not a numerical data origin", html)
        self.assertIn("No embedding algorithm is fitted", html)
        self.assertIn("Regenerate the analytic mapping", html)
        self.assertNotIn("downloads the original counts", html)

    def test_conceptual_schematic_does_not_promise_a_simulation(self):
        figure = next(item for item in self.figures if item["number"] == "5.2")
        self.assertFalse(figure["recompute"])
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("not a numerical simulation", html)
        self.assertIn("Export approved schematic", html)
        self.assertIn("Download schematic package", html)
        self.assertIn("PROMPT.txt", html)
        self.assertIn("figure_5_2_source.png", html)
        self.assertIn("Ghostscript is not required", html)
        self.assertNotIn("--recompute", html)
        self.assertNotIn("Install Ghostscript", html)
        self.assertTrue(all(line == line.rstrip() for line in html.splitlines()))

    def test_mds_page_explains_alignment_and_spectrum_display_range(self):
        figure = next(item for item in self.figures if item["number"] == "6.1")
        self.assertEqual(figure["chapter_title"], "Multidimensional Scaling")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("MDS receives only the distance matrix", html)
        self.assertIn("without rescaling", html)
        self.assertIn("first ten signed eigenvalues", html)
        self.assertIn("All 60 eigenvalues remain computed and archived", html)
        self.assertIn("not clusters inferred by MDS", html)
        self.assertIn("Regenerate data and MDS", html)

    def test_mds_diagnostics_explain_signed_spectrum_and_known_labels(self):
        figure = next(item for item in self.figures if item["number"] == "6.2")
        self.assertEqual(figure["chapter_title"], "Multidimensional Scaling")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("All 72 signed eigenvalues", html)
        self.assertIn("not clusters inferred by MDS", html)
        self.assertIn("no exact Euclidean realization in any dimension", html)
        self.assertIn("both dimension truncation and non-Euclidean", html)
        self.assertIn("not a statistical dimension-selection rule", html)
        self.assertIn("Regenerate data and diagnostics", html)

    def test_isomap_uses_the_full_graph_not_just_the_displayed_section(self):
        figure = next(item for item in self.figures if item["number"] == "7.1")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("all 378 points", html)
        self.assertIn("42 points in that cross-section", html)
        self.assertIn("not an error bound", html)
        self.assertIn("figure_7_1.py --recompute --rgb", html)
        self.assertIn("data-chapter-count>1 figure</span>", render_catalog([figure]))

    def test_isomap_neighborhood_rows_and_cross_fold_counts(self):
        figure = next(item for item in self.figures if item["number"] == "7.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("top row shows radius graphs", html)
        self.assertIn("bottom row shows symmetrized k-nearest-neighbor graphs", html)
        self.assertIn("818 cross-fold edges", html)
        self.assertIn("60 cross-fold edges", html)
        self.assertIn("figure_7_2.py --recompute --rgb", html)

    def test_isomap_recovery_uses_embedding_errors_and_common_scale(self):
        figure = next(item for item in self.figures if item["number"] == "7.3")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("without rescaling", html)
        self.assertIn("7.9% to 1.1%", html)
        self.assertIn("43.2%", html)
        self.assertIn("E_Y", html)
        self.assertIn("figure_7_3.py --recompute --rgb", html)

    def test_isomap_cylinder_distinguishes_graph_and_fitted_errors(self):
        figure = next(item for item in self.figures if item["number"] == "7.4")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("223 edges cross the seam", html)
        self.assertIn("4.0% to 0.6%", html)
        self.assertIn("3.7% to 14.3%", html)
        self.assertIn("not supplied to Isomap", html)
        self.assertIn("figure_7_4.py --recompute --rgb", html)

    def test_lle_schematic_distinguishes_transformation_from_refitting(self):
        figure = next(item for item in self.figures if item["number"] == "8.1")
        self.assertIn("Chapter 8: Locally Linear Embedding", render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("0.45, 0.30, and 0.25", html)
        self.assertIn("not a fitted LLE embedding", html)
        self.assertIn("Download schematic package", html)
        self.assertNotIn("--recompute", html)

    def test_lle_swiss_roll_uses_the_reviewed_fits_and_coordinate_error(self):
        figure = next(item for item in self.figures if item["number"] == "8.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("k = 5, 8, 12", html)
        self.assertIn("α = 10⁻⁵", html)
        for value in ("0.026", "0.980", "0.908"):
            self.assertIn(value, html)
        self.assertIn("not a percentage", html)
        self.assertIn("figure_8_2.py --recompute --rgb", html)

    def test_lle_cylinder_identifies_grid_points_and_both_parameter_changes(self):
        figure = next(item for item in self.figures if item["number"] == "8.3")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("437 gray grid points", html)
        self.assertIn("All 797 observations enter LLE", html)
        for value in ("k to 24", "α to 0.1", "0.026", "0.507", "0.470"):
            self.assertIn(value, html)
        self.assertIn("figure_8_3.py --recompute --rgb", html)

    def test_eigenmaps_swiss_roll_identifies_highlighted_column_and_fixed_graph(self):
        figure = next(item for item in self.figures if item["number"] == "9.1")
        self.assertIn("Chapter 9: Laplacian Eigenmaps", render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("nine red diamonds", html)
        self.assertIn("1,224 edges", html)
        for value in ("3.090", "0.066", "0.037", "0.042"):
            self.assertIn(value, html)
        self.assertIn("figure_9_1.py --recompute --rgb", html)

    def test_eigenmaps_cylinder_retention_and_grid(self):
        figure = next(item for item in self.figures if item["number"] == "9.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("437 gray grid points", html)
        self.assertIn("3,762 edges", html)
        for score in ("0.592", "0.491", "0.594"):
            self.assertIn(score, html)
        self.assertIn("figure_9_2.py --recompute --rgb", html)

    def test_tsne_swiss_roll_shows_perplexity_and_intrinsic_retention(self):
        figure = next(item for item in self.figures if item["number"] == "10.1")
        self.assertIn("Chapter 10: t-SNE", render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("Perplexities 10, 30, 100", html)
        for score in ("0.794", "0.771", "0.437"):
            self.assertIn(score, html)
        self.assertIn("figure_10_1.py --recompute --rgb", html)

    def test_tsne_cylinder_shows_perplexity_and_intrinsic_retention(self):
        figure = next(item for item in self.figures if item["number"] == "10.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("797 observations", html)
        self.assertIn("Perplexities 10, 30, 100", html)
        for score in ("0.783", "0.836", "0.855"):
            self.assertIn(score, html)
        self.assertIn("figure_10_2.py --recompute --rgb", html)

    def test_umap_swiss_roll_compares_graph_and_layout(self):
        figure = next(item for item in self.figures if item["number"] == "11.1")
        self.assertIn("Chapter 11: UMAP", render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("378 observations", "n_neighbors", "min_dist", "0.578", "0.499", "0.610"):
            self.assertIn(value, html)
        self.assertIn("figure_11_1.py --recompute --rgb", html)

    def test_umap_cylinder_compares_graph_and_layout(self):
        figure = next(item for item in self.figures if item["number"] == "11.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("797 observations", "437 grid points", "n_neighbors", "min_dist",
                      "0.768", "0.771", "0.812"):
            self.assertIn(value, html)
        self.assertIn("figure_11_2.py --recompute --rgb", html)

    def test_diffusion_swiss_roll_compares_both_diagnostics(self):
        figure = next(item for item in self.figures if item["number"] == "12.1")
        self.assertIn("Chapter 12: Diffusion Maps", render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("378 observations", "42 visible locations", "0.379", "0.378",
                      "0.373", "0.074", "0.934", "0.079"):
            self.assertIn(value, html)
        self.assertIn("figure_12_1.py --recompute --rgb", html)

    def test_diffusion_cylinder_compares_both_diagnostics(self):
        figure = next(item for item in self.figures if item["number"] == "12.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("797 observations", "437 grid points", "0.772", "0.440",
                      "0.026", "0.329", "0.028"):
            self.assertIn(value, html)
        self.assertIn("figure_12_2.py --recompute --rgb", html)

    def test_diffusion_swiss_compares_support_and_fixed_graph_profiles(self):
        figure = next(item for item in self.figures if item["number"] == "12.3")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("378 observations", "71,253", "1,224", "0.379", "0.407",
                      "0.074", "0.035", "Recompute all five maps"):
            self.assertIn(value, html)
        self.assertIn("figure_12_3.py --recompute --rgb", html)

    def test_diffusion_cylinder_compares_weights_on_fixed_graph(self):
        figure = next(item for item in self.figures if item["number"] == "12.4")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("797 observations", "3,762 edges", "437 grid points", "0.761",
                      "0.609", "0.018", "0.021", "Recompute all four maps"):
            self.assertIn(value, html)
        self.assertIn("figure_12_4.py --recompute --rgb", html)

    def test_tangent_methods_compare_both_swiss_rolls(self):
        figure = next(item for item in self.figures if item["number"] == "13.1")
        self.assertIn("Chapter 13: Local Tangent Space Alignment and Hessian LLE",
                      render_catalog([figure]))
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("1,050 observations", "378", "13 points per patch", "0.980",
                      "0.982", "0.375", "0.408", "Recompute all four embeddings"):
            self.assertIn(value, html)
        self.assertIn("figure_13_1.py --recompute --rgb", html)

    def test_tangent_cylinder_compares_four_neighborhood_sizes(self):
        figure = next(item for item in self.figures if item["number"] == "13.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        for value in ("797 observations", "k = 8, 12, 20, and 32", "0.920", "0.658",
                      "0.650", "0.516", "0.195", "0.546", "0.197",
                      "Recompute all eight embeddings"):
            self.assertIn(value, html)
        self.assertIn("figure_13_2.py --recompute --rgb", html)

    def test_swiss_comparison_pages_share_the_sample(self):
        pair = [item for item in self.figures if item["number"] in ("14.1", "14.2")]
        self.assertEqual(len(pair), 2)
        self.assertIn("Chapter 14: Comparative Study", render_catalog(pair))
        for n, figure in enumerate(pair, start=1):
            html = render_figure(figure, '<header></header>', '<footer></footer>')
            self.assertIn(f"figure_14_{n}.py --recompute --rgb", html)
            self.assertIn(f"downloads/figure-14-{n}.zip", html)
            self.assertIn("600 observations", html)
            self.assertIn("Recompute all five embeddings", html)
            self.assertIn("0.542" if n == 1 else "0.134", html)

    def test_gap_pair_uses_the_unrolled_reference(self):
        pair = [item for item in self.figures if item["number"] in ("14.3", "14.4")]
        self.assertEqual(len(pair), 2)
        for n, figure in enumerate(pair, start=3):
            html = render_figure(figure, '<header></header>', '<footer></footer>')
            for text in ("600 observations", "straight-line distances", "dashed rectangle",
                         f"downloads/figure-14-{n}.zip", f"figure_14_{n}.py --recompute --rgb"):
                self.assertIn(text, html)
            self.assertIn("0.508" if n == 3 else "0.131", html)

    def test_bunny_pair_distinguishes_the_mesh_reference(self):
        pair = [item for item in self.figures if item["number"] in ("14.5", "14.6")]
        self.assertEqual(len(pair), 2)
        for n, figure in enumerate(pair, start=5):
            html = render_figure(figure, '<header></header>', '<footer></footer>')
            for text in ("2,000 vertices", "Stanford University Computer Graphics Laboratory",
                         "https://graphics.stanford.edu/data/3Dscanrep/", "mesh edges",
                         f"downloads/figure-14-{n}.zip", f"figure_14_{n}.py --recompute --rgb"):
                self.assertIn(text, html)
            self.assertIn("0.879" if n == 5 else "79.5%", html)

    def test_kde_page_explains_estimator_and_percentile_band(self):
        figure = next(item for item in self.figures if item["number"] == "2.2")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("not a confidence interval", html)
        self.assertIn("smoothed empirical densities", html)
        self.assertIn("Regenerate the simulation", html)
        self.assertNotIn("downloads the original counts", html)

    def test_coverage_example_uses_chapter_two_and_explains_zero_hits(self):
        figure = next(item for item in self.figures if item["number"] == "2.1")
        self.assertEqual(figure["chapter"], 2)
        self.assertEqual(figure["chapter_title"], "Curse of Dimensionality")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("not proof of exactly zero coverage", html)
        self.assertIn("figure_2_1.py --rgb --output-dir outputs", html)
        self.assertNotIn("downloads the original counts", html)

    def test_sensitivity_page_explains_fixed_input_and_cluster_caveat(self):
        figure = next(item for item in self.figures if item["number"] == "1.4")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("Perplexity 5, 35, 75", html)
        self.assertIn("not definitive cell-type annotations", html)
        self.assertIn("figure_1_4.py --recompute --rgb", html)

    def test_simulation_refit_does_not_claim_to_download_counts(self):
        figure = next(item for item in self.figures if item["number"] == "1.3")
        html = render_figure(figure, '<header></header>', '<footer></footer>')
        self.assertIn("No dataset download is required", html)
        self.assertNotIn("downloads the original counts", html)
        self.assertIn("figure_1_3.py --recompute --rgb", html)

    def test_unsafe_image_path_is_rejected(self):
        figure = deepcopy(self.figures[0])
        figure["image"] = "../../bookpub/main.pdf"
        with self.assertRaises(ValueError):
            validate_figures([figure])

    def test_text_is_escaped(self):
        figure = deepcopy(self.figures[0])
        figure["title"] = '<script>alert("test")</script>'
        self.assertNotIn('<script>alert', render_catalog([figure]))
        self.assertIn('&lt;script&gt;', render_catalog([figure]))

    def test_generated_pages_are_current(self):
        self.assertEqual(len(build_catalog(DOCS, check=True)), len(self.figures) + 1)


if __name__ == "__main__":
    unittest.main()
