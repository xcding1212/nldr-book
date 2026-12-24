"""Validate local site links, public notebook, and downloadable archive."""

from html.parser import HTMLParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
import zipfile

from version_assets import version_asset_urls
from build_catalog import build_catalog, load_figures

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, "Duplicate id: " + attrs["id"]
            self.ids.add(attrs["id"])
        for attribute in ("href", "src"):
            if attribute in attrs:
                self.links.append(attrs[attribute])
        if tag == "img":
            assert attrs.get("alt"), "An image lacks alternative text"
            self.images.append(attrs.get("src"))


def check():
    build_catalog(DOCS, check=True)
    assert not version_asset_urls(DOCS, write=False), "Stale stylesheet or script version in page URLs"
    page = Page()
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    page.feed(html)
    assert html.index('class="byline"') < html.index('class="code-credit"') < html.index('class="hero-description"')
    assert 'aria-labelledby="code-credit-heading"' in html
    assert "Code Review and Testing" in html and "<strong>Liyi Ding</strong>" in html
    assert page.images == ["assets/swiss-roll.svg"], "Keep just one illustration on the homepage"
    assert 'data-figure-catalog' in html and 'data-figure-search' in html
    pages = {(DOCS / "index.html").resolve(): page}
    figures = load_figures(DOCS)
    for figure in figures:
        path = (DOCS / "figures" / (figure["slug"] + ".html")).resolve()
        detail = Page()
        detail.feed(path.read_text(encoding="utf-8"))
        assert detail.images == ["../" + figure["image"]]
        assert figure["slug"] in page.ids, "Keep existing figure anchors"
        assert f'figures/{figure["slug"]}.html' in page.links
        assert f'../downloads/{figure["slug"]}.zip' in detail.links
        pages[path] = detail
    for origin, parsed_page in pages.items():
        for link in parsed_page.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            target = (origin.parent / unquote(parsed.path)).resolve() if parsed.path else origin
            assert target.is_relative_to(DOCS.resolve()), "Link leaves site: " + link
            assert target.is_file(), "Missing linked file: " + link
            if parsed.fragment:
                assert target in pages and unquote(parsed.fragment) in pages[target].ids, "Missing section: " + link
    examples = {
        "figure-1-1": ("figure_1_1", {"figure_1_1.py", "figure_1_1.ipynb", "requirements.txt", "README.txt"}),
        "figure-1-2": ("figure_1_2", {"figure_1_2.py", "figure_1_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/intro_embedding_coordinates.npz", "data/intro_embedding_coordinates.json"}),
        "figure-1-3": ("figure_1_3", {"figure_1_3.py", "figure_1_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/reviewed_coordinates.npz", "data/reviewed_coordinates.json"}),
        "figure-1-4": ("figure_1_4", {"figure_1_4.py", "figure_1_4.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/intro_tsne_sensitivity_coordinates.npz", "data/intro_tsne_sensitivity_coordinates.json"}),
        "figure-2-1": ("figure_2_1", {"figure_2_1.py", "figure_2_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/coverage_results.npz", "data/coverage_results.json"}),
        "figure-2-2": ("figure_2_2", {"figure_2_2.py", "figure_2_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-2-3": ("figure_2_3", {"figure_2_3.py", "figure_2_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-3-1": ("figure_3_1", {"figure_3_1.py", "figure_3_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-3-2": ("figure_3_2", {"figure_3_2.py", "figure_3_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-3-3": ("figure_3_3", {"figure_3_3.py", "figure_3_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-4-1": ("figure_4_1", {"figure_4_1.py", "figure_4_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-4-2": ("figure_4_2", {"figure_4_2.py", "figure_4_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-5-1": ("figure_5_1", {"figure_5_1.py", "figure_5_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-5-2": ("figure_5_2", {"figure_5_2.py", "figure_5_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "PROMPT.txt", "artwork/figure_5_2_source.png", "artwork/asset_manifest.json"}),
        "figure-6-1": ("figure_6_1", {"figure_6_1.py", "figure_6_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-6-2": ("figure_6_2", {"figure_6_2.py", "figure_6_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/simulation_inputs.npz", "data/simulation_inputs.json"}),
        "figure-7-1": ("figure_7_1", {"figure_7_1.py", "figure_7_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/swiss_roll_section.npz", "data/swiss_roll_section.json"}),
        "figure-7-2": ("figure_7_2", {"figure_7_2.py", "figure_7_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/swiss_roll_graphs.npz", "data/swiss_roll_graphs.json"}),
        "figure-7-3": ("figure_7_3", {"figure_7_3.py", "figure_7_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/swiss_roll_embeddings.npz", "data/swiss_roll_embeddings.json"}),
        "figure-7-4": ("figure_7_4", {"figure_7_4.py", "figure_7_4.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/cylindrical_strip.npz", "data/cylindrical_strip.json"}),
        "figure-8-1": ("figure_8_1", {"figure_8_1.py", "figure_8_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/affine_reconstruction.npz", "data/affine_reconstruction.json"}),
        "figure-8-2": ("figure_8_2", {"figure_8_2.py", "figure_8_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/swiss_roll_lle.npz", "data/swiss_roll_lle.json"}),
        "figure-8-3": ("figure_8_3", {"figure_8_3.py", "figure_8_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/cylindrical_strip_lle.npz", "data/cylindrical_strip_lle.json"}),
        "figure-9-1": ("figure_9_1", {"figure_9_1.py", "figure_9_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/swiss_roll_eigenmaps.npz", "data/swiss_roll_eigenmaps.json"}),
        "figure-9-2": ("figure_9_2", {"figure_9_2.py", "figure_9_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                   "data/cylindrical_strip_eigenmaps.npz", "data/cylindrical_strip_eigenmaps.json"}),
        "figure-10-1": ("figure_10_1", {"figure_10_1.py", "figure_10_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_roll_tsne.npz", "data/swiss_roll_tsne.json"}),
        "figure-10-2": ("figure_10_2", {"figure_10_2.py", "figure_10_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/cylindrical_strip_tsne.npz", "data/cylindrical_strip_tsne.json"}),
        "figure-11-1": ("figure_11_1", {"figure_11_1.py", "figure_11_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_roll_umap.npz", "data/swiss_roll_umap.json"}),
        "figure-11-2": ("figure_11_2", {"figure_11_2.py", "figure_11_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/cylindrical_strip_umap.npz", "data/cylindrical_strip_umap.json"}),
        "figure-12-1": ("figure_12_1", {"figure_12_1.py", "figure_12_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_roll_diffusion.npz", "data/swiss_roll_diffusion.json"}),
        "figure-12-2": ("figure_12_2", {"figure_12_2.py", "figure_12_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/cylindrical_strip_diffusion.npz", "data/cylindrical_strip_diffusion.json"}),
        "figure-12-3": ("figure_12_3", {"figure_12_3.py", "figure_12_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_roll_diffusion_support.npz", "data/swiss_roll_diffusion_support.json"}),
        "figure-12-4": ("figure_12_4", {"figure_12_4.py", "figure_12_4.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/cylindrical_strip_diffusion_profiles.npz", "data/cylindrical_strip_diffusion_profiles.json"}),
        "figure-13-1": ("figure_13_1", {"figure_13_1.py", "figure_13_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_roll_tangent.npz", "data/swiss_roll_tangent.json"}),
        "figure-13-2": ("figure_13_2", {"figure_13_2.py", "figure_13_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/cylindrical_strip_tangent.npz", "data/cylindrical_strip_tangent.json"}),
        "figure-14-1": ("figure_14_1", {"figure_14_1.py", "figure_14_1.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_comparison_1.npz", "data/swiss_comparison_1.json"}),
        "figure-14-2": ("figure_14_2", {"figure_14_2.py", "figure_14_2.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/swiss_comparison_2.npz", "data/swiss_comparison_2.json"}),
        "figure-14-3": ("figure_14_3", {"figure_14_3.py", "figure_14_3.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/hole_comparison_3.npz", "data/hole_comparison_3.json"}),
        "figure-14-4": ("figure_14_4", {"figure_14_4.py", "figure_14_4.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/hole_comparison_4.npz", "data/hole_comparison_4.json"}),
        "figure-14-5": ("figure_14_5", {"figure_14_5.py", "figure_14_5.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/bunny_comparison_5.npz", "data/bunny_comparison_5.json"}),
        "figure-14-6": ("figure_14_6", {"figure_14_6.py", "figure_14_6.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/bunny_comparison_6.npz", "data/bunny_comparison_6.json"}),
        "figure-14-7": ("figure_14_7", {"figure_14_7.py", "figure_14_7.ipynb", "swiss_methods.py",
                                    "uneven.py", "uneven.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/scores.csv", "data/summary.csv", "data/uneven.npz"}),
        "figure-14-8": ("figure_14_8", {"figure_14_8.py", "figure_14_8.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/digits_comparison_8.npz", "data/digits_comparison_8.json"}),
        "figure-14-9": ("figure_14_9", {"figure_14_9.py", "figure_14_9.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                    "data/digits_comparison_9.npz", "data/digits_comparison_9.json"}),
        "figure-14-10": ("figure_14_10", {"figure_14_10.py", "figure_14_10.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                      "data/pbmc_comparison_10.npz", "data/pbmc_comparison_10.json"}),
        "figure-14-11": ("figure_14_11", {"figure_14_11.py", "figure_14_11.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                      "data/pbmc_comparison_11.npz", "data/pbmc_comparison_11.json"}),
        "figure-14-12": ("figure_14_12", {"figure_14_12.py", "figure_14_12.ipynb", "requirements.txt", "README.txt", "DATA_SOURCE.txt",
                                      "data/scale_comparison_12.npz", "data/scale_comparison_12.json",
                                      "data/scale_scores.csv", "data/fit_times.csv"}),
        "figure-15-1": ("figure_15_1", {"figure_15_1.py", "figure_15_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/geometry.npz", "data/geometry.json"}),
        "figure-15-2": ("figure_15_2", {"figure_15_2.py", "figure_15_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/folded.npz", "data/folded.json"}),
        "figure-15-3": ("figure_15_3", {"figure_15_3.py", "figure_15_3.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/density.npz", "data/density.json"}),
        "figure-15-4": ("figure_15_4", {"figure_15_4.py", "figure_15_4.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/patches.npz", "data/patches.json",
                                     "data/table_15_1.csv"}),
        "figure-16-1": ("figure_16_1", {"figure_16_1.py", "figure_16_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/circle.npz", "data/circle.json",
                                     "data/heat_flow.csv"}),
        "figure-16-2": ("figure_16_2", {"figure_16_2.py", "figure_16_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/bottleneck.npz", "data/bottleneck.json",
                                     "data/table_16_1.csv"}),
        "figure-17-1": ("figure_17_1", {"figure_17_1.py", "figure_17_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/flat_patch.npz", "data/flat_patch.json",
                                     "data/residuals.csv"}),
        "figure-17-2": ("figure_17_2", {"figure_17_2.py", "figure_17_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/cylinder.npz", "data/cylinder.json",
                                     "data/angular_curves.csv"}),
        "figure-18-1": ("figure_18_1", {"figure_18_1.py", "figure_18_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/circle.npz", "data/circle.json",
                                     "data/mesh_errors.csv", "data/basis_rotation.csv"}),
        "figure-18-2": ("figure_18_2", {"figure_18_2.py", "figure_18_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/groups.npz", "data/groups.json",
                                     "data/gap_sweep.csv", "data/coordinates.csv"}),
        "figure-19-1": ("figure_19_1", {"figure_19_1.py", "figure_19_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/identifiability.npz", "data/identifiability.json",
                                     "data/observations.csv", "data/densities.csv"}),
        "figure-19-2": ("figure_19_2", {"figure_19_2.py", "figure_19_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/sampling.npz", "data/sampling.json",
                                     "data/replicates.csv", "data/curves.csv"}),
        "figure-20-1": ("figure_20_1", {"figure_20_1.py", "figure_20_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/sphere.npz", "data/sphere.json",
                                     "data/replicates.csv", "data/bandwidths.csv"}),
        "figure-20-2": ("figure_20_2", {"figure_20_2.py", "figure_20_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/selection.npz", "data/selection.json",
                                     "data/reconstructions.csv", "data/candidates.csv"}),
        "figure-20-3": ("figure_20_3", {"figure_20_3.py", "figure_20_3.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/selection.npz", "data/selection.json",
                                     "data/quadrature.csv", "data/candidates.csv"}),
        "figure-21-1": ("figure_21_1", {"figure_21_1.py", "figure_21_1.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/circle.npz", "data/circle.json",
                                     "data/coordinates.csv", "data/scores.csv"}),
        "figure-21-2": ("figure_21_2", {"figure_21_2.py", "figure_21_2.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/metrics.npz", "data/metrics.json",
                                     "data/replicates.csv", "data/medians.csv"}),
        "figure-21-3": ("figure_21_3", {"figure_21_3.py", "figure_21_3.ipynb", "requirements.txt",
                                     "README.txt", "DATA_SOURCE.txt", "data/bridge.npz", "data/bridge.json",
                                     "data/coordinates.csv", "data/graph_summary.csv"}),
        "figure-22-1": ("figure_22_1", {
            "figure_22_1.py",
            "figure_22_1.ipynb",
            "requirements.txt",
            "README.txt",
            "DATA_SOURCE.txt",
            "data/spike.npz",
            "data/spike.json",
            "data/spike_runs.csv",
            "data/spectrum.csv",
        }),
        "figure-22-2": ("figure_22_2", {
            "figure_22_2.py",
            "figure_22_2.ipynb",
            "requirements.txt",
            "README.txt",
            "DATA_SOURCE.txt",
            "data/circle.npz",
            "data/circle.json",
            "data/circle_runs.csv",
            "data/coordinates.csv",
            "table_22_1.py",
            "table_22_1.ipynb",
            "data/table_22_1.csv",
            "data/population_runs.csv",
            "data/population.npz",
        }),
        "figure-23-1": ("figure_23_1", {
            "figure_23_1.py",
            "figure_23_1.ipynb",
            "requirements.txt",
            "README.txt",
            "DATA_SOURCE.txt",
            "data/circle.json",
            "data/circle.npz",
            "data/circle_runs.csv",
            "data/table_23_1.csv",
            "data/bootstrap.csv",
            "table_23_2.py",
            "table_23_2.ipynb",
            "data/table_23_2.csv",
            "data/population.npz",
            "data/population.json",
        }),
        "figure-24-1": ("figure_24_1", {
            "figure_24_1.py",
            "figure_24_1.ipynb",
            "README.txt",
            "DATA_SOURCE.txt",
            "requirements.txt",
            "data/experiment.json",
            "data/fit.npz",
            "data/coordinates.csv",
            "data/runs.csv",
            "data/table_24_1.csv",
            "data/history.csv",
            "data/retention.csv",
            "data/rescaling.csv",
        }),
        "figure-24-2": ("figure_24_2", {
            "figure_24_2.py",
            "figure_24_2.ipynb",
            "README.txt",
            "DATA_SOURCE.txt",
            "requirements.txt",
            "data/experiment.json",
            "data/fit.npz",
            "data/coordinates.csv",
            "data/runs.csv",
            "data/table_24_1.csv",
            "data/history.csv",
            "data/retention.csv",
        }),
        "figure-25-1": ("figure_25_1", {
            "figure_25_1.py",
            "figure_25_1.ipynb",
            "README.txt",
            "DATA_SOURCE.txt",
            "requirements.txt",
            "data/experiment.json",
            "data/fit.npz",
            "data/coordinates.csv",
            "data/runs.csv",
            "data/table_25_1.csv",
            "data/history.csv",
            "data/gap_counts.csv",
        }),
        "figure-25-2": ("figure_25_2", {
            "figure_25_2.py",
            "figure_25_2.ipynb",
            "README.txt",
            "DATA_SOURCE.txt",
            "requirements.txt",
            "data/experiment.json",
            "data/fit.npz",
            "data/coordinates.csv",
            "data/runs.csv",
            "data/table_25_1.csv",
            "data/history.csv",
            "data/gap_counts.csv",
        }),
    }
    for folder, (stem, expected) in examples.items():
        assert folder in page.ids
        notebook = json.loads((DOCS / "examples" / folder / (stem + ".ipynb")).read_text(encoding="utf-8"))
        assert len(notebook["cells"]) == 3
        assert all("C:\\" not in "".join(cell.get("source", [])) for cell in notebook["cells"])
        with zipfile.ZipFile(DOCS / "downloads" / (folder + ".zip")) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == expected
            for name in archive.namelist():
                assert archive.read(name) == (DOCS / "examples" / folder / name).read_bytes()
    for slug in examples:
        if slug == "figure-1-1":  # The first example predates the manifest format.
            continue
        manifest = json.loads((DOCS / "assets" / (slug + "-manifest.json")).read_text(encoding="utf-8"))
        for name, digest in manifest["files"].items():
            assert sha256((DOCS / name).read_bytes()).hexdigest() == digest, name
    assert not list((DOCS / "examples").rglob("matrix.mtx*")), "Do not bundle raw counts"
    assert not list(ROOT.rglob("*.tex"))
    assert not list(ROOT.rglob("*.pdf")), "Book PDFs must not be published"
    count = sum(len(item.links) for item in pages.values())
    print(f"PASS: {len(pages)} pages and {count} links/assets checked; one homepage illustration; all {len(examples)} example packages validated.")


if __name__ == "__main__":
    check()
