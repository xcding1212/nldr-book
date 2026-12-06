"""Reproduce Figure 2.3: latent geometry, noise, and t-SNE controls."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
INPUT_CACHE = HERE / "data/simulation_inputs.npz"
DATA_DIR = HERE / "outputs/data"
NAVY = "#17365D"
RUST = "#B34A3C"
MUTED = "#5F6B73"
K = 4
DISPLAY_LINKS = 60


def make_noisy_trajectory(
    n_samples: int = 420, ambient_dimension: int = 80, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a continuous latent curve observed with substantial noise."""
    rng = np.random.default_rng(seed)
    latent_position = np.linspace(0, 1, n_samples)

    # A smooth, connected curve is the scientific truth in this illustration.
    latent_curve = np.column_stack(
        (
            2.4 * (latent_position - 0.5),
            0.52 * np.sin(2.0 * np.pi * latent_position),
        )
    )
    # Embed the two latent coordinates isometrically in the ambient space.
    # This prevents the signal strength from increasing with dimension.
    mixing = np.linalg.qr(rng.normal(size=(ambient_dimension, 2)))[0].T
    signal = latent_curve @ mixing

    # Isotropic noise across many coordinates overwhelms local distances.
    noisy_observations = signal + 0.35 * rng.normal(
        size=(n_samples, ambient_dimension)
    )
    return latent_position, latent_curve, noisy_observations


def neighbor_indices(data, k=K):
    """X=None already excludes self; retain the first k nonself neighbors."""
    if not 0 < k < len(data):
        raise ValueError("k must be positive and smaller than the sample size.")
    indices = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(data).kneighbors(
        return_distance=False)
    assert not np.any(indices == np.arange(len(data))[:, None])
    return indices


def undirected_pairs(indices):
    return {tuple(sorted((source, int(target))))
            for source, targets in enumerate(indices) for target in targets}


def neighbor_pairs(data, n_neighbors=K):
    """Return the union-symmetrized correct nonself k-nearest-neighbor graph."""
    return undirected_pairs(neighbor_indices(data, k=n_neighbors))


def compute_inputs():
    """Regenerate the approved model, corrected graphs, and both t-SNE fits."""
    position, curve, observations = make_noisy_trajectory()
    rng = np.random.default_rng(2026)
    mixing = np.linalg.qr(rng.normal(size=(80, 2)))[0].T
    clean = curve @ mixing
    noise = rng.normal(size=(420, 80))
    np.testing.assert_array_equal(observations, clean + .35 * noise)
    np.testing.assert_allclose(mixing @ mixing.T, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(clean @ clean.T, curve @ curve.T, atol=1e-12)
    latent_neighbors = neighbor_indices(curve)
    clean_neighbors = neighbor_indices(clean)
    observed_neighbors = neighbor_indices(observations)
    latent_edges = undirected_pairs(latent_neighbors)
    observed_edges = undirected_pairs(observed_neighbors)
    mismatches = np.array(sorted(observed_edges - latent_edges), dtype=np.int64)
    link_rng = np.random.default_rng(2027)
    selected = np.sort(link_rng.choice(len(mismatches), min(DISPLAY_LINKS, len(mismatches)), replace=False))
    settings = dict(n_components=2, perplexity=30, learning_rate="auto", init="pca",
                    max_iter=1200, random_state=2026)
    clean_embedding = TSNE(**settings).fit_transform(clean)
    noisy_embedding = TSNE(**settings).fit_transform(observations)
    data = {
        "position": position, "latent_curve": curve, "clean_observations": clean,
        "noisy_observations": observations,
        "noisy_projection": PCA(n_components=2, random_state=2026).fit_transform(observations),
        "clean_embedding": clean_embedding, "noisy_embedding": noisy_embedding,
        "latent_neighbors": latent_neighbors, "clean_neighbors": clean_neighbors,
        "observed_neighbors": observed_neighbors,
        "latent_edges": np.array(sorted(latent_edges), dtype=np.int64),
        "observed_edges": np.array(sorted(observed_edges), dtype=np.int64),
        "mismatched_edges": mismatches, "displayed_edges": mismatches[selected],
    }
    return data


def inputs(*, recompute=False):
    """Use archived reviewed fits unless full regeneration is requested."""
    if INPUT_CACHE.is_file() and not recompute:
        with np.load(INPUT_CACHE, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
    else:
        data = compute_inputs()
    shapes = {
        "position": (420,), "latent_curve": (420, 2),
        "clean_observations": (420, 80), "noisy_observations": (420, 80),
        "noisy_projection": (420, 2), "clean_embedding": (420, 2),
        "noisy_embedding": (420, 2),
    }
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.all(np.isfinite(data[name])):
            raise ValueError(f"Inconsistent archived {name}.")
    for name in ("latent_neighbors", "clean_neighbors", "observed_neighbors"):
        indices = data[name]
        if (indices.shape != (420, K) or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= 420)
                or np.any(indices == np.arange(420)[:, None])):
            raise ValueError(f"Inconsistent nonself neighbor indices: {name}.")
    latent = set(map(tuple, data["latent_edges"]))
    observed = set(map(tuple, data["observed_edges"]))
    mismatches = set(map(tuple, data["mismatched_edges"]))
    displayed = set(map(tuple, data["displayed_edges"]))
    if (latent != undirected_pairs(data["latent_neighbors"])
            or observed != undirected_pairs(data["observed_neighbors"])
            or mismatches != observed - latent or not displayed <= mismatches
            or len(displayed) != len(data["displayed_edges"]) or len(displayed) > DISPLAY_LINKS):
        raise ValueError("Archived mismatch edges are inconsistent.")
    return data


def plot(data):
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 6.7), constrained_layout=True)
    normalization = Normalize(vmin=0, vmax=1)
    common = dict(c=data["position"], cmap="viridis", norm=normalization, s=14,
                  linewidths=0, zorder=3)
    latent, observed, clean, noisy = axes.flat
    latent.plot(data["latent_curve"][:, 0], data["latent_curve"][:, 1],
                color="#CDD5DA", linewidth=1, zorder=1)
    latent.scatter(*data["latent_curve"].T, **common)
    projection = data["noisy_projection"]
    for first, second in data["displayed_edges"]:
        observed.plot(projection[[first, second], 0], projection[[first, second], 1],
                      color=RUST, linewidth=.7, alpha=.5, zorder=1)
    observed.scatter(*projection.T, **common)
    observed.legend(handles=[Line2D([], [], color=RUST, linewidth=1.2,
                                   label="Mismatch links (subset)")],
                    loc="upper left", frameon=False, fontsize=9)
    clean.scatter(*data["clean_embedding"].T, **common)
    scatter = noisy.scatter(*data["noisy_embedding"].T, **common)
    titles = ["(a) Latent trajectory", "(b) Noisy observations (PCA view)",
              "(c) t-SNE without noise", "(d) t-SNE with noise"]
    labels = [("Latent coordinate 1", "Latent coordinate 2"), ("PC 1", "PC 2"),
              ("t-SNE 1", "t-SNE 2"), ("t-SNE 1", "t-SNE 2")]
    for axis, title, (xlabel, ylabel) in zip(axes.flat, titles, labels):
        axis.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=10)
        axis.set_xlabel(xlabel, fontsize=11, fontweight="bold")
        axis.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9.5, colors=MUTED)
        for coordinate in (axis.xaxis, axis.yaxis):
            for label in coordinate.get_ticklabels():
                label.set_fontweight("bold")
    colorbar = figure.colorbar(scatter, ax=list(axes.flat), shrink=.87, pad=.025, aspect=32)
    colorbar.set_label(r"Latent position $t$", fontsize=11, fontweight="bold", color=MUTED)
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.ax.tick_params(labelsize=9.5, colors=MUTED)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    return figure


def save_figure(figure, directory, *, cmyk=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "curse_noise_neighborhood_artifact.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        if cmyk:
            ghostscript = os.environ.get("GHOSTSCRIPT_BIN") or next(
                (path for name in ("gswin64c", "gswin32c", "gs", "mgs")
                 if (path := shutil.which(name))), None
            )
            if ghostscript is None:
                raise RuntimeError("CMYK export requires Ghostscript on PATH or GHOSTSCRIPT_BIN; use --rgb for screen export.")
            with tempfile.TemporaryDirectory(prefix=".figure23-", dir=directory) as temporary:
                rgb = Path(temporary) / "source.pdf"
                converted = Path(temporary) / "cmyk.pdf"
                figure.savefig(rgb, bbox_inches="tight")
                subprocess.run([
                    ghostscript, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
                    "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
                    "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                    "-dAutoRotatePages=/None", f"-sOutputFile={converted}", str(rgb),
                ], check=True, capture_output=True, text=True)
                shutil.copyfile(converted, output)
        else:
            figure.savefig(output, bbox_inches="tight")
        figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    return output


def main(output_dir=None, *, data_dir=None, cmyk=True, recompute=False):
    data = inputs(recompute=recompute)
    figure = plot(data)
    try:
        output = save_figure(figure, FIGURE_DIR if output_dir is None else output_dir, cmyk=cmyk)
    finally:
        plt.close(figure)
    if PUBLISHER_DIR is not None and output.parent.resolve() == (PUBLISHER_DIR / "figures").resolve():
        shutil.copyfile(output.with_suffix(".png"), output.with_name("curse_noise_neighborhood_artifact-preview.png"))
    directory = DATA_DIR if data_dir is None else Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "simulation_inputs.npz", **data)
    overlap = lambda neighbors: float(np.mean([
        len(set(a) & set(b)) / K for a, b in zip(data["latent_neighbors"], neighbors)]))
    report = {
        "figure": "2.3", "n_samples": 420, "ambient_dimension": 80,
        "noise_sigma": .35, "seed": 2026, "n_neighbors": K, "display_link_seed": 2027,
        "knn_self_exclusion_corrected": True,
        "n_observed_undirected_edges": len(data["observed_edges"]),
        "n_mismatched_edges": len(data["mismatched_edges"]),
        "n_displayed_edges": len(data["displayed_edges"]),
        "clean_directed_neighbor_retention": overlap(data["clean_neighbors"]),
        "noisy_directed_neighbor_retention": overlap(data["observed_neighbors"]),
        "mismatch_definition": "Observed undirected 4-NN edges absent from the latent 4-NN graph; not necessarily nonlocal in latent position.",
        "tsne_settings": {"perplexity": 30, "learning_rate": "auto", "init": "pca", "max_iter": 1200, "random_state": 2026},
        "interpretation": "Both t-SNE fits use full 80D observations. PCA and displayed red links are illustrative only, not explicit t-SNE inputs. Coordinate scales are independent; some global color ordering can survive noise.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (directory / "simulation_inputs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--recompute", action="store_true", help="Regenerate the simulation and refit both t-SNE embeddings.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, data_dir=args.data_dir, cmyk=args.cmyk, recompute=args.recompute)
