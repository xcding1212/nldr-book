"""Figure 10.1: exact-gradient t-SNE on an elongated Swiss roll.

Probability model: van der Maaten and Hinton (2008), JMLR 9, 2579-2605.
Each fit uses the same PCA start and adaptive-gain optimizer as Chapter 10.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import xlogy
from threadpoolctl import threadpool_limits

NAVY, INK = "#17365D", "#2F475E"
WIDTH, HEIGHT = 334, 354
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
PERPLEXITIES = (10, 30, 100)
OPTIMIZER = {
    "max_iter": 1500, "learning_rate": 50.0, "exaggeration": 12.0,
    "exaggeration_iter": 250,
}


def make_swiss_roll_grid(
    n_turn_coordinates: int = 42,
    n_heights: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a regular Swiss-roll grid and its intrinsic coordinates."""
    lower_turn, upper_turn = 1.6 * np.pi, 5.8 * np.pi
    dense_turns = np.linspace(lower_turn, upper_turn, 10_000)
    # Sample uniformly along the rolled direction, not uniformly in angle.
    arc_lengths = 0.5 * (
        dense_turns * np.sqrt(1.0 + dense_turns**2) + np.arcsinh(dense_turns)
    )
    turns = np.interp(
        np.linspace(arc_lengths[0], arc_lengths[-1], n_turn_coordinates),
        arc_lengths,
        dense_turns,
    )
    # Nine equally spaced height levels include h = 0.
    heights = np.linspace(-7.2, 7.2, n_heights)
    turn_grid, height_grid = np.meshgrid(turns, heights, indexing="ij")

    points = np.column_stack(
        (
            turn_grid.ravel() * np.cos(turn_grid.ravel()),
            height_grid.ravel(),
            turn_grid.ravel() * np.sin(turn_grid.ravel()),
        )
    )
    intrinsic = np.column_stack((turn_grid.ravel(), height_grid.ravel()))
    return points, intrinsic, turns, heights, turn_grid


def swiss_sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, parameters, _, _, _ = make_swiss_roll_grid()
    t, h = parameters.T
    s = 0.5 * (t * np.sqrt(1 + t*t) + np.arcsinh(t))
    return points, np.column_stack((s, h)), t


def neighborhood_retention(reference: np.ndarray, coordinates: np.ndarray, m: int = 10) -> float:
    """Uniform average overlap with true intrinsic m-NN sets, not a fit criterion."""
    if len(reference) != len(coordinates) or not 1 <= m < len(reference):
        raise ValueError("Matched observations and 1 <= m < n are required.")
    sets = []
    for sample in (reference, coordinates):
        distances = squareform(pdist(sample))
        np.fill_diagonal(distances, np.inf)
        sets.append(np.argsort(distances, axis=1, kind="stable")[:, :m])
    return float(np.mean([len(np.intersect1d(a, b)) / m for a, b in zip(*sets)]))


def joint_probabilities(points: np.ndarray, perplexity: float, tolerance: float = 1e-9) -> dict:
    """Entropy-match dense Gaussian rows, then symmetrize over ordered pairs."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Use finite n by p observations with n >= 3.")
    n = len(points)
    if not np.isfinite(perplexity) or not 1 < perplexity <= n - 1:
        raise ValueError("Perplexity must satisfy 1 < perplexity <= n-1.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Entropy tolerance must be positive.")
    squared = squareform(pdist(points, metric="sqeuclidean"))
    conditional = np.zeros((n, n))
    sigmas, entropies = np.empty(n), np.empty(n)
    target = np.log(perplexity)
    for i in range(n):
        mask = np.arange(n) != i
        row = squared[i, mask]
        shifted = row - row.min()
        if perplexity == n - 1:
            probabilities = np.full(n - 1, 1 / (n - 1))
            sigmas[i], entropies[i] = np.inf, target
            conditional[i, mask] = probabilities
            continue
        ties = np.count_nonzero(shifted == 0)
        if perplexity <= ties:
            raise ValueError(f"Row {i}: requested perplexity is not above its {ties} nearest-distance ties.")
        scale = float(np.median(shifted[shifted > 0]))
        scaled = shifted / scale
        beta, lower, upper = 1.0, 0.0, np.inf
        for _ in range(200):
            weights = np.exp(-beta * scaled)
            probabilities = weights / weights.sum()
            entropy = float(-xlogy(probabilities, probabilities).sum())
            if abs(entropy - target) <= tolerance:
                break
            if entropy > target:
                lower = beta
                beta = beta * 2 if np.isinf(upper) else (beta + upper) / 2
            else:
                upper = beta
                beta = (lower + beta) / 2
        else:
            raise ArithmeticError(f"Entropy search failed in row {i}; inspect distance ties and scale.")
        conditional[i, mask] = probabilities
        sigmas[i] = np.sqrt(scale / (2 * beta))
        entropies[i] = entropy
    joint = (conditional + conditional.T) / (2 * n)
    return {
        "P": joint, "conditional": conditional, "sigmas": sigmas,
        "perplexities": np.exp(entropies),
        "max_entropy_error": float(np.max(np.abs(entropies - target))),
    }


def validate_joint(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or len(p) < 3:
        raise ValueError("Joint probabilities must be an n by n matrix, n >= 3.")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Joint probabilities must be finite and nonnegative.")
    if np.any(np.diag(p) != 0) or not np.allclose(p, p.T, atol=1e-14, rtol=0):
        raise ValueError("Use symmetric joint probabilities with a zero diagonal.")
    if not np.isclose(p.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Joint probabilities must sum to one over ordered pairs.")
    return p


def _objective_gradient(y: np.ndarray, p: np.ndarray, exaggeration: float = 1.0,
                        compute_value: bool = True) -> tuple:
    squared = squareform(pdist(y, metric="sqeuclidean"))
    weights = 1 / (1 + squared)
    np.fill_diagonal(weights, 0)
    normalizer = weights.sum()
    q = weights / normalizer
    potential = np.nan
    if compute_value:
        positive = p > 0
        # alpha*P is not renormalized into a probability distribution.
        potential = exaggeration * np.sum(
            p[positive] * (np.log(p[positive]) - np.log(weights[positive]))
        ) + np.log(normalizer)
    coefficients = (exaggeration * p - q) * weights
    gradient = 4 * (coefficients.sum(axis=1)[:, None] * y - coefficients @ y)
    return float(potential), gradient, q


def objective_gradient(y: np.ndarray, probabilities: np.ndarray, exaggeration: float = 1.0) -> tuple:
    """Return KL (alpha=1), or its phase potential, gradient, and normalized Q."""
    p = validate_joint(probabilities)
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape != (len(p), 2) or not np.isfinite(y).all():
        raise ValueError("Use finite n by 2 coordinates.")
    if not np.isfinite(exaggeration) or exaggeration <= 0:
        raise ValueError("Exaggeration must be strictly positive.")
    return _objective_gradient(y, p, exaggeration)


def initialization(points: np.ndarray, method: str = "pca", seed: int = 0) -> np.ndarray:
    """Small PCA scores or seeded random coordinates; no post-fit whitening."""
    x = np.asarray(points, dtype=float)
    if method == "pca":
        centered = x - x.mean(axis=0)
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        if len(s) < 2 or s[0] <= 0:
            raise ValueError("PCA initialization needs at least two features and nonconstant data.")
        signs = np.sign(vt[np.arange(2), np.argmax(np.abs(vt[:2]), axis=1)])
        y = u[:, :2] * s[:2] * signs
        y *= 1e-4 / np.std(y[:, 0])
    elif method == "random":
        y = np.random.default_rng(seed).normal(0, 1e-4, (len(x), 2))
    else:
        raise ValueError("Initialization must be pca or random.")
    return y - y.mean(axis=0)


def optimize_tsne(
    probabilities: np.ndarray, initial: np.ndarray, *, max_iter: int = 1500,
    learning_rate: float = 50, exaggeration: float = 12, exaggeration_iter: int = 250,
) -> dict:
    """Dense, fixed-budget optimizer with momentum and per-coordinate gains."""
    p = validate_joint(probabilities)
    y = np.array(initial, dtype=float, copy=True)
    if y.shape != (len(p), 2) or not np.isfinite(y).all():
        raise ValueError("Initial coordinates must be finite n by 2.")
    if not isinstance(max_iter, (int, np.integer)) or not max_iter > exaggeration_iter >= 0:
        raise ValueError("Require an integer budget exceeding the exaggeration period.")
    if not isinstance(exaggeration_iter, (int, np.integer)):
        raise ValueError("Exaggeration period must be an integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(exaggeration) or exaggeration < 1:
        raise ValueError("Use a positive learning rate and exaggeration >= 1.")
    y -= y.mean(axis=0)
    velocity, gains = np.zeros_like(y), np.ones_like(y)
    history = []
    with threadpool_limits(limits=1):
        initial_kl = _objective_gradient(y, p)[0]
        for step in range(max_iter):
            early = step < exaggeration_iter
            alpha, momentum = (exaggeration, 0.5) if early else (1.0, 0.8)
            if step == exaggeration_iter:
                velocity.fill(0)
                gains.fill(1)
            _, gradient, _ = _objective_gradient(y, p, alpha, compute_value=False)
            increasing = velocity * gradient < 0
            gains = np.where(increasing, gains + 0.2, gains * 0.8)
            np.maximum(gains, 0.01, out=gains)
            velocity = momentum * velocity - learning_rate * gains * gradient
            velocity -= velocity.mean(axis=0)
            y += velocity
            y -= y.mean(axis=0)
            if not np.isfinite(y).all():
                raise ArithmeticError("Nonfinite optimizer coordinates; reconsider the step size.")
            if (step + 1) % 50 == 0 or step + 1 == max_iter:
                kl, ordinary_gradient, _ = _objective_gradient(y, p)
                history.append({
                    "step": step + 1, "exaggeration": alpha, "kl": kl,
                    "ordinary_gradient_norm": float(np.linalg.norm(ordinary_gradient)),
                })
        kl, gradient, _ = _objective_gradient(y, p)
    return {
        "coordinates": y, "history": history,
        "metrics": {
            "n": len(p), "perplexity": None, "initial_kl": initial_kl,
            "final_kl": kl, "terminal_gradient_norm": float(np.linalg.norm(gradient)),
            "completed_steps": max_iter, "learning_rate": learning_rate,
            "exaggeration": exaggeration, "exaggeration_steps": exaggeration_iter,
            "centroid_norm": float(np.linalg.norm(y.mean(axis=0))),
        },
    }


def fit_example(points, reference, affinity, perplexity, method="pca", seed=0):
    fitted = optimize_tsne(affinity["P"], initialization(points, method, seed), **OPTIMIZER)
    fitted["metrics"].update({
        "perplexity": perplexity, "initialization": method, "seed": seed if method == "random" else None,
        "entropy_error": affinity["max_entropy_error"],
        "bandwidth_min": float(affinity["sigmas"].min()),
        "bandwidth_max": float(affinity["sigmas"].max()),
        "input_retention": {str(m): neighborhood_retention(points, fitted["coordinates"], m) for m in (5, 10, 15)},
        "intrinsic_retention": {str(m): neighborhood_retention(reference, fitted["coordinates"], m) for m in (5, 10, 15)},
    })
    return fitted


def make_data():
    points, intrinsic, t = swiss_sample()
    fits = [fit_example(points, intrinsic, joint_probabilities(points, p), p)
            for p in PERPLEXITIES]
    metrics = [fit["metrics"] for fit in fits]
    return {
        "points": points, "intrinsic": intrinsic, "t": t,
        "perplexities": np.array(PERPLEXITIES),
        "initial": initialization(points, method="pca"),
        "embeddings": np.stack([fit["coordinates"] for fit in fits]),
        "r10_z": np.array([m["intrinsic_retention"]["10"] for m in metrics]),
        "r10_x": np.array([m["input_retention"]["10"] for m in metrics]),
        "kl": np.array([m["final_kl"] for m in metrics]),
        "gradient_norm": np.array([m["terminal_gradient_norm"] for m in metrics]),
    }


def project_roll(points, tilt=19, direction=35, rotation=12):
    """Orthographic camera slightly off the roll axis; no change to t-SNE inputs."""
    tilt, direction, rotation = np.radians([tilt, direction, rotation])
    x, h, z = points.T
    u = np.cos(rotation) * x - np.sin(rotation) * z
    v = np.sin(rotation) * x + np.cos(rotation) * z
    along = np.cos(direction) * u + np.sin(direction) * v
    across = -np.sin(direction) * u + np.cos(direction) * v
    depth = np.cos(tilt) * h - np.sin(tilt) * along
    along = np.cos(tilt) * along + np.sin(tilt) * h
    xy = np.column_stack((np.cos(direction) * along - np.sin(direction) * across,
                          np.sin(direction) * along + np.cos(direction) * across))
    return xy, np.argsort(depth)


def draw_roll(ax, points, t, colors):
    """A light guide follows the known generating surface, not graph edges."""
    xy, order = project_roll(points)
    turns = np.linspace(t.min(), t.max(), 320)
    rims = []
    for h in (points[:, 1].min(), points[:, 1].max()):
        edge = np.column_stack((turns * np.cos(turns), np.full_like(turns, h),
                                turns * np.sin(turns)))
        rims.append(project_roll(edge)[0])
    lower, upper = rims
    patches = np.stack((lower[:-1], lower[1:], upper[1:], upper[:-1]), axis=1)
    shade = plt.get_cmap("viridis")(np.linspace(0, 1, len(patches)))[:, :3]
    ax.add_collection(PolyCollection(patches, facecolor=0.88 + 0.12 * shade,
                                     edgecolor="face", linewidths=0.15, antialiased=False, zorder=0))
    for line, alpha in zip(rims, (0.39, 0.80)):
        ax.plot(*line.T, color="#7097A5", lw=0.60, alpha=alpha, zorder=1)
    ax.scatter(*xy[order].T, c=colors[order], s=2.25**2, linewidths=0, zorder=2)
    ax.margins(0.025)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw(data):
    """Equal units within each view. Independent t-SNE windows, no post-fit scaling."""
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    t = data["t"]
    colors = plt.get_cmap("viridis")(plt.Normalize(t.min(), t.max())(t))
    side = 131
    for i in range(4):
        row, col = divmod(i, 2)
        x, y = (35 if col == 0 else 198), (203 if row == 0 else 27)
        title_y = (y + side + 10) / HEIGHT
        if i == 0:
            ax = fig.add_axes([12 / WIDTH, y / HEIGHT, 149 / WIDTH, side / HEIGHT])
            fig.text(86.5 / WIDTH, title_y, "Observed Swiss roll", ha="center",
                     va="center", color=NAVY, weight="bold", fontsize=9.3)
            draw_roll(ax, data["points"], t, colors)
            continue

        ax = fig.add_axes([x / WIDTH, y / HEIGHT, side / WIDTH, side / HEIGHT])
        p, score = data["perplexities"][i-1], data["r10_z"][i-1]
        fig.text(x / WIDTH, title_y, rf"$\mathcal{{P}} = \mathbf{{{p}}}$",
                 color=NAVY, va="center", fontsize=10.2)
        fig.text((x + side) / WIDTH, title_y, rf"$R_{{10}}(Z) = \mathbf{{{score:.3f}}}$",
                 color=INK, ha="right", va="center", fontsize=8.75)
        xy = data["embeddings"][i-1]
        ax.scatter(*xy.T, c=colors, s=2.45**2, edgecolors="none", linewidths=0)
        radius = 0.55 * np.ptp(xy, axis=0).max()
        cx, cy = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
        tick = {10: 60, 30: 30, 100: 5}[int(p)]
        ax.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius),
               xticks=[-tick, 0, tick], yticks=[-tick, 0, tick], aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7C909F", linewidth=0.65)
        ax.tick_params(colors=INK, length=2, width=0.65, pad=2.1, labelsize=7.9)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.set_xlabel("t-SNE 1", weight="bold", fontsize=8.5, color=INK, labelpad=2)
        ax.set_ylabel("t-SNE 2", weight="bold", fontsize=8.5, color=INK, labelpad=2)
    return fig


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "swiss_roll_tsne.npz"


def inputs(recompute=False):
    if recompute or not REFERENCE.exists():
        return make_data()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def report(data):
    summary = {key: data[key].tolist() for key in
               ("perplexities", "r10_z", "r10_x", "kl", "gradient_norm")}
    summary.update(figure="10.1", n=len(data["points"]), initialization="pca", optimizer=OPTIMIZER)
    summary["array_shapes"] = {key: list(value.shape) for key, value in data.items()}
    return summary


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    out = Path(output_dir)
    if (out / "data").resolve() == REFERENCE.parent:
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    data = inputs(recompute)
    pdf = out / "tsne_swiss_embeddings.pdf"
    with plt.rc_context(STYLE):
        fig = draw(data)
        try:
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
            fig.savefig(pdf.with_suffix(".png"), dpi=320)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/swiss_roll_tsne.npz", **data)
    (out / "data/swiss_roll_tsne.json").write_text(
        json.dumps(report(data), indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true",
                        help="Regenerate the Swiss roll and refit t-SNE at all three perplexities.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
