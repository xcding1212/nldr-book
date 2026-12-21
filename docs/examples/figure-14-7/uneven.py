"""Two supplementary comparisons for Figure 14.7: uneven Swiss-roll sampling."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swiss_methods import METHODS, fit, overlap, simulate_roll, save

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "uneven.npz"
WIDTH, HEIGHT = 334, 234
NAVY, INK = "#17365D", "#2F475E"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
PANELS = (
    (
        ("truth", "Intrinsic reference"), ("PCA", "PCA"), ("CMDS", "Classical MDS"),
        ("Isomap", "Isomap"), ("LLE", "LLE"), ("LE", "Laplacian eigenmaps"),
    ),
    (
        ("truth", "Intrinsic reference"), ("t-SNE", "t-SNE"), ("UMAP", "UMAP"),
        ("DM", "Diffusion maps"), ("LTSA", "LTSA"), ("HLLE", "Hessian LLE"),
    ),
)


def axes_at(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])


def draw(data, panels):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
    norm = plt.Normalize(data["t"].min(), data["t"].max())
    axes, labels = {}, []
    for j, (key, title) in enumerate(panels):
        row, col = divmod(j, 3)
        cx = 56 + 111 * col
        base = 136 - row * 100
        labels.append(fig.text(cx / WIDTH, (base + 89) / HEIGHT, title,
                               ha="center", va="center", color=NAVY, weight="bold", size=8.55))
        ax = axes[key] = axes_at(fig, cx - 52, base, 104, 79)
        y = data[key]
        ax.scatter(*y.T, c=data["t"], norm=norm, cmap="viridis", s=3.55,
                   alpha=0.86, linewidths=0, edgecolors="none")
        ax.set_aspect("equal", adjustable="box")
        ax.margins(0.04)
        ax.set_axis_off()

    cax = axes_at(fig, 73, 24, 188, 5.2)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax,
                       orientation="horizontal", ticks=np.arange(5, 11))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7.3, length=2, width=0.65, pad=1.1, colors=INK)
    plt.setp(bar.ax.get_xticklabels(), weight="bold")
    bar.set_label(r"Roll parameter $t$", weight="bold", fontsize=8, color=INK, labelpad=1.3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in labels:
        assert label.get_window_extent(renderer).width * 72 / fig.dpi < 108, label.get_text()
    for ax in axes.values():
        sx, sy = np.diag(ax.transData.get_matrix())[:2]
        assert np.isclose(sx, sy)
    return fig


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    sample = simulate_roll(density="uneven")
    if recompute:
        data = {**sample, **fit(sample["x"])}
    else:
        with np.load(REFERENCE, allow_pickle=False) as saved:
            data = dict(saved)
        for key in sample:
            np.testing.assert_allclose(sample[key], data[key], atol=1e-10)
    scores = overlap(data)
    for method in METHODS:
        print(f"{method:8s} Q10 = {scores[method]:.4f}")
    outputs = []
    with plt.rc_context(STYLE):
        for i, panels in enumerate(PANELS, 1):
            fig = draw(data, panels)
            try:
                outputs.append(save(fig, output_dir, f"comparison_uneven_embeddings_{i}", cmyk))
            finally:
                plt.close(fig)
    if recompute:
        np.savez_compressed(Path(output_dir) / "uneven_refit.npz", **data)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true", help="Regenerate and refit one sample.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute)
