"""Figure 14.7: sampling variability and sensitivity of intrinsic neighbor overlap."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from swiss_methods import METHODS, SEED, fit, overlap, save, simulate_roll

HERE = Path(__file__).resolve().parent
REPS = 20
NOISE = (0., .25, .5, 1., 2.)
SIZE = (300, 450, 600, 750, 900)
DIM = (3, 10, 20, 50, 100)
SETTINGS = dict(uneven=(600,3,0.,"uneven"), baseline=(600,3,0.,"uniform"),
                noisy=(600,3,.25,"uniform"), p20=(600,20,.25,"uniform"),
                p50=(600,50,.25,"uniform"), n900=(900,20,.25,"uniform"),
                n300=(300,3,0.,"uniform"), noise50=(600,3,.50,"uniform"),
                noise100=(600,3,1.,"uniform"), noise200=(600,3,2.,"uniform"),
                p10=(600,10,.25,"uniform"), p100=(600,100,.25,"uniform"),
                n300p20=(300,20,.25,"uniform"), n450p20=(450,20,.25,"uniform"),
                n750p20=(750,20,.25,"uniform"))
GRIDS = dict(noise=("baseline","noisy","noise50","noise100","noise200"),
             size=("n300p20","n450p20","p20","n750p20","n900"),
             dimension=("noisy","p10","p20","p50","p100"))

NAVY, INK, GRID = "#17365D", "#30485C", "#D9E2E8"
COLORS = ("#173F74", "#008780", "#C35B15")
MARKERS = ("o", "s", "^")
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
         "font.size": 8.0, "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "axes.labelweight": "bold",
         "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlesize": 9}
NAMES = {"CMDS":"Classical MDS", "LE":"Laplacian eigenmaps", "DM":"Diffusion maps",
         "HLLE":"Hessian LLE", "truth":"Intrinsic reference"}


def refit(path):
    """Write one row per sample. Seeds are paired across conditions, not methods."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream)
        rows.writerow(["tag","n","p","tau","density","seed","q","fit_seed",*METHODS])
        for tag, (n, p, tau, law) in SETTINGS.items():
            for seed in range(SEED, SEED + REPS):
                sample = simulate_roll(n, seed, tau, p, law)
                scores = overlap({**sample, **fit(sample["x"])})
                rows.writerow([tag,n,p,tau,law,seed,24,0,*(scores[m] for m in METHODS)])
            stream.flush()
            print(f"{tag}: {REPS} samples complete", flush=True)


def read_results(path=HERE / "data" / "scores.csv"):
    runs = {tag: {} for tag in SETTINGS}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            tag, seed = row["tag"], int(row["seed"])
            condition = int(row["n"]), int(row["p"]), float(row["tau"]), row["density"]
            if condition != SETTINGS[tag] or int(row["q"]) != 24 or int(row["fit_seed"]) != 0:
                raise ValueError(f"Unexpected settings for {tag}")
            if seed in runs[tag] or seed not in range(SEED, SEED + REPS):
                raise ValueError(f"Duplicate or unexpected seed {seed} for {tag}")
            values = np.array([float(row[m]) for m in METHODS])
            if not ((0 <= values) & (values <= 1)).all():
                raise ValueError(f"Invalid overlap at {tag}, seed={seed}")
            runs[tag][seed] = values
    scores = {}
    for tag, rows in runs.items():
        if len(rows) != REPS:
            raise ValueError(f"Missing replicates for {tag}")
        scores[tag] = dict(zip(METHODS, np.stack([rows[s] for s in sorted(rows)]).T))
        if not np.array_equal(scores[tag]["PCA"], scores[tag]["CMDS"]):
            raise ValueError("PCA and CMDS scores differ; do not combine them on one curve.")
    return scores


def summary(scores, path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream)
        rows.writerow(["condition","n","p","tau","sampling","method","mean_Q10","sd_Q10","runs"])
        for tag, values in scores.items():
            for method, v in values.items():
                rows.writerow([tag,*SETTINGS[tag],method,v.mean(),v.std(ddof=1),len(v)])


GROUPS = (("PCA", "Isomap", "LLE"), ("LE", "DM", "HLLE"), ("t-SNE", "UMAP", "LTSA"))
LABELS = {**NAMES, "PCA":"PCA / classical MDS"}
META = {
    "noise": (NOISE, r"Noise SD $\tau$", [0, .5, 1, 2], ["0", "0.5", "1", "2"]),
    "size": (SIZE, r"Sample size $n$", [300, 600, 900], ["300", "600", "900"]),
    "dimension": (DIM, r"Dimension $p$", [3, 10, 20, 50, 100], ["3","10","20","50","100"]),
}


def trace(ax, x, values, color, marker):
    mean = values.mean(axis=1)
    sd = values.std(axis=1, ddof=1)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.16, lw=0)
    ax.plot(x, mean, color=color, marker=marker, ms=3.6, lw=1.18,
            markeredgecolor="white", markeredgewidth=.4, zorder=4)


def scale(ax, variable, left, bottom):
    x, label, ticks, labels = META[variable]
    if variable == "dimension":
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        # Keep error bars from changing the log range after the points are drawn.
        pad = (max(x) / min(x)) ** .077
        ax.set_xlim(min(x) / pad, max(x) * pad)
    ax.set_xticks(ticks, labels)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "", "0.5", "", "1"])
    ax.margins(x=.077)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.48)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#8B9CAC")
    ax.spines[["left","bottom"]].set_linewidth(.6)
    ax.tick_params(length=2.1, pad=2, width=.65, labelsize=7.2, labelleft=left,
                   labelbottom=bottom)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), weight="bold")
    if bottom:
        ax.set_xlabel(label, labelpad=3, size=8.2, color=NAVY)


def profiles(scores):
    width, height = 334, 328
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    for i, methods in enumerate(GROUPS):
        y = 221 - i*95
        for j, variable in enumerate(META):
            ax = fig.add_axes([(30+102*j)/width, y/height, 92/width, 69/height])
            for k, method in enumerate(methods):
                vals = np.array([scores[tag][method] for tag in GRIDS[variable]])
                trace(ax, META[variable][0], vals, COLORS[k], MARKERS[k])
            scale(ax, variable, j == 0, i == 2)
        handles = [Line2D([0],[0], color=c, lw=1.3, marker=m, markersize=4.2)
                   for c,m in zip(COLORS, MARKERS)]
        fig.legend(handles, [LABELS.get(m, m) for m in methods],
                   loc="center", bbox_to_anchor=(.535, (y+80)/height),
                   ncol=3, columnspacing=1.8, frameon=False, handletextpad=.5,
                   handlelength=1.6, prop={"weight":"bold","size":7.8})
    fig.text(6/width,.5,r"Ten-neighbor overlap $Q_{10}$", rotation=90, ha="center",
             va="center", size=8.5, color=NAVY, weight="bold")
    fixed = (r"$n=600,\ p=3$", r"$p=20,\ \tau=0.25$", r"$n=600,\ \tau=0.25$")
    for col, note in enumerate(fixed):
        fig.text((76+col*102)/width, 319/height, note, size=7.9, ha="center",
                 va="center", color=NAVY)
    fig.canvas.draw()
    for leg in fig.legends:
        bounds = leg.get_window_extent().transformed(fig.transFigure.inverted())
        assert 0 < bounds.x0 < bounds.x1 < 1
        assert not any(bounds.overlaps(ax.get_position()) for ax in fig.axes)
    return fig


def detailed(scores, variable):
    width, height = 334, 302
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    for r, methods in enumerate(GROUPS):
        for j, m in enumerate(methods):
            ax = fig.add_axes([(30+102*j)/width,(216-92*r)/height,91/width,65/height])
            x = META[variable][0]
            vals = np.array([scores[tag][m] for tag in GRIDS[variable]])
            trace(ax, x, vals, "#007C83", "o")
            scale(ax,variable,j==0,r==2)
            ax.set_title(LABELS.get(m,m), pad=4.5, fontsize=7.8)
            ax.vlines(x, vals.mean(axis=1)-vals.std(axis=1,ddof=1),
                      vals.mean(axis=1)+vals.std(axis=1,ddof=1), lw=.75, color="#006567")
    fig.text(6/width,.52,r"Ten-neighbor overlap $Q_{10}$", rotation=90, ha="center",
             va="center", size=8.5, color=NAVY, weight="bold")
    return fig


def main(output_dir="outputs", *, cmyk=False, recompute=False):
    target = Path(output_dir)
    if target.resolve() == (HERE / "data").resolve():
        raise ValueError("Choose a separate output folder to protect the reference data.")
    target.mkdir(parents=True, exist_ok=True)
    if recompute:
        refit(target / "scores.csv")
        scores = read_results(target / "scores.csv")
    else:
        scores = read_results()
    summary(scores, target / "summary.csv")
    with plt.rc_context(STYLE):
        fig = profiles(scores)
        try:
            pdf = save(fig, target, "comparison_sensitivity", cmyk)
        finally:
            plt.close(fig)
        for variable in META:
            fig = detailed(scores, variable)
            try:
                save(fig, target, variable, cmyk)
            finally:
                plt.close(fig)
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true", help="Run 3000 fits; computationally intensive.")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk, recompute=args.recompute))
