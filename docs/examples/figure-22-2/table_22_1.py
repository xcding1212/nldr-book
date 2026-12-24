"""Table 22.1 and supplementary bandwidth diagnostics. Run beside figure_22_2.py."""
import argparse
import csv
from pathlib import Path
from figure_22_2 import (align, gaussian_graph, neighbors, neighborhood_loss,
                         spectral_fit, validate_points)
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import svd
from scipy.spatial.distance import cdist


def median_bandwidth(x):
    x = validate_points(x)
    d2 = cdist(x, x, metric="sqeuclidean")
    b = float(np.median(d2[np.triu_indices(len(x), 1)]))
    if b <= 0:
        raise ValueError("Median pairwise distance must be positive.")
    return b


def pca_fit(x, rank):
    x = validate_points(x)
    if not isinstance(rank, int) or not 1 <= rank <= min(len(x)-1, x.shape[1]):
        raise ValueError("Invalid PCA rank.")
    mean = x.mean(axis=0)
    _, _, right = svd(x-mean, full_matrices=False)
    loading = right[:rank].T
    return (x-mean) @ loading, loading


def projector_loss(u, v):
    if u.shape[0] != v.shape[0] or u.shape[1] != v.shape[1]:
        raise ValueError("Matched orthonormal frames of equal rank are required.")
    return float(np.sqrt(np.clip(1-np.linalg.norm(u.T @ v, "fro")**2/u.shape[1], 0, 1)))


def cross_population_fraction(z, groups, k=12):
    index = neighbors(z, k)
    return float(np.mean(groups[index] != groups[:, None]))


def population_study(seed=22043, replicates=6):
    n = 240
    dimensions = np.array([30, 120, 480])
    multipliers = np.array([.25, 1., 4.])
    regimes = ("Fixed signal", "Growing signal")
    # method order: raw spectral, PCA-3 + spectral; metric order:
    # aligned embedding error, symmetric subspace error, cross-label neighbor fraction.
    losses = np.zeros((2, len(dimensions), len(multipliers), 2, replicates, 3))
    pca_errors = np.zeros((2, len(dimensions), replicates))
    input_neighbor_errors = np.zeros((2, len(dimensions), 3, replicates))
    records, display = [], {}
    for repetition in range(replicates):
        base_rng = np.random.default_rng(np.random.SeedSequence([seed, repetition]))
        theta = base_rng.uniform(0, 2*np.pi, n)
        labels = np.repeat([-1, 1], n//2)
        latent = np.column_stack((np.cos(theta), np.sin(theta), .9*labels))
        for j, p in enumerate(dimensions):
            rng = np.random.default_rng(np.random.SeedSequence([seed, repetition, int(p)]))
            frame, _ = np.linalg.qr(rng.normal(size=(p, 3)))
            noise = rng.normal(size=(n, p))
            for regime in range(2):
                amplitude = 1.2 if regime == 0 else .5*np.sqrt(p)
                clean = amplitude*latent
                observed = clean @ frame.T+noise
                pca_scores, estimated_frame = pca_fit(observed, 3)
                oracle_scores = observed @ frame
                pca_errors[regime, j, repetition] = projector_loss(estimated_frame, frame)
                for m, x in enumerate((observed, pca_scores, oracle_scores)):
                    input_neighbor_errors[regime, j, m, repetition] = neighborhood_loss(x, clean)
                clean_scale = median_bandwidth(clean)
                bases = (median_bandwidth(observed), median_bandwidth(pca_scores))
                clean_default = spectral_fit(gaussian_graph(clean, clean_scale), rank=3)
                for q, multiplier in enumerate(multipliers):
                    reference = spectral_fit(gaussian_graph(clean, clean_scale*multiplier), rank=3)
                    for method, x in enumerate((observed, pca_scores)):
                        b = bases[method]*multiplier
                        fitted = spectral_fit(gaussian_graph(x, b), rank=3)
                        aligned, coordinate_loss = align(fitted["coordinates"], reference["coordinates"])
                        losses[regime, j, q, method, repetition] = (
                            coordinate_loss, projector_loss(fitted["vectors"], reference["vectors"]),
                            cross_population_fraction(fitted["coordinates"], labels))
                        records.append(dict(repetition=repetition, regime=regimes[regime], p=int(p),
                                            multiplier=float(multiplier), method=method, bandwidth=b,
                                            gap=fitted["cutoff_gap"], residual=fitted["residual"]))
                        if repetition == 0 and p == 480 and multiplier == 1:
                            key = regimes[regime]
                            if key not in display:
                                display[key] = dict(clean=clean_default["coordinates"], labels=labels,
                                                    theta=theta, embeddings=[])
                            display[key]["embeddings"].append(aligned)
    return dict(seed=seed, n=n, dimensions=dimensions, multipliers=multipliers,
                regimes=regimes, losses=losses, pca_errors=pca_errors,
                input_neighbor_errors=input_neighbor_errors, display=display,
                records=records, replicates=replicates)


def rows(result):
    for record in result["records"]:
        i = result["regimes"].index(record["regime"])
        p, q = record["p"], record["multiplier"]
        j = list(result["dimensions"]).index(p)
        k = list(result["multipliers"]).index(q)
        m, r = record["method"], record["repetition"]
        coord, subspace, mixing = result["losses"][i,j,k,m,r]
        yield dict(signal=("Fixed", "Growing")[i], p=p, q=q, run=r+1,
                   method=("Raw", "PCA-3")[m], bandwidth=record["bandwidth"],
                   neighbor_loss=result["input_neighbor_errors"][i,j,m,r],
                   coordinate_loss=coord, cross_group=mixing, subspace_loss=subspace,
                   pca_loading_loss=result["pca_errors"][i,j,r],
                   oracle_neighbor_loss=result["input_neighbor_errors"][i,j,2,r],
                   gap=record["gap"], residual=record["residual"])


def table(records):
    for regime in ("Fixed", "Growing"):
        for method in ("Raw", "PCA-3"):
            sample = [r for r in records if r["signal"] == regime and r["method"] == method
                      and r["p"] == 480 and r["q"] == 1]
            assert len(sample) == 6
            yield dict(signal=regime, method=method, **{
                key: np.median([r[key] for r in sample])
                for key in ("neighbor_loss", "coordinate_loss", "cross_group")})


def diagnostics(result, filename):
    # Compare complete raw/PCA pipelines, not a common numeric bandwidth.
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.5), layout="constrained")
    for regime, tag in enumerate(("Fixed signal", "Growing signal")):
        for col in range(2):
            ax = axes[regime, col]
            for method, label in enumerate(("Raw", "PCA-3")):
                errors = result["losses"][regime, :, 1, method, :, 0] if not col else \
                         result["losses"][regime, -1, :, method, :, 0]
                x = result["dimensions"] if not col else result["multipliers"]
                ax.plot(x, np.median(errors, axis=1), ("o-", "s--")[method],
                        color=("#2368A1", "#CA680F")[method], lw=2, label=label)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(x, [f"{v:g}" for v in x])
            ax.set_xlabel("Dimension p" if not col else "Bandwidth multiplier q")
            ax.set_ylabel("Median coordinate loss")
            ax.set_title(tag + (", q = 1" if not col else ", p = 480"), weight="bold")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y", color="#dce6ee")
            ax.set_axisbelow(True)
            ax.legend(frameon=False)
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def main(output_dir="outputs"):
    out = Path(output_dir)
    folder = out/"data"
    if folder.resolve() == Path(__file__).resolve().parent/"data":
        raise ValueError("Choose an output directory separate from the bundled reference data.")
    folder.mkdir(parents=True, exist_ok=True)
    result = population_study()
    records = list(rows(result))
    summary = list(table(records))
    for name, values in (("population_runs",records), ("table_22_1",summary)):
        with (folder/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=values[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    arrays = {key:result[key] for key in ("dimensions", "multipliers", "losses",
                                         "input_neighbor_errors", "pca_errors")}
    for i, display in enumerate(result["display"].values()):
        for key, value in display.items():
            arrays[f"{key}_{i}"] = np.asarray(value)
    np.savez_compressed(folder/"population.npz", **arrays)
    diagnostics(result, out/"bandwidth.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    for row in main(parser.parse_args().output_dir):
        print(row)
