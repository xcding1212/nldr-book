"""Table 23.2. Neighborhood disagreement and pairwise partition ambiguity."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import sklearn
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def validate_points(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or min(x.shape) < 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("A finite matrix with at least three observations is required.")
    return x


def gaussian_graph(x, bandwidth):
    x = validate_points(x)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Bandwidth b in exp(-distance_squared/b) must be positive.")
    w = np.exp(-cdist(x, x, metric="sqeuclidean")/bandwidth)
    np.fill_diagonal(w, 0)
    return w


def symmetric_operator(w):
    w = np.asarray(w, float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Finite nonnegative square weights are required.")
    if not np.allclose(w, w.T):
        raise ValueError("The graph must be symmetric.")
    degree = w.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("No isolated vertices are allowed.")
    return w/np.sqrt(degree[:, None]*degree[None, :]), degree


def spectral_fit(w, rank=2):
    s, degree = symmetric_operator(w)
    n = len(w)
    if not isinstance(rank, int) or not 1 <= rank < n-1:
        raise ValueError("Rank must be an integer leaving a following eigenvalue.")
    stationary = np.sqrt(degree/degree.sum())
    a = s-2*np.outer(stationary, stationary)
    values, vectors = eigh(a, subset_by_index=[n-rank-1, n-1])
    values, vectors = values[::-1], vectors[:, ::-1]
    u = vectors[:, :rank]
    residual = np.linalg.norm(a @ u-u*values[:rank], "fro")
    z = u/np.sqrt(degree[:, None])
    z -= z.mean(axis=0)
    z /= np.sqrt(np.mean(np.sum(z*z, axis=1)))
    return dict(coordinates=z, vectors=u, eigenvalues=values[:rank],
                cutoff_gap=float(values[rank-1]-values[rank]), residual=float(residual),
                operator=s, degree=degree)


def neighbors(x, k=12):
    x = validate_points(x)
    if not 1 <= k < len(x):
        raise ValueError("Invalid neighbor count.")
    d = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def neighborhood_loss(x, clean, k=12):
    a, b = neighbors(x, k), neighbors(clean, k)
    return float(1-np.mean([len(set(i) & set(j))/k for i, j in zip(a, b)]))


def median_bandwidth(x):
    x = validate_points(x)
    d2 = cdist(x, x, metric="sqeuclidean")
    b = float(np.median(d2[np.triu_indices(len(x), 1)]))
    if b <= 0:
        raise ValueError("Median pairwise distance must be positive.")
    return b


def normalize_configuration(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("A finite configuration is required.")
    x = x-x.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(x*x, axis=1)))
    if scale <= 0:
        raise ValueError("The configuration must have positive spread.")
    return x/scale


def co_membership(groups):
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("Group labels must be one-dimensional.")
    return groups[:, None] == groups[None, :]


def pair_frequencies(n, indices, memberships):
    if len(indices) != len(memberships) or not indices:
        raise ValueError("Nonempty matched runs are required.")
    numerator, available = np.zeros((n, n)), np.zeros((n, n), int)
    for ids, groups in zip(indices, memberships):
        ids = np.asarray(ids, int)
        if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= n) or len(ids) != len(groups):
            raise ValueError("Each run must have unique valid observation identities.")
        block = np.ix_(ids, ids)
        available[block] += 1
        numerator[block] += co_membership(groups)
    frequency = np.full((n, n), np.nan)
    np.divide(numerator, available, out=frequency, where=available > 0)
    return frequency, available


def ambiguity(frequency, available):
    mask = (available > 0) & np.triu(np.ones_like(available, bool), 1)
    if not np.any(mask):
        raise ValueError("No co-observed pairs.")
    p = frequency[mask]
    return float(np.mean(4*p*(1-p)))



def population_sample(seed, separation, uneven, n=240):
    rng = np.random.default_rng(seed)
    group = (rng.uniform(size=n) > (.75 if uneven else .5)).astype(int)
    theta = rng.uniform(0, 2*np.pi, n)
    if uneven:
        dense = rng.uniform(size=n) < .7
        theta[dense] = rng.vonmises(0., 4., dense.sum()) % (2*np.pi)
    clean = np.column_stack((np.cos(theta), np.sin(theta), separation*(group-.5)))
    observed = clean+.14*rng.normal(size=clean.shape)
    return observed, clean, group, theta


def fit_layout(x, method, seed=0):
    if method == "Spectral":
        fitted = spectral_fit(gaussian_graph(x, median_bandwidth(x)), rank=2)
        return fitted["coordinates"], dict(residual=fitted["residual"], gap=fitted["cutoff_gap"])
    if method != "t-SNE":
        raise ValueError("Unknown fitting rule.")
    with threadpool_limits(limits=1):
        model = TSNE(n_components=2, perplexity=30., early_exaggeration=12., learning_rate=100.,
                     max_iter=900, n_iter_without_progress=900, min_grad_norm=0.,
                     init="random", random_state=int(seed), method="exact", n_jobs=1)
        z = model.fit_transform(x)
    return normalize_configuration(z), dict(kl=float(model.kl_divergence_), iterations=int(model.n_iter_))


def two_groups(z):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(z)


def summarize_runs(n, runs, reference, clean):
    indices, groups, losses, clean_losses = [], [], [], []
    for ids, z in runs:
        indices.append(ids)
        groups.append(two_groups(z))
        losses.append(neighborhood_loss(z, reference[ids], k=10))
        clean_losses.append(neighborhood_loss(z, clean[ids], k=10))
    frequency, available = pair_frequencies(n, indices, groups)
    return dict(frequency=frequency, available=available, neighbor_losses=np.array(losses),
                clean_losses=np.array(clean_losses), ambiguity=ambiguity(frequency, available))


def population_study(seed=23042, seed_runs=8, sample_runs=12):
    scenarios = (("Wide / uniform", 2.4, False), ("Close / uniform", .6, False),
                 ("Wide / uneven", 2.4, True), ("Close / uneven", .6, True))
    results, records = [], []
    for scenario, (name, separation, uneven) in enumerate(scenarios):
        print(f"Population stability: {name}")
        x, clean, group, theta = population_sample(seed+scenario, separation, uneven)
        n = len(x)
        rng = np.random.default_rng(seed+100+scenario)
        subsets = [np.sort(rng.choice(n, int(.8*n), replace=False)) for _ in range(sample_runs)]
        item = dict(name=name, separation=separation, uneven=uneven, observed=x,
                    clean=clean, group=group, theta=theta, subsets=np.array(subsets), methods={})
        for method in ("Spectral", "t-SNE"):
            reference, info = fit_layout(x, method, seed=0)
            records.append(dict(scenario=scenario, method=method, protocol="reference", **info))
            fixed = []
            for random_seed in range(seed_runs):
                if method == "Spectral" or random_seed == 0:
                    z = reference.copy()
                else:
                    z, info = fit_layout(x, method, random_seed)
                    records.append(dict(scenario=scenario, method=method, protocol="seed", seed=random_seed, **info))
                fixed.append((np.arange(n), z))
            sampled = []
            for repetition, ids in enumerate(subsets):
                z, info = fit_layout(x[ids], method, seed=0)
                sampled.append((ids, z))
                records.append(dict(scenario=scenario, method=method, protocol="subsample", repetition=repetition, **info))
            item["methods"][method] = dict(reference=reference,
                seed=summarize_runs(n, fixed, reference, clean),
                sample=summarize_runs(n, sampled, reference, clean))
        results.append(item)
    return dict(seed=seed, seed_runs=seed_runs, sample_runs=sample_runs, scenarios=results, records=records)


def summarize(arrays):
    names = ["Wide / uniform", "Close / uniform", "Wide / uneven", "Close / uneven"]
    rows = []
    for i, name in enumerate(names):
        separation, sampling = name.split(" / ")
        for method in ("Spectral", "t-SNE"):
            key = f"population{i}_{method}_"
            seed, sample = (arrays[key+p+"_neighbor_losses"] for p in ("seed", "sample"))
            assert len(seed) == 8 and seed[0] == 0 and len(sample) == 12
            a = ambiguity(arrays[key+"sample_frequency"], arrays[key+"sample_available"])
            rows.append(dict(separation=separation, sampling=sampling, method=method,
                             seed_disagreement=float(seed.mean()), subset_disagreement=float(sample.mean()),
                             pairwise_ambiguity=a))
    return rows


def main(output_dir="outputs", *, recompute=False):
    data = Path(__file__).resolve().parent/"data"
    folder = Path(output_dir)/"data"
    if folder.resolve() == data:
        raise ValueError("Use a separate directory for outputs.")
    folder.mkdir(exist_ok=True, parents=True)
    if recompute:
        result = population_study()
        arrays = {}
        for j, item in enumerate(result["scenarios"]):
            for name in ("observed", "clean", "group", "theta", "subsets"):
                arrays[f"population{j}_{name}"] = item[name]
            for method, fit in item["methods"].items():
                prefix = f"population{j}_{method}_"
                arrays[prefix+"reference"] = fit["reference"]
                for protocol in ("seed", "sample"):
                    for key in ("frequency", "available", "neighbor_losses", "clean_losses"):
                        arrays[prefix+protocol+"_"+key] = fit[protocol][key]
        np.savez_compressed(folder/"population.npz", **arrays)
        info = dict(seed=result["seed"], sklearn=sklearn.__version__, seed_runs=result["seed_runs"],
                    sample_runs=result["sample_runs"], fits=result["records"])
        (folder/"population.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        rows = summarize(arrays)
    else:
        with np.load(data/"population.npz", allow_pickle=False) as archived:
            rows = summarize(archived)
    with (folder/"table_23_2.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--recompute", action="store_true", help="Refit both methods from scratch.")
    for row in main(**vars(parser.parse_args())):
        print(row)
