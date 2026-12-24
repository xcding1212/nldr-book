"""Optional, full Chapter 28 analysis. Runs separately from the frozen figure inputs."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import csv
import gzip
import hashlib
import json
import urllib.request

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HOME = Path(__file__).resolve().parent
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE100nnn/GSE100866/suppl/"
FILES = {kind: f"GSE100866_CBMC_8K_13AB_10X-{kind}_umi.csv.gz" for kind in ("RNA", "ADT")}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archives(work):
    raw = work/"raw"
    raw.mkdir(parents=True, exist_ok=True)
    info = json.loads((HOME/"data/experiment.json").read_text(encoding="utf-8"))
    for filename in FILES.values():
        wanted = info["source"]["files"][filename]["sha256"]
        path = raw/filename
        if not path.is_file():
            temporary = raw/(filename+".partial")
            print("Getting", filename)
            with urllib.request.urlopen(BASE+filename, timeout=160) as response, temporary.open("wb") as dst:
                while chunk := response.read(1024*1024):
                    dst.write(chunk)
            if sha256(temporary) != wanted:
                raise ValueError(f"Download checksum mismatch: {filename}")
            temporary.replace(path)
        if sha256(path) != wanted:
            raise ValueError(f"Source archive changed: {path}")
    return raw


def parse_csv(path):
    values, indices, indptr, names = [], [], [0], []
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        barcodes = header[1:]
        if len(set(barcodes)) != len(barcodes):
            raise ValueError("Duplicate cell barcodes.")
        for row in reader:
            names.append(row[0])
            counts = np.asarray(row[1:], dtype=np.int64)
            if len(counts) != len(barcodes) or np.any(counts < 0):
                raise ValueError("Malformed or negative count row.")
            chosen = np.flatnonzero(counts)
            values.extend(counts[chosen].tolist())
            indices.extend(chosen.tolist())
            indptr.append(len(values))
            if len(names) % 5000 == 0:
                print("Parsed", len(names), "features", flush=True)
    matrix = sparse.csr_matrix((np.asarray(values, dtype=np.int32),
        np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(names), len(barcodes))).T.tocsr()
    return matrix, np.asarray(names), np.asarray(barcodes)


METHODS = ("PCA", "Diffusion maps", "t-SNE", "UMAP")
SPEC = dict(human_fraction_min=.90, detected_min=200, detected_max=6000,
    mitochondrial_fraction_max=.20, max_cells=2500, selection_seed=29000,
    min_gene_cells=3, variable_genes=2000, mean_bins=20, pcs=30,
    pca_seed=29001, embedding_seed=29042, neighbors=20, diffusion_scale_neighbor=30,
    perplexity=30., tsne_iterations=1000, umap_neighbors=30, umap_min_dist=.3,
    umap_epochs=400, thinning_probabilities=[.5, .25], thinning_seeds=[29100, 29101, 29102],
    depth_permutations=10, protein_panels=["CD3", "CD19", "CD14"],
    rna_panels=["CD3E", "CD19", "CD14"],
    selection="RNA only; no protein or annotation tuning",
    inference="descriptive finite-sample diagnostics; not donor-level inference")


def quality_control(counts, genes):
    genes = np.asarray(genes)
    human = np.char.startswith(genes, "HUMAN_")
    mito = np.char.startswith(genes, "HUMAN_MT-")
    total = np.asarray(counts.sum(1)).ravel()
    c = counts[:, human].tocsr()
    library = np.asarray(c.sum(1)).ravel()
    detected = np.asarray((c > 0).sum(1)).ravel()
    fraction = library/np.maximum(total, 1)
    mitochondrial = np.asarray(counts[:, mito].sum(1)).ravel()/np.maximum(library, 1)
    passed = ((fraction >= SPEC["human_fraction_min"]) & (detected >= SPEC["detected_min"])
        & (detected <= SPEC["detected_max"]) & (mitochondrial <= SPEC["mitochondrial_fraction_max"]))
    eligible = np.flatnonzero(passed)
    if len(eligible) < SPEC["pcs"]+2:
        raise ValueError("Insufficient RNA-QC-passing observations.")
    chosen = np.sort(np.random.default_rng(SPEC["selection_seed"]).choice(
        eligible, min(SPEC["max_cells"], len(eligible)), replace=False))
    return c[chosen].tocsr(), genes[human], chosen, dict(total=total, library=library,
        detected=detected, human_fraction=fraction, mitochondrial=mitochondrial, passed=passed)


def normalize_counts(counts):
    counts = sparse.csr_matrix(counts)
    if np.any(counts.data < 0) or not np.isfinite(counts.data).all():
        raise ValueError("Counts must be finite and nonnegative.")
    library = np.asarray(counts.sum(1)).ravel()
    if np.any(library <= 0):
        raise ValueError("Zero RNA libraries cannot be silently removed after thinning.")
    y = counts.astype(np.float64).multiply((10000/library)[:, None]).tocsr()
    y.data = np.log1p(y.data)
    return y


def binned_features(y, counts, n_features=None):
    n_features = SPEC["variable_genes"] if n_features is None else n_features
    n = y.shape[0]
    mean = np.asarray(y.mean(0)).ravel()
    variance = np.maximum((np.asarray(y.multiply(y).mean(0)).ravel()-mean**2)*n/(n-1), 0)
    eligible = np.flatnonzero((np.asarray((counts > 0).sum(0)).ravel() >= SPEC["min_gene_cells"]) & (variance > 0))
    if len(eligible) < SPEC["pcs"]:
        raise ValueError("Too few expressed genes.")
    order = eligible[np.argsort(mean[eligible], kind="stable")]
    score = np.full(y.shape[1], -np.inf)
    for group in np.array_split(order, min(SPEC["mean_bins"], len(order))):
        value = np.log(variance[group]+1e-8)
        sd = np.std(value, ddof=1) if len(value) > 1 else 0.
        score[group] = (value-value.mean())/sd if sd > 1e-12 else 0.
    chosen = np.argsort(-score, kind="stable")[:min(n_features, len(eligible))]
    return chosen, score


def fit_preprocessing(counts, scale=True):
    y = normalize_counts(counts)
    genes, score = binned_features(y, counts)
    x = y[:, genes].toarray()
    mean, std = x.mean(0), x.std(0, ddof=1)
    divisor = np.maximum(std, 1e-8) if scale else np.ones(len(genes))
    x = (x-mean)/divisor
    model = PCA(n_components=SPEC["pcs"], svd_solver="randomized", iterated_power=5,
                random_state=SPEC["pca_seed"])
    model.fit(x)
    x = model.transform(x)
    state = dict(genes=genes, mean=mean, divisor=divisor, loadings=model.components_.T,
        pca_mean=model.mean_, explained=model.explained_variance_ratio_, feature_scores=score)
    return x, state


def frozen_preprocessing(counts, state):
    y = normalize_counts(counts)[:, state["genes"]].toarray()
    return ((y-state["mean"])/state["divisor"]-state["pca_mean"]) @ state["loadings"]


# %% RNA-only representations and count perturbations
def diffusion_embedding(x):
    d2 = cdist(x, x, metric="sqeuclidean")
    k = min(SPEC["diffusion_scale_neighbor"], len(x)-1)
    radius = np.sqrt(np.partition(d2, k, axis=1)[:, k])
    if np.any(radius <= 1e-12):
        raise ValueError("Repeated feature profiles make local bandwidth undefined.")
    d2 /= radius[:, None]*radius[None, :]
    np.negative(d2, out=d2)
    np.exp(d2, out=d2)
    density = d2.sum(1)
    d2 /= density[:, None]*density[None, :]
    degree = d2.sum(1)
    root = np.sqrt(degree)
    d2 /= root[:, None]*root[None, :]
    values, vectors = eigsh(d2, k=3, which="LA", tol=1e-9,
        v0=np.random.default_rng(SPEC["embedding_seed"]).normal(size=len(x)))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    residual = np.linalg.norm(d2 @ vectors-vectors*values, axis=0)
    code = vectors[:, 1:3]/root[:, None]*values[1:3]
    return code, dict(eigenvalues=values.tolist(), residuals=residual.tolist(),
        time=1, alpha=1, diagonal="included", kernel="dense positive local-scale Gaussian")


def fit_representations(x):
    import umap
    result = {"PCA": x[:, :2].copy()}
    result["Diffusion maps"], diagnostic = diffusion_embedding(x)
    result["t-SNE"] = TSNE(n_components=2, perplexity=SPEC["perplexity"],
        max_iter=SPEC["tsne_iterations"], init="pca", learning_rate="auto", metric="euclidean",
        method="barnes_hut", angle=.5, random_state=SPEC["embedding_seed"], n_jobs=1).fit_transform(x)
    result["UMAP"] = umap.UMAP(n_components=2, n_neighbors=SPEC["umap_neighbors"],
        min_dist=SPEC["umap_min_dist"], n_epochs=SPEC["umap_epochs"], metric="euclidean",
        random_state=SPEC["embedding_seed"], n_jobs=1, transform_seed=SPEC["embedding_seed"]).fit_transform(x)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Nonfinite embedding.")
    return result, diagnostic


def thin_counts(counts, probability, seed):
    if not 0 < probability <= 1:
        raise ValueError("Thinning probability must lie in (0,1].")
    result = sparse.csr_matrix(counts).copy()
    if np.any(result.data != np.floor(result.data)):
        raise ValueError("Thinning requires integer counts.")
    result.data = np.random.default_rng(seed).binomial(result.data, probability).astype(np.int32)
    result.eliminate_zeros()
    return result


def finite_matrix(x, name="data"):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite matrix.")
    return x


def neighbor_indices(x, k):
    x = finite_matrix(x)
    if not isinstance(k, int) or not 1 <= k < len(x):
        raise ValueError("Neighbor count must lie between one and n-1.")
    distances = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


def fitted_rna_analysis(counts, processed):
    x, state = fit_preprocessing(counts)
    primary, diagnostic = fit_representations(x)
    records = dict(primary=dict(input=x, coordinates=primary, diagnostic=diagnostic))
    unscaled, unscaled_state = fit_preprocessing(counts, scale=False)
    coordinates, diagnostic = fit_representations(unscaled)
    records["unscaled"] = dict(input=unscaled, coordinates=coordinates, diagnostic=diagnostic)
    for probability in SPEC["thinning_probabilities"]:
        for seed in SPEC["thinning_seeds"]:
            thinned = thin_counts(counts, probability, seed)
            sparse.save_npz(processed/f"thin_q{probability:g}_seed{seed}.npz", thinned)
            for protocol in ("frozen", "refit"):
                if protocol == "frozen":
                    pc = frozen_preprocessing(thinned, state)
                else:
                    pc, fitted = fit_preprocessing(thinned)
                    np.savez_compressed(processed/f"preprocess_q{probability:g}_seed{seed}.npz", **fitted)
                coordinates, diagnostic = fit_representations(pc)
                key = f"q{probability:g}_{seed}_{protocol}"
                records[key] = dict(input=pc, coordinates=coordinates, diagnostic=diagnostic,
                    probability=probability, seed=seed, protocol=protocol)
                print(key, "RNA-only fitting complete", flush=True)
    return records, state, unscaled_state


# %% Protein diagnostics: evaluated only after all representation fits are fixed
def protein_transform(counts):
    value = np.log1p(np.asarray(counts, dtype=float))
    return value-value.mean(1, keepdims=True)


def concordance(y, neighbors):
    if neighbors.shape[0] != len(y) or np.any(neighbors == np.arange(len(y))[:, None]):
        raise ValueError("Matched, self-excluding neighborhoods required.")
    variance = y.var(0)
    active = variance > 1e-12
    if not active.any():
        raise ValueError("No varying protein profiles.")
    prediction = y[neighbors].mean(1)
    per_protein = 1-np.mean((y-prediction)**2, axis=0)[active]/variance[active]
    return float(per_protein.mean())


def depth_permutation(depth, seed):
    order = np.argsort(depth, kind="stable")
    permutation = np.arange(len(depth))
    rng = np.random.default_rng(seed)
    for group in np.array_split(order, 5):
        permutation[group] = rng.permutation(group)
    return permutation


def depth_r2(code, depth):
    design = np.c_[np.ones(len(code)), code]
    fitted = design @ np.linalg.lstsq(design, depth, rcond=None)[0]
    denominator = np.sum((depth-depth.mean())**2)
    return float(1-np.sum((depth-fitted)**2)/denominator) if denominator > 0 else 0.


def evaluate_records(records, proteins, original_counts):
    y = protein_transform(proteins)
    depth = np.log1p(np.asarray(original_counts.sum(1)).ravel())
    reference = records["primary"]
    k = SPEC["neighbors"]
    pc_neighbors = neighbor_indices(reference["input"], k)
    original_neighbors = {m: neighbor_indices(reference["coordinates"][m], k) for m in METHODS}
    overlap = lambda a, b: float(np.mean([len(set(u)&set(v))/k for u, v in zip(a, b)]))
    permutations = [depth_permutation(depth, 29200+j) for j in range(SPEC["depth_permutations"])]
    depth_only = concordance(y, neighbor_indices(depth[:, None], k))
    report = {}
    for name, record in records.items():
        report[name] = {}
        for method in METHODS:
            code = record["coordinates"][method]
            neighbors = neighbor_indices(code, k)
            shuffled = [concordance(y[p], neighbors) for p in permutations]
            report[name][method] = dict(protein_concordance=concordance(y, neighbors),
                depth_stratified_shuffle_mean=float(np.mean(shuffled)),
                depth_stratified_shuffle_range=[float(min(shuffled)), float(max(shuffled))],
                primary_pc_retention=overlap(pc_neighbors, neighbors),
                baseline_method_retention=overlap(original_neighbors[method], neighbors),
                depth_linear_r2=depth_r2(code, depth))
    return report, dict(protein_concordance=concordance(y, pc_neighbors),
        depth_only_concordance=depth_only, protein_channels=y.shape[1])


def make_inputs(index, qc, subset, state, coordinates, rna, genes, protein, names):
    """Restrict downloadable display values to the panels that actually use them."""
    if index == 1:
        return dict(qc_library=qc["library"], qc_detected=qc["detected"],
                    qc_mitochondrial=qc["mitochondrial"], qc_human_fraction=qc["human_fraction"],
                    library_subset=qc["library"][subset], explained=state["explained"])
    if index in (2,3):
        channels=[np.flatnonzero(names==p).item() for p in SPEC["protein_panels"]]
        markers=protein_transform(protein)[:,channels]
        bound=np.quantile(abs(markers),.99)
        if index == 2:
            return dict(coordinates, cd3=markers[:,0], protein_limit=bound)
        cols=[np.flatnonzero(genes=="HUMAN_"+g).item() for g in SPEC["rna_panels"]]
        return dict(UMAP=coordinates["UMAP"], rna=normalize_counts(rna)[:,cols].toarray(),
                    protein=markers, protein_limit=bound)
    return {}


def recompute(work, index):
    """Reproduce all analysis conditions in an isolated directory from verified source archives."""
    work=Path(work)
    raw=archives(work)
    processed=work/"processed"
    processed.mkdir(exist_ok=True)
    rna, genes, barcodes=parse_csv(raw/FILES["RNA"])
    counts, genes, subset, qc=quality_control(rna, genes)
    if len(np.unique(genes))!=len(genes):
        raise ValueError("Duplicate gene identifiers")
    records, state, unscaled=fitted_rna_analysis(counts, processed)
    # Never let the protein profiles guide the choice of cells or the RNA fits.
    adt, names, ids=parse_csv(raw/FILES["ADT"])
    if set(ids)!=set(barcodes) or len(np.unique(names))!=len(names):
        raise ValueError("Unmatched RNA/ADT barcodes or duplicate protein names.")
    loc={b:j for j,b in enumerate(ids)}
    protein=adt[[loc[b] for b in barcodes[subset]]].toarray()
    scores,baseline=evaluate_records(records,protein,counts)
    baseline["input_depth_r2"]=depth_r2(records["primary"]["input"],np.log1p(qc["library"][subset]))
    np.savez_compressed(processed/"primary_preprocessing.npz",**state)
    np.savez_compressed(processed/"unscaled_preprocessing.npz",**unscaled)
    arrays={key+"_"+method.replace(" ","_"):h for key,r in records.items()
            for method,h in r["coordinates"].items()}
    np.savez_compressed(work/"embeddings.npz",**arrays)
    (work/"refit.json").write_text(json.dumps(dict(baselines=baseline,scores=scores),indent=2))
    return make_inputs(index,qc,subset,state,records["primary"]["coordinates"],
                       counts,genes,protein,names),scores
