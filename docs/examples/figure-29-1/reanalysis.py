"""Chapter 29: optional full analysis of two human DLPFC Visium sections.

Paths are relative to this package. The raw files are checked before parsing.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import csv
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import h5py
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

HOME = Path(__file__).resolve().parent
SAMPLES = ("151673","151507")
SPEC = dict(min_training_umi=500, min_training_genes=200, max_training_mito_fraction=.5,
    reserved_modulus=5, reserved_residue=0, reserved_markers=["MOBP", "PCP4", "SNAP25"],
    normalization_scale=10000, variable_genes=2000, input_pcs=30, pca_seed=30001,
    expression_neighbors=20, spatial_neighbors=[4, 6, 12], primary_spatial_neighbors=6,
    spatial_weights=[0., .25, .5, .75, 1.], primary_weight=.5, dimensions=[5, 10, 20],
    primary_dimension=10, eigensolver_seed=30041, eigensolver_tolerance=1e-8,
    clusters=7, kmeans_seed=30047, kmeans_starts=20, kmeans_iterations=300,
    kmeans_tolerance=1e-4, evaluation_neighbors=20,
    evaluated_reserved_genes=200, reserved_gene_min_detection=20,
    position_permutation_seeds=[30090, 30091, 30092],
    selection="Fixed settings; no layer or reserved-gene guided fit selection",
    inference="Descriptive section-level comparisons, not spot-independent donor inference")

def sources(work):
    manifest = json.loads((HOME/"data/experiment.json").read_text(encoding="utf-8"))["source"]
    raw = work/"raw"
    raw.mkdir(exist_ok=True, parents=True)
    cache = os.environ.get("DLPFC_RAW")
    for name,info in manifest["files"].items():
        target = raw/name
        if cache and (Path(cache)/name).is_file():
            shutil.copyfile(Path(cache)/name,target)
        if not target.exists():
            tmp = raw/(name+".partial")
            print("Retrieving",name,flush=True)
            with urllib.request.urlopen(info["url"],timeout=180) as r, tmp.open("wb") as stream:
                shutil.copyfileobj(r,stream)
            if sha256(tmp) != info["sha256"]:
                raise ValueError("Download checksum mismatch for "+name)
            tmp.replace(target)
        if sha256(target) != info["sha256"]:
            raise ValueError("Cached source changed: "+name)
    return raw


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_counts(path):
    with h5py.File(path, "r") as handle:
        group = handle["matrix"]
        shape = tuple(group["shape"][...])
        counts = sparse.csc_matrix((group["data"][...], group["indices"][...],
            group["indptr"][...]), shape=shape).T.tocsr()
        barcodes = np.asarray(group["barcodes"].asstr()[...], dtype=str)
        genes = np.asarray(group["features/id"].asstr()[...], dtype=str)
        names = np.asarray(group["features/name"].asstr()[...], dtype=str)
        types = np.asarray(group["features/feature_type"].asstr()[...], dtype=str)
    if len(set(barcodes)) != len(barcodes) or len(set(genes)) != len(genes):
        raise ValueError("Duplicate barcode or Ensembl feature identifiers.")
    if np.any(counts.data < 0) or np.any(counts.data != np.floor(counts.data)):
        raise ValueError("Nonnegative integer UMI counts required.")
    if not np.all(types == "Gene Expression"):
        raise ValueError("Unexpected feature type; do not silently mix assays.")
    return counts, dict(barcodes=barcodes, gene_ids=genes, gene_names=names)


def read_positions(path, barcodes):
    with Path(path).open(newline="") as stream:
        rows = list(csv.reader(stream))
    positions = {row[0]: np.asarray(row[1:], dtype=int) for row in rows}
    if len(positions) != len(rows):
        raise ValueError("Duplicate position barcodes.")
    if set(barcodes)-set(positions):
        raise ValueError("Count barcodes lack spatial coordinates.")
    ordered = np.array([positions[b] for b in barcodes])
    if ordered.shape != (len(barcodes), 5):
        raise ValueError("Unexpected Visium position columns.")
    return dict(in_tissue=ordered[:, 0], array_coordinates=ordered[:, 1:3],
                pixel_coordinates=ordered[:, [4, 3]])


def binned_features(y, counts, n_features=None):
    n_features = SPEC["variable_genes"] if n_features is None else n_features
    n = y.shape[0]
    mean = np.asarray(y.mean(0)).ravel()
    variance = np.maximum((np.asarray(y.multiply(y).mean(0)).ravel()-mean**2)*n/(n-1), 0)
    eligible = np.flatnonzero((np.asarray((counts > 0).sum(0)).ravel() >= 3) & (variance > 0))
    if len(eligible) < SPEC["input_pcs"]:
        raise ValueError("Too few expressed genes.")
    order = eligible[np.argsort(mean[eligible], kind="stable")]
    score = np.full(y.shape[1], -np.inf)
    for group in np.array_split(order, min(20, len(order))):
        value = np.log(variance[group]+1e-8)
        sd = np.std(value, ddof=1) if len(value) > 1 else 0.
        score[group] = (value-value.mean())/sd if sd > 1e-12 else 0.
    chosen = np.argsort(-score, kind="stable")[:min(n_features, len(eligible))]
    return chosen, score



def neighbor_indices(x,k):
    distances = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


def display_code(z):
    z = z-z.mean(0)
    return z/np.sqrt(np.mean(np.sum(z*z, axis=1)))


def feature_split(gene_ids, gene_names):
    if len(gene_ids) != len(gene_names) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("Unique and matched feature identifiers required.")
    reserved = np.array([int.from_bytes(hashlib.sha256(str(g).encode()).digest()[:8], "big")
                         % SPEC["reserved_modulus"] == SPEC["reserved_residue"] for g in gene_ids])
    return reserved | np.isin(gene_names, SPEC["reserved_markers"])


def quality_control(training_counts, training_names, in_tissue):
    c = sparse.csr_matrix(training_counts)
    library = np.asarray(c.sum(1)).ravel()
    detected = np.asarray((c > 0).sum(1)).ravel()
    mito = np.asarray(c[:, np.char.startswith(training_names, "MT-")].sum(1)).ravel()/np.maximum(library, 1)
    keep = ((np.asarray(in_tissue) == 1) & (library >= SPEC["min_training_umi"])
        & (detected >= SPEC["min_training_genes"]) & (mito <= SPEC["max_training_mito_fraction"]))
    return keep, dict(library=library, detected=detected, mitochondrial=mito, passed=keep)


def log_counts(counts, library=None):
    c = sparse.csr_matrix(counts)
    if np.any(c.data < 0) or not np.isfinite(c.data).all():
        raise ValueError("Finite nonnegative counts required.")
    library = np.asarray(c.sum(1)).ravel() if library is None else np.asarray(library)
    if library.shape != (c.shape[0],) or np.any(library <= 0):
        raise ValueError("Positive matched training-library sizes required.")
    y = c.astype(float).multiply((SPEC["normalization_scale"]/library)[:, None]).tocsr()
    y.data = np.log1p(y.data)
    return y


def fit_preprocessing(training_counts):
    y = log_counts(training_counts)
    genes, score = binned_features(y, training_counts, SPEC["variable_genes"])
    x = y[:, genes].toarray()
    mean, scale = x.mean(0), np.maximum(x.std(0, ddof=1), 1e-8)
    x = (x-mean)/scale
    pca = PCA(n_components=SPEC["input_pcs"], svd_solver="randomized", iterated_power=5,
              random_state=SPEC["pca_seed"])
    pca.fit(x)
    return np.ascontiguousarray(pca.transform(x)), dict(genes=genes, feature_scores=score,
        mean=mean, scale=scale, pca_mean=pca.mean_, loadings=pca.components_.T,
        explained=pca.explained_variance_ratio_)


# %% Separate graphs, mass-normalized mixing, and common-dimensional codes
def neighbor_graph(x, k):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= k < len(x):
        raise ValueError("Finite feature matrix and valid neighbor count required.")
    distance = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distance, np.inf)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    radius = np.sqrt(distance[np.arange(len(x)), nearest[:, -1]])
    if np.any(radius <= 1e-12):
        raise ValueError("Repeated profiles make local bandwidth undefined.")
    rows = np.repeat(np.arange(len(x)), k)
    cols = nearest.ravel()
    values = np.exp(-distance[rows, cols]/(radius[rows]*radius[cols]))
    w = sparse.csr_matrix((values, (rows, cols)), shape=(len(x), len(x)))
    w = w.maximum(w.T).tocsr()
    w.setdiag(0)
    w.eliminate_zeros()
    return w


def mix_graph(expression, spatial, eta):
    if not 0 <= eta <= 1 or expression.shape != spatial.shape:
        raise ValueError("Matched graphs and weight in [0,1] required.")
    for w in (expression, spatial):
        if w.shape[0] != w.shape[1] or np.any(w.data < 0) or not np.isfinite(w.data).all():
            raise ValueError("Finite nonnegative square graphs required.")
        if (w-w.T).nnz and np.max(np.abs((w-w.T).data)) > 1e-12:
            raise ValueError("Undirected affinities required.")
        if w.sum() <= 0:
            raise ValueError("Positive graph mass required.")
    return ((1-eta)*expression/float(expression.sum())+eta*spatial/float(spatial.sum())).tocsr()


def spectral_code(w, dimension=None):
    dimension = max(SPEC["dimensions"]) if dimension is None else dimension
    degree = np.asarray(w.sum(1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Isolated vertices require explicit treatment.")
    components, membership = connected_components(w, directed=False)
    if dimension+components >= w.shape[0]:
        raise ValueError("Too few nonconstant graph modes.")
    s = sparse.diags(1/np.sqrt(degree)) @ w @ sparse.diags(1/np.sqrt(degree))
    values, vectors = eigsh(s, k=dimension+components, which="LA",
        tol=SPEC["eigensolver_tolerance"],
        v0=np.random.default_rng(SPEC["eigensolver_seed"]).normal(size=len(degree)))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
    vectors *= np.where(signs == 0, 1, signs)
    residuals = np.linalg.norm(s @ vectors-vectors*values, axis=0)
    code = np.ascontiguousarray(vectors[:, components:]/np.sqrt(degree[:, None])*values[components:])
    return code, dict(eigenvalues=values, eigenvectors=vectors, degree=degree,
        residuals=residuals, components=components, membership=membership)


def fit_partition(code):
    radius = np.sqrt(np.mean(np.sum((code-code.mean(0))**2, axis=1)))
    if radius <= 0:
        raise ValueError("Nonconstant code required.")
    model = KMeans(n_clusters=SPEC["clusters"], n_init=SPEC["kmeans_starts"],
        random_state=SPEC["kmeans_seed"], algorithm="lloyd", max_iter=SPEC["kmeans_iterations"],
        tol=SPEC["kmeans_tolerance"]).fit(code/radius)
    return model.labels_, dict(centers=model.cluster_centers_, radius=radius, inertia=model.inertia_)


def fit_section(training_counts, positions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    h, state = fit_preprocessing(training_counts)
    np.savez_compressed(folder/"preprocessing.npz", **state)
    expression = neighbor_graph(h, SPEC["expression_neighbors"])
    sparse.save_npz(folder/"expression_graph.npz", expression)
    spatial = {k: neighbor_graph(positions, k) for k in SPEC["spatial_neighbors"]}
    for k, w in spatial.items():
        sparse.save_npz(folder/f"spatial_graph_k{k}.npz", w)
    records = dict(pca=dict(code=h[:, :max(SPEC["dimensions"])].copy(), diagnostic={}))
    variants = [(eta, SPEC["primary_spatial_neighbors"]) for eta in SPEC["spatial_weights"]]
    variants += [(SPEC["primary_weight"], k) for k in SPEC["spatial_neighbors"] if k != SPEC["primary_spatial_neighbors"]]
    for eta, k in variants:
        key = f"eta{eta:g}_ks{k}"
        graph = mix_graph(expression, spatial[k], eta)
        code, diagnostic = spectral_code(graph)
        sparse.save_npz(folder/f"{key}_graph.npz", graph)
        records[key] = dict(code=code, diagnostic=diagnostic)
    for seed in SPEC["position_permutation_seeds"]:
        permutation = np.random.default_rng(seed).permutation(len(h))
        graph = mix_graph(expression, spatial[6][permutation][:, permutation], SPEC["primary_weight"])
        code, diagnostic = spectral_code(graph)
        key = f"permuted{seed}"
        sparse.save_npz(folder/f"{key}_graph.npz", graph)
        records[key] = dict(code=code, diagnostic=diagnostic, permutation=permutation)
    for key, record in records.items():
        for dimension in SPEC["dimensions"]:
            labels, model = fit_partition(record["code"][:, :dimension])
            record[f"clusters_d{dimension}"] = labels
            record[f"centers_d{dimension}"] = model["centers"]
            record[f"radius_d{dimension}"] = model["radius"]
        display_pca = PCA(n_components=2, svd_solver="full").fit(record["code"][:, :10])
        record["display"] = np.ascontiguousarray(display_code(display_pca.transform(record["code"][:, :10])))
        record["display_loadings"], record["display_mean"] = display_pca.components_.T, display_pca.mean_
    print(folder.name, "all representation and partition fits complete", flush=True)
    return dict(input=h, preprocessing=state, records=records, spatial=spatial, training_counts=training_counts)


# %% Evaluation only: published layers and genes excluded from fitting
def read_annotations(raw, sample, barcodes):
    with (raw/f"{sample}_annotations.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {r["key"]: r["ground_truth"] for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate annotation keys.")
    expected = [sample+"_"+b for b in barcodes]
    if set(expected)-set(lookup):
        raise ValueError("Annotations do not cover count identities.")
    mapping = {"Layer_"+str(j): j-1 for j in range(1, 7)} | {"WM": 6, "NA": -1}
    return np.array([mapping[lookup[k]] for k in expected])


def reserved_targets(counts, training_library):
    y = log_counts(counts, training_library).toarray()
    variance = y.var(0)
    active = (np.asarray((counts > 0).sum(0)).ravel() >= SPEC["reserved_gene_min_detection"]) & (variance > 1e-12)
    ordered = np.flatnonzero(active)[np.argsort(-variance[active], kind="stable")]
    selected = ordered[:SPEC["evaluated_reserved_genes"]]
    if len(selected) == 0:
        raise ValueError("No evaluable reserved genes.")
    return y[:, selected], selected


def gene_concordance(target, neighbors):
    if len(target) != len(neighbors) or np.any(neighbors == np.arange(len(target))[:, None]):
        raise ValueError("Self-excluding, identity-matched neighborhoods required.")
    variance = target.var(0)
    if np.any(variance <= 1e-12):
        raise ValueError("Variable evaluation genes required.")
    prediction = target[neighbors].mean(1)
    return float(np.mean(1-np.mean((target-prediction)**2, axis=0)/variance))


def boundary_scores(partition, reference, spatial_graph):
    a, b = sparse.triu(spatial_graph, k=1).nonzero()
    valid = (reference[a] >= 0) & (reference[b] >= 0)
    a, b = a[valid], b[valid]
    border = reference[a] != reference[b]
    different = partition[a] != partition[b]
    average = lambda mask: float(different[mask].mean()) if np.any(mask) else None
    return dict(boundary_separation=average(border), interior_splitting=average(~border),
                boundary_edges=int(border.sum()), interior_edges=int((~border).sum()))


def evaluate_section(fitted, reserved_counts, reference):
    library = np.asarray(fitted["training_counts"].sum(1)).ravel()
    targets, selected = reserved_targets(reserved_counts, library)
    report = {}
    for key, record in fitted["records"].items():
        report[key] = {}
        for dimension in SPEC["dimensions"]:
            code = record["code"][:, :dimension]
            neighbors = neighbor_indices(code, SPEC["evaluation_neighbors"])
            partition = record[f"clusters_d{dimension}"]
            known = reference >= 0
            item = boundary_scores(partition, reference, fitted["spatial"][6])
            item.update(reserved_gene_concordance=gene_concordance(targets, neighbors),
                annotation_ari=float(adjusted_rand_score(reference[known], partition[known])))
            report[key][str(dimension)] = item
    return report, targets, selected


# %% Figures show physical positions separately from embedding positions

def recompute(work):
    work=Path(work)
    raw=sources(work)
    studies={}
    for sample in SAMPLES:
        counts, meta=read_counts(raw/f"{sample}_counts.h5")
        xy=read_positions(raw/f"{sample}_positions.csv",meta["barcodes"])
        reserved=feature_split(meta["gene_ids"],meta["gene_names"])
        train=counts[:,~reserved].tocsr()
        keep,_=quality_control(train,meta["gene_names"][~reserved],xy["in_tissue"])
        fitted=fit_section(train[keep].tocsr(),xy["pixel_coordinates"][keep].astype(float),work/sample)
        studies[sample]=(counts,meta,xy,reserved,keep,fitted)
    result=[]
    reports={}
    for sample in SAMPLES:
        counts,meta,xy,reserved,keep,fitted=studies[sample]
        ref=read_annotations(raw,sample,meta["barcodes"][keep])
        held=counts[keep][:,reserved].tocsr()
        reports[sample],_,_=evaluate_section(fitted,held,ref)
        library=np.asarray(fitted["training_counts"].sum(1)).ravel()
        mobp=np.flatnonzero(meta["gene_names"][reserved]=="MOBP")
        assert len(mobp)==1
        marker=log_counts(held[:,mobp],library).toarray().ravel()
        scale=json.loads((raw/f"{sample}_scalefactors.json").read_text())["tissue_lowres_scalef"]
        positions=xy["pixel_coordinates"][keep].astype(float)*scale
        from scipy.spatial import cKDTree
        a=dict(sample=sample,reference=ref,marker_mobp=marker,xy=positions,umi=library,
               step=np.median(cKDTree(positions).query(positions,k=2)[0][:,1]),
               scores={k:r["10"] for k,r in reports[sample].items()},
               histology=raw/f"{sample}_histology.png")
        for key,r in fitted["records"].items():
            for kind in ("display","code","clusters_d10"):
                a[key+"_"+kind]=r[kind]
        result.append(a)
        np.savez_compressed(work/sample/"recomputed.npz",
                            **{k:v for k,v in a.items() if isinstance(v,np.ndarray)})
        print(sample,"complete:",len(ref),"retained spots",flush=True)
    (work/"scores.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result
