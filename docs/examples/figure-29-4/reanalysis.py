"""Download official MedMNIST+ archives and preserve label-blind image samples."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import re
import urllib.request
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs/refit"
RECORD = "https://zenodo.org/records/10519652/files/"
SOURCE = dict(
    pathmnist=dict(md5="55aa9c1e0525abe5a6b9d8343a507616", channels=3,
        labels=["Adipose", "Background", "Debris", "Lymphocytes", "Mucus", "Muscle", "Normal mucosa", "Stroma", "Tumor epithelium"],
        short_labels=["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"],
        source_counts=dict(train=89996, val=10004, test=7180), doi="10.1371/journal.pmed.1002730"),
    octmnist=dict(md5="e229e9440236b774d9f0dfef9d07bdaf", channels=1,
        labels=["Choroidal neovascularization", "Diabetic macular edema", "Drusen", "Normal"],
        short_labels=["CNV", "DME", "Drusen", "Normal"],
        source_counts=dict(train=97477, val=10832, test=1000), doi="10.1016/j.cell.2018.02.010"))
SIZES = dict(train=2000, val=600, test=1000)
SEED = 32000


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        for attempt in range(12):
            offset = temporary.stat().st_size if temporary.exists() else 0
            headers = {"User-Agent": "Book-reproducibility/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=240) as source:
                content_range = source.headers.get("Content-Range")
                if content_range:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if match is None or int(match[1]) != offset:
                        raise ValueError("Unexpected HTTP range response: " + str(content_range))
                    expected = int(match[3])
                elif offset:
                    raise ValueError("Server did not honor the resume range; partial file retained.")
                else:
                    expected = int(source.headers["Content-Length"]) if source.headers.get("Content-Length") else None
                with temporary.open("ab" if offset else "wb") as out:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
            if expected is None or temporary.stat().st_size == expected:
                break
            if temporary.stat().st_size > expected:
                raise ValueError("Downloaded more bytes than the server declared.")
            print("Resuming incomplete transfer", path.name, temporary.stat().st_size, "of", expected, flush=True)
        else:
            raise ValueError("Incomplete download after twelve attempts.")
        temporary.replace(path)
    return dict(url=url, bytes=path.stat().st_size, sha256=checksum(path))


def select_unique(images, count, seed, earlier=None):
    """Use image bytes and source row IDs only, never annotation values."""
    if count < 1:
        raise ValueError("Positive requested subset size required.")
    seen = set() if earlier is None else set(earlier)
    selected, digests, rejected = [], [], []
    for index in np.random.default_rng(seed).permutation(len(images)):
        digest = hashlib.sha256(images[index].tobytes()).hexdigest()
        if digest in seen:
            rejected.append(int(index))
            continue
        selected.append(int(index))
        digests.append(digest)
        seen.add(digest)
        if len(selected) == count:
            break
    order = np.argsort(selected)
    return np.asarray(selected, dtype=int)[order], np.asarray(digests)[order], seen, np.asarray(rejected, dtype=int)


def prepare():
    raw, processed = DATA / "raw", DATA / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / "source_manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    files = {}
    for filename, url in (
        ("medmnist_info.py.txt", "https://raw.githubusercontent.com/MedMNIST/MedMNIST/main/medmnist/info.py"),
        ("medmnist_plus.md", "https://raw.githubusercontent.com/MedMNIST/MedMNIST/main/on_medmnist_plus.md")):
        files[filename] = fetch(url, raw / filename)
    audit = {}
    for sample, specification in SOURCE.items():
        name = sample + "_64.npz"
        print("Fetching", name, flush=True)
        if (raw / name).exists() and not zipfile.is_zipfile(raw / name):
            target = raw / (name + ".partial")
            if target.exists() or (raw / name).resolve().parent != raw.resolve():
                raise ValueError("Cannot safely resume the incomplete archive.")
            (raw / name).rename(target)
        files[name] = fetch(RECORD + name + "?download=1", raw / name)
        if checksum(raw / name, "md5") != specification["md5"]:
            raise ValueError("Published MD5 mismatch: " + name)
        files[name]["published_md5"] = specification["md5"]
        arrays, seen, counts = {}, set(), {}
        with np.load(raw / name) as f:
            for j, split in enumerate(SIZES):
                images = f[split + "_images"]
                if len(images) != specification["source_counts"][split] or images.shape[1:3] != (64, 64):
                    raise ValueError("Unexpected source dimensions.")
                rows, hashes, seen, rejected = select_unique(images, SIZES[split], SEED + j, seen)
                arrays[split + "_images"] = images[rows]
                arrays[split + "_rows"] = rows
                arrays[split + "_hashes"] = hashes
                arrays[split + "_rejected_duplicates"] = rejected
                # Labels are retrieved only after the row selection is final.
                arrays[split + "_labels"] = f[split + "_labels"][rows].reshape(-1)
                counts[split] = dict(source=len(images), selected=len(rows), duplicate_candidates_rejected=len(rejected))
                del images
        path = processed / f"{sample}_selected.npz"
        np.savez_compressed(path, **arrays)
        audit[sample] = dict(splits=counts, selected_sha256=checksum(path),
            patient_identifiers_available=False, slide_identifiers_available=False,
            independence="Official splits retained. Exact selected-image duplicates excluded; patient/slide disjointness cannot be independently audited from released NPZ files.")
        print(sample, json.dumps(counts), flush=True)
    manifest = dict(retrieved_utc=old.get("retrieved_utc", datetime.now(timezone.utc).isoformat()),
        source="MedMNIST+ 64-pixel release, Zenodo record 10519652", files=files,
        metadata=SOURCE, license="CC BY 4.0 as specified by the official dataset metadata",
        preprocessing="PathMNIST: original 224-pixel patches resized to 64. OCTMNIST: source images center-cropped to their short edge, then resized to 64.",
        subset=dict(requested=SIZES, seed=SEED, selection="Labels excluded; fixed permutation and exact-image duplicate rejection"),
        restriction="Research and education only; no clinical diagnostic use is established.")
    if old:
        for key in SOURCE:
            name = key + "_64.npz"
            if old["files"][name]["sha256"] != files[name]["sha256"]:
                raise ValueError("Source archive has changed.")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (processed / "selection_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


"""Auditable image features and a frozen official ResNet-18 checkpoint.

Preparation is separate from fitting. The frozen feature cache is verified
against image, checkpoint, code and preprocessing hashes before offline use.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import numpy as np
from PIL import Image


CHECKPOINT_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
CHECKPOINT = DATA / "raw/resnet18-f37072fd.pth"
FEATURE_POLICY = dict(image_size=64, coarse_pixels=16, gray_coefficients=[.299, .587, .114],
    cells=8, orientations=9, block_cells=2, block_step=1, hog_clip=.2, hog_epsilon=1e-5,
    histogram="Unsigned angles, linear orientation voting, hard spatial cells; L2-Hys blocks",
    cnn="torchvision ResNet-18, IMAGENET1K_V1, avgpool output, no fine-tuning",
    cnn_resize=224, cnn_interpolation="PIL bilinear", cnn_crop="None beyond source preprocessing",
    cnn_mean=[.485, .456, .406], cnn_sd=[.229, .224, .225], batch_size=32, threads=2,
    path_red_gain=1.10, path_blue_gain=.90, path_offset=.03,
    oct_contrast=.80, oct_noise_sd=.015, noise_seed=32002,
    perturbation="Controlled appearance changes, not calibrated biological or acquisition models")


def unit_images(images):
    x = np.asarray(images)
    if x.dtype == np.uint8:
        x = x.astype(np.float64) / 255
    else:
        x = x.astype(np.float64)
    if x.ndim == 3:
        x = x[..., None]
    if x.ndim != 4 or x.shape[1:3] != (64, 64) or x.shape[3] not in (1, 3):
        raise ValueError("Use 64 by 64 grayscale or RGB images.")
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Finite intensities in [0,1] required.")
    return x


def perturb(images, sample):
    x = unit_images(images).copy()
    if sample == "pathmnist":
        x *= np.array([FEATURE_POLICY["path_red_gain"], 1., FEATURE_POLICY["path_blue_gain"]])
        x += FEATURE_POLICY["path_offset"]
    elif sample == "octmnist":
        x = .5 + FEATURE_POLICY["oct_contrast"] * (x - .5)
        x += np.random.default_rng(FEATURE_POLICY["noise_seed"]).normal(0, FEATURE_POLICY["oct_noise_sd"], x.shape)
    else:
        raise ValueError("Unknown sample.")
    # Quantize once so every feature pipeline sees exactly the same perturbed image.
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def coarse_pixels(images):
    x = unit_images(images)
    return x.reshape(len(x), 16, 4, 16, 4, x.shape[-1]).mean((2, 4)).reshape(len(x), -1)


def gradient_features(images):
    """A specified HOG-style descriptor, not a new learned segmentation method."""
    x = unit_images(images)
    gray = x[..., 0] if x.shape[-1] == 1 else x @ np.asarray(FEATURE_POLICY["gray_coefficients"])
    gy, gx = np.gradient(gray, axis=(1, 2))
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi) * 9 / np.pi
    low = np.floor(angle).astype(int) % 9
    fraction = angle - np.floor(angle)
    cell = np.broadcast_to((np.arange(64)[:, None] // 8 * 8 + np.arange(64)[None, :] // 8), (len(x), 64, 64))
    sample = np.broadcast_to(np.arange(len(x))[:, None, None], cell.shape)
    histogram = np.zeros((len(x), 64, 9))
    np.add.at(histogram, (sample.ravel(), cell.ravel(), low.ravel()), (magnitude * (1 - fraction)).ravel())
    np.add.at(histogram, (sample.ravel(), cell.ravel(), ((low + 1) % 9).ravel()), (magnitude * fraction).ravel())
    histogram = histogram.reshape(len(x), 8, 8, 9)
    blocks = []
    eps = FEATURE_POLICY["hog_epsilon"]
    for row in range(7):
        for col in range(7):
            block = histogram[:, row:row+2, col:col+2].reshape(len(x), -1)
            block = block / np.sqrt(np.sum(block*block, axis=1, keepdims=True) + eps**2)
            block = np.minimum(block, FEATURE_POLICY["hog_clip"])
            block = block / np.sqrt(np.sum(block*block, axis=1, keepdims=True) + eps**2)
            blocks.append(block)
    moments = np.column_stack((x.mean((1, 2)), x.std((1, 2))))
    return np.column_stack(blocks + [moments])


def cnn_features(images, model):
    import torch
    x = unit_images(images)
    output = []
    for start in range(0, len(x), FEATURE_POLICY["batch_size"]):
        tensors = []
        for image in x[start:start + FEATURE_POLICY["batch_size"]]:
            image = np.round(image * 255).astype(np.uint8)
            image = image[..., 0] if image.shape[-1] == 1 else image
            image = Image.fromarray(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            array = np.array(image, dtype=np.float32) / 255
            array = (array - np.array(FEATURE_POLICY["cnn_mean"], dtype=np.float32)) / np.array(FEATURE_POLICY["cnn_sd"], dtype=np.float32)
            tensors.append(array.transpose(2, 0, 1))
        batch = torch.from_numpy(np.stack(tensors))
        with torch.inference_mode():
            output.append(model(batch).cpu().numpy().astype(np.float64))
    return np.vstack(output)


def make_model():
    import torch
    from torchvision.models import resnet18
    torch.set_num_threads(FEATURE_POLICY["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(32001)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def extract():
    record = fetch(CHECKPOINT_URL, CHECKPOINT)
    if not record["sha256"].startswith("f37072fd"):
        raise ValueError("Official checkpoint hash prefix mismatch.")
    model = make_model()
    manifest = dict(checkpoint=record, policy=FEATURE_POLICY, source_sha256=checksum(__file__),
        versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "pillow")}, samples={})
    for sample in SOURCE:
        selected = DATA / "processed" / f"{sample}_selected.npz"
        path = DATA / "processed" / f"{sample}_features.npz"
        features = {}
        with np.load(selected) as data:
            for split in ("train", "val", "test"):
                print(sample, split, "feature extraction", flush=True)
                images = data[split + "_images"]
                for name, fn in (("Pixels", coarse_pixels), ("Gradient", gradient_features)):
                    features[split + "_" + name] = fn(images)
                features[split + "_CNN"] = cnn_features(images, model)
                if split == "test":
                    changed = perturb(images, sample)
                    features["perturbed_images"] = changed
                    features["perturbed_Pixels"] = coarse_pixels(changed)
                    features["perturbed_Gradient"] = gradient_features(changed)
                    features["perturbed_CNN"] = cnn_features(changed, model)
        np.savez_compressed(path, **features)
        manifest["samples"][sample] = dict(selected_sha256=checksum(selected), features_sha256=checksum(path),
            dimensions={name: list(value.shape) for name, value in features.items()})
    (DATA / "processed/feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Frozen feature archive complete.", flush=True)


def verify_cache():
    manifest = json.loads((DATA / "processed/feature_manifest.json").read_text())
    if manifest["source_sha256"] != checksum(__file__) or manifest["policy"] != FEATURE_POLICY:
        raise ValueError("Feature extraction source or policy changed; rerun imaging_features.py.")
    if checksum(CHECKPOINT) != manifest["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint changed.")
    for sample, value in manifest["samples"].items():
        for name, key in (("selected", "selected_sha256"), ("features", "features_sha256")):
            if checksum(DATA / "processed" / f"{sample}_{name}.npz") != value[key]:
                raise ValueError("Feature cache input or output changed.")
    return manifest


import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import importlib.metadata
import json
import warnings
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import umap




RESULTS = DATA / "results"
FEATURES = ("Pixels", "Gradient", "CNN")
PIPELINES = FEATURES + ("PCA", "Diffusion", "UMAP")
DISPLAY_METHODS = ("PCA", "Diffusion maps", "t-SNE", "UMAP")
FIGURES = ("imaging_source_tiles", "imaging_pathmnist", "imaging_octmnist",
           "imaging_neighbor_gallery", "imaging_evaluation")
SPEC = dict(input_pcs=30, code_dimension=10, seed=32010, pca_seed=32011,
    bandwidth_neighbor=20, diffusion_alpha=1., diffusion_time=1,
    eigen_tolerance=1e-10, eigensolver_seed=32012, neighbors=20,
    tsne_seed=32013, tsne_perplexity=30., tsne_iterations=1000,
    umap_seed=32014, transform_seed=32015, umap_neighbors=30,
    umap_min_dist=.2, umap_epochs=400, trust_neighbors=10,
    probe_C=[.01, .1, 1.], probe_iterations=2000, probe_tolerance=1e-6,
    probe_class_weights="balanced", ties="First maximum; C grid is ascending",
    label_policy="Only probes use training labels and validation labels; no geometry tuning with annotations",
    test_policy="No test-label access until all maps, validation choices and predictions are fixed",
    inference="Descriptive selected-image assessment, not independently verified patient-level performance")
STYLE = {"font.family": "DejaVu Sans", "font.size": 23, "axes.titlesize": 24,
         "axes.labelsize": 22, "xtick.labelsize": 18, "ytick.labelsize": 18,
         "legend.fontsize": 19, "pdf.fonttype": 42}
PALETTE = np.array(["#3178a6", "#b8882b", "#389476", "#b95766", "#8864a0",
                    "#bf713b", "#637b55", "#686f85", "#ab487f"])


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Finite feature matrix required.")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def fit_view(training_features):
    a = unit_rows(training_features)
    mean = a.mean(0)
    radius = np.sqrt(np.mean(np.sum((a-mean)**2, axis=1)))
    if radius <= 0:
        raise ValueError("Nonconstant training features required.")
    return (a-mean)/radius, dict(mean=mean, radius=np.array(radius))


def apply_view(features, state):
    return (unit_rows(features)-state["mean"])/state["radius"]


def fit_pca(x):
    model = PCA(n_components=SPEC["input_pcs"], svd_solver="randomized", iterated_power=7,
                random_state=SPEC["pca_seed"]).fit(x)
    return model.transform(x), dict(mean=model.mean_, basis=model.components_.T,
                                   explained=model.explained_variance_ratio_)


def apply_pca(x, state):
    return (x-state["mean"]) @ state["basis"]


# %% A frozen diffusion map with an explicit out-of-sample extension
def diffusion_fit(x, dimension=None):
    d = SPEC["code_dimension"] if dimension is None else dimension
    distance = cdist(x, x, metric="sqeuclidean")
    nearest = distance.copy()
    np.fill_diagonal(nearest, np.inf)
    radii = np.sqrt(np.partition(nearest, SPEC["bandwidth_neighbor"]-1, axis=1)[:, SPEC["bandwidth_neighbor"]-1])
    sigma = float(np.median(radii))
    if sigma <= 0:
        raise ValueError("Positive median neighbor bandwidth required.")
    kernel = np.exp(-distance/(2*sigma*sigma))
    if np.any(kernel == 0):
        raise ValueError("Unresolved Gaussian weights: do not silently prune or repair the graph.")
    q = kernel.sum(1)
    adjusted = kernel / (q[:, None]*q[None, :])**SPEC["diffusion_alpha"]
    degree = adjusted.sum(1)
    stationary = degree/degree.sum()
    symmetric = adjusted/np.sqrt(degree[:, None]*degree[None, :])
    values, vectors = eigsh(symmetric, k=d+1, which="LA", tol=SPEC["eigen_tolerance"],
                           v0=np.random.default_rng(SPEC["eigensolver_seed"]).normal(size=len(x)))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    signs = np.sign(vectors[np.abs(vectors).argmax(0), np.arange(d+1)])
    vectors *= np.where(signs == 0, 1, signs)
    residuals = np.linalg.norm(symmetric @ vectors-vectors*values, axis=0)
    if np.min(values[1:]) <= 1e-10 or not np.isclose(values[0], 1, atol=1e-8):
        raise ValueError("Unresolved positive nonconstant diffusion modes.")
    psi = vectors[:, 1:]/np.sqrt(stationary[:, None])
    code = psi*values[1:]
    state = dict(training=x, sigma=np.array(sigma), kernel=kernel, q=q, degree=degree,
        stationary=stationary, eigenvalues=values, eigenvectors=vectors,
        psi=psi, residuals=residuals, alpha=np.array(SPEC["diffusion_alpha"]))
    return code, state


def diffusion_transform(x, state):
    kernel = np.exp(-cdist(x, state["training"], metric="sqeuclidean")/(2*float(state["sigma"])**2))
    q = kernel.sum(1)
    adjusted = kernel/(q[:, None]*state["q"][None, :])**float(state["alpha"])
    degree = adjusted.sum(1)
    if np.any(degree <= 0):
        raise ValueError("Out-of-sample transition row has zero mass.")
    # At diffusion time one, lambda * psi(x) equals the transition-weighted psi.
    return (adjusted/degree[:, None]) @ state["psi"]


def persist(path, data):
    np.savez_compressed(path, **data)


def cross_neighbors(query, training, k=None):
    k = SPEC["neighbors"] if k is None else k
    if not 1 <= k <= len(training) or not np.isfinite(query).all() or not np.isfinite(training).all():
        raise ValueError("Finite matched feature dimensions and feasible neighbor count required.")
    return np.argsort(cdist(query, training, metric="sqeuclidean"), axis=1, kind="stable")[:, :k]


def fit_geometry(feature_arrays, folder):
    """No labels or raw annotation dictionaries enter this fitting boundary."""
    folder.mkdir(parents=True, exist_ok=True)
    arrays, states = {}, {}
    for feature in FEATURES:
        train, state = fit_view(feature_arrays["train_"+feature])
        states[feature] = state
        arrays["train_"+feature] = train
        for split in ("val", "test", "perturbed"):
            arrays[split+"_"+feature] = apply_view(feature_arrays[split+"_"+feature], state)
        persist(folder / f"feature_map_{feature}.npz", state)
    h, pca = fit_pca(arrays["train_CNN"])
    persist(folder / "pca_map.npz", pca)
    for split in ("train", "val", "test", "perturbed"):
        arrays[split+"_input"] = h if split == "train" else apply_pca(arrays[split+"_CNN"], pca)
        arrays[split+"_PCA"] = arrays[split+"_input"][:, :SPEC["code_dimension"]]
    print(folder.name, "diffusion fit", flush=True)
    z, diffusion = diffusion_fit(h)
    arrays["train_Diffusion"] = z
    persist(folder / "diffusion_model.npz", diffusion)
    for split in ("val", "test", "perturbed"):
        arrays[split+"_Diffusion"] = diffusion_transform(arrays[split+"_input"], diffusion)
    print(folder.name, "UMAP fit and frozen transforms", flush=True)
    model = umap.UMAP(n_components=SPEC["code_dimension"], n_neighbors=SPEC["umap_neighbors"],
        min_dist=SPEC["umap_min_dist"], n_epochs=SPEC["umap_epochs"], random_state=SPEC["umap_seed"],
        transform_seed=SPEC["transform_seed"], n_jobs=1)
    arrays["train_UMAP"] = model.fit_transform(h)
    sparse.save_npz(folder / "umap_graph.npz", model.graph_)
    for split in ("val", "test", "perturbed"):
        arrays[split+"_UMAP"] = model.transform(arrays[split+"_input"])
    arrays["display_0"] = h[:, :2]
    arrays["display_1"] = arrays["train_Diffusion"][:, :2]
    print(folder.name, "t-SNE exploratory fit", flush=True)
    arrays["display_2"] = TSNE(n_components=2, perplexity=SPEC["tsne_perplexity"],
        learning_rate="auto", init="pca", max_iter=SPEC["tsne_iterations"],
        random_state=SPEC["tsne_seed"], n_jobs=1).fit_transform(h)
    display_model = umap.UMAP(n_components=2, n_neighbors=SPEC["umap_neighbors"],
        min_dist=SPEC["umap_min_dist"], n_epochs=SPEC["umap_epochs"], random_state=SPEC["umap_seed"],
        transform_seed=SPEC["transform_seed"], n_jobs=1)
    arrays["display_3"] = display_model.fit_transform(h)
    sparse.save_npz(folder / "umap_display_graph.npz", display_model.graph_)
    for j in range(4):
        arrays[f"display_neighbors_{j}"] = nearest(arrays[f"display_{j}"], arrays[f"display_{j}"], SPEC["neighbors"], True)
    for pipeline in PIPELINES:
        for split in ("test", "perturbed"):
            arrays[f"neighbors_{split}_{pipeline}"] = cross_neighbors(arrays[split+"_"+pipeline], arrays["train_"+pipeline])
    persist(folder / "geometry_arrays.npz", arrays)
    return arrays


# %% Supervised probes with validation-only regularization choices
def balanced_recall(labels, prediction, classes):
    labels, prediction = np.asarray(labels), np.asarray(prediction)
    if labels.shape != prediction.shape or any(np.sum(labels == c) == 0 for c in classes):
        raise ValueError("Matched labels and nonempty assessment classes required.")
    return float(np.mean([np.mean(prediction[labels == c] == c) for c in classes]))


def probe_predict(x, state):
    scores = ((x-state["mean"])/state["scale"]) @ state["coefficients"].T + state["intercepts"]
    return state["classes"][scores.argmax(1)]


def fit_probe(training, validation, train_labels, val_labels):
    mean = training.mean(0)
    sd = training.std(0)
    scale = np.where(sd > 1e-12, sd, 1.)
    train, val = (training-mean)/scale, (validation-mean)/scale
    classes = np.unique(train_labels)
    candidates, scores = [], []
    for c in SPEC["probe_C"]:
        model = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs",
            max_iter=SPEC["probe_iterations"], tol=SPEC["probe_tolerance"], random_state=SPEC["seed"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(train, train_labels)
        state = dict(mean=mean, scale=scale, coefficients=model.coef_, intercepts=model.intercept_,
            classes=model.classes_, C=np.array(c), iterations=model.n_iter_)
        candidates.append(state)
        scores.append(balanced_recall(val_labels, probe_predict(validation, state), classes))
    chosen = int(np.argmax(scores))
    state = candidates[chosen]
    state["validation_scores"] = np.array(scores)
    return state


def fit_probes(arrays, train_labels, val_labels, folder):
    output = {}
    for name in PIPELINES:
        print(folder.name, "probe", name, flush=True)
        state = fit_probe(arrays["train_"+name], arrays["val_"+name], train_labels, val_labels)
        persist(folder / f"probe_{name}.npz", state)
        for split in ("test", "perturbed"):
            output[split+"_"+name] = probe_predict(arrays[split+"_"+name], state)
    persist(folder / "probe_predictions.npz", output)
    return output


# %% Descriptive assessment after fitting and selection are complete
def balanced_neighbor_agreement(labels, neighbors):
    labels = np.asarray(labels)
    score = np.mean(labels[neighbors] == labels[:, None], axis=1)
    return float(np.mean([score[labels == c].mean() for c in np.unique(labels)]))


def retention(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Matched neighbor-index matrices required.")
    return float(np.mean([len(set(x).intersection(y))/len(x) for x, y in zip(a, b)]))


def evaluate(arrays, predictions, training_labels, test_labels, folder):
    classes = np.unique(training_labels)
    report = dict(prediction={}, displays={})
    for name in PIPELINES:
        with np.load(folder / f"probe_{name}.npz") as f:
            state = dict(f)
        clean, changed = predictions["test_"+name], predictions["perturbed_"+name]
        report["prediction"][name] = dict(
            clean=balanced_recall(test_labels, clean, classes),
            perturbed=balanced_recall(test_labels, changed, classes),
            retention=retention(arrays["neighbors_test_"+name], arrays["neighbors_perturbed_"+name]),
            selected_C=float(state["C"]), validation_scores=state["validation_scores"].tolist(),
            per_class_recall=[float(np.mean(clean[test_labels == c] == c)) for c in classes])
    for j, method in enumerate(DISPLAY_METHODS):
        report["displays"][method] = dict(
            trustworthiness=float(trustworthiness(arrays["train_input"], arrays[f"display_{j}"], n_neighbors=SPEC["trust_neighbors"])),
            balanced_neighbor_agreement=balanced_neighbor_agreement(training_labels, arrays[f"display_neighbors_{j}"]))
    return report


from sklearn.metrics import balanced_accuracy_score
ARCHIVE = RESULTS
SETS = tuple(SOURCE)
CODES = ('CNN', 'input', 'PCA', 'Diffusion', 'UMAP')
def nearest(x, library, k=20, exclude_self=False):
    dist = cdist(x, library, metric="sqeuclidean")
    if exclude_self:
        np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1, kind="stable")[:, :k]


def overlap(a, b):
    assert a.shape == b.shape
    return np.mean((a[:, :, None] == b[:, None, :]).any(axis=-1)).item()


def probe30(data, images):
    # Follow the book's training-only rescaling and validation tie rule.
    x = data["train_input"]
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1e-12, sd, 1.)
    def transform(split):
        return (data[split + "_input"] - mu) / sd
    models, scores = [], []
    for c in SPEC["probe_C"]:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs",
                                 max_iter=SPEC["probe_iterations"], tol=SPEC["probe_tolerance"],
                                 random_state=SPEC["seed"])
        clf.fit(transform("train"), images["train_labels"].ravel())
        assert np.max(clf.n_iter_) < SPEC["probe_iterations"]
        models.append(clf)
        scores.append(balanced_accuracy_score(images["val_labels"].ravel(),
                                              clf.predict(transform("val"))))
    chosen = models[np.argmax(scores)]
    pred = [chosen.predict(transform(split)) for split in ("test", "perturbed")]
    return dict(C=chosen.C, validation=scores,
                accuracy=[balanced_accuracy_score(images["test_labels"].ravel(), y) for y in pred])


def measure(sample):
    directory = ARCHIVE / sample
    old = json.loads((ARCHIVE / "analysis_results.json").read_text())[sample]
    with np.load(directory / "geometry_arrays.npz") as geo, \
            np.load(DATA / "processed" / (sample + "_selected.npz")) as imgs:
        h = geo["train_input"]
        assert h.shape == (2000, 30)
        assert np.array_equal(geo["train_PCA"], h[:, :10])
        assert np.array_equal(geo["display_0"], h[:, :2])
        ref = nearest(h, h, 10, True)
        displays = []
        for j in range(4):
            v = geo[f"display_{j}"]
            ids = nearest(v, v, 10, True)
            displays.append(dict(Q10=overlap(ref, ids), span=np.ptp(v, axis=0).tolist()))
        result = dict(displays=displays, baseline=probe30(geo, imgs),
                      query=int(imgs["test_rows"][0]), count=len(imgs["test_rows"]))
        neighbors = {}
        for name in CODES:
            library = geo["train_" + name]
            pair = []
            for split in ("test", "perturbed"):
                if name == "input":
                    idx = nearest(geo[split + "_input"], library)
                else:
                    idx = geo[f"neighbors_{split}_{name}"]
                    assert np.array_equal(idx[:1], nearest(geo[f"{split}_{name}"][:1], library))
                assert idx.shape == (result["count"], 20)
                pair.append(idx)
            neighbors[name] = pair
        for name, (clean, altered) in neighbors.items():
            r = overlap(clean, altered)
            if name != "input":
                assert np.isclose(r, old["prediction"][name]["retention"])
            result[name] = dict(Q20=overlap(neighbors["input"][0], clean), R20=r,
                                top4=clean[0, :4].tolist(),
                                hits20=int(np.isin(clean[0], neighbors["input"][0][0]).sum()))
        return result


def export_data(j,target,r):
    parts={}
    for i,s in enumerate(SETS):
        if j in (2,3) and j!=2+i:
            continue
        with np.load(DATA/"processed"/(s+"_selected.npz")) as imgs, np.load(ARCHIVE/s/"geometry_arrays.npz") as g:
            lab=imgs["train_labels"].ravel()
            if j==1:
                ids=[int(np.flatnonzero(lab==k)[0]) for k in range(len(SOURCE[s]["labels"]))]
                parts[s+"_images"]=imgs["train_images"][ids]
                parts[s+"_rows"]=imgs["train_rows"][ids]
            if j in (2,3):
                parts["labels"]=lab
                parts["input"]=g["train_input"]
                parts["rows"]=imgs["train_rows"]
                for m in range(4):
                    parts[f"display_{m}"]=g[f"display_{m}"]
            if j==4:
                ids=np.unique([r[s][name]["top4"] for name in CODES])
                parts[s+"_query"]=imgs["test_images"][0]
                parts[s+"_ids"]=ids
                parts[s+"_rows"]=imgs["train_rows"][ids]
                parts[s+"_images"]=imgs["train_images"][ids]
            if j==5:
                parts[s+"_queries"]=imgs["test_rows"]
                parts[s+"_library"]=imgs["train_rows"]
                # Only the 30-PC reference is missing from the stored neighbor arrays.
                from scipy.spatial.distance import cdist
                d=cdist(g["test_input"],g["train_input"],metric="sqeuclidean")
                parts[s+"_ref"]=np.argsort(d,axis=1,kind="stable")[:,:20]
                for name in CODES[2:]:
                    for split in ("test","perturbed"):
                        parts[s+"_"+split+"_"+name]=g["neighbors_"+split+"_"+name]
    np.savez_compressed(target/"display.npz",**parts)


def refit(number, target):
    global DATA, ARCHIVE, RESULTS, CHECKPOINT
    DATA = target / "study"
    ARCHIVE = RESULTS = DATA / "results"
    CHECKPOINT = DATA / "raw/resnet18-f37072fd.pth"
    prepare()
    extract()
    verify_cache()
    RESULTS.mkdir(parents=True,exist_ok=True)
    report = {}
    with threadpool_limits(limits=1):
        for s in SETS:
            with np.load(DATA / "processed" / f"{s}_features.npz") as f:
                arrays = fit_geometry(f,RESULTS/s)
            with np.load(DATA / "processed" / f"{s}_selected.npz") as f:
                preds = fit_probes(arrays,f["train_labels"],f["val_labels"],RESULTS/s)
                report[s] = evaluate(arrays,preds,f["train_labels"],f["test_labels"],RESULTS/s)
        (RESULTS/"analysis_results.json").write_text(json.dumps(report,indent=2))
        r = {s:measure(s) for s in SETS}
    (target/"refitted_scores.json").write_text(json.dumps(r,indent=2))
    export_data(number,target,r)
    return r
