"""Optional reproduction of the signal study. Downloads only on explicit request."""
import os
os.environ["NUMBA_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import warnings
import umap
from scipy.spatial.distance import cdist
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
"""EEG and ECG: retain official EEG/ECG files and subject-disjoint subsets."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import butter, sosfiltfilt

DATA = None
BASE = {"eeg": "https://physionet.org/files/eegmmidb/1.0.0/",
        "ecg": "https://physionet.org/files/ptb-xl/1.0.3/"}
CHANNELS = ["FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
            "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6"]
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
DATA_POLICY = dict(eeg_subjects=36, eeg_subject_splits=[24, 6, 6], seed=33000,
    eeg_runs=[4, 8, 12], eeg_rate=160, eeg_epoch_start=.5, eeg_epoch_end=3.5,
    eeg_channels=CHANNELS, eeg_filter=[8., 30.], ecg_rate=100,
    ecg_counts=dict(train=1800, val=400, test=700), ecg_filter=[.5, 40.],
    filter_order=4, filter_implementation="scipy butter SOS, sosfiltfilt default odd padding",
    eeg_reference="Common average over the declared 21 selected channels",
    eeg_eligibility="All three selected runs must have 160 Hz and the required channels; incompatible selected subjects are recorded and omitted without replacement",
    selection="EEG fixed random subjects; ECG any mapped diagnostic superclass, then fixed random rows within official folds",
    ecg_annotation="Presence of a diagnostic SCP key, including likelihood 0 (unknown confidence); multilabel union, not a posterior probability")


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, expected=None):
    path = Path(path)
    download_url = url.replace("https://physionet.org/files/", "https://physionet-open.s3.amazonaws.com/", 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        for attempt in range(7):
            try:
                subprocess.run(["curl.exe" if os.name == "nt" else "curl", "--fail", "--location",
                    "--silent", "--show-error", "--connect-timeout", "20", "--max-time", "180",
                    "--speed-limit", "1000", "--speed-time", "30", "--continue-at", "-",
                    "--output", str(temporary), download_url], check=True, capture_output=True)
                if expected and checksum(temporary) != expected:
                    raise IOError("Published checksum mismatch")
                temporary.replace(path)
                break
            except Exception as error:
                print("Retry", path.name, attempt+1, str(error), flush=True)
                if attempt == 6:
                    raise
                time.sleep(1 + attempt*2)
    digest = checksum(path)
    if expected and digest != expected:
        raise ValueError("Published SHA-256 mismatch: " + str(path))
    return dict(url=url, download_url=download_url, bytes=path.stat().st_size,
                sha256=digest, published_sha256=expected)


def published_hashes(path):
    return {line.split(None, 1)[1].lstrip(" *").removeprefix("./"): line.split()[0]
            for line in Path(path).read_text().splitlines() if line.strip()}


def fixed_subjects():
    subjects = np.random.default_rng(DATA_POLICY["seed"]).permutation(np.arange(1, 110))[:36]
    return {split: np.sort(values).tolist() for split, values in
            zip(("train", "val", "test"), np.split(subjects, [24, 30]))}


def bandpass(x, rate, limits):
    sos = butter(DATA_POLICY["filter_order"], limits, btype="bandpass", fs=rate, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def prepare_eeg(files):
    import mne
    raw = DATA / "raw/eeg"
    hashes = published_hashes(raw / "SHA256SUMS.txt")
    subjects = fixed_subjects()
    names = [f"S{s:03d}/S{s:03d}R{run:02d}.edf"
             for split in subjects.values() for s in split for run in DATA_POLICY["eeg_runs"]]
    def download(name):
        return "eeg/"+name, fetch(BASE["eeg"]+name, raw/name, hashes[name])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j, (name, info) in enumerate(pool.map(download, names)):
            files[name] = info
            if j % 12 == 0:
                print("EEG source files", j+1, "/", len(names), flush=True)
    arrays, audit = {}, {}
    for split, ids in subjects.items():
        windows, labels, groups, runs, onsets = [], [], [], [], []
        excluded, subject_exclusions, retained = [], [], []
        for subject in ids:
            headers = [mne.io.read_raw_edf(raw / f"S{subject:03d}/S{subject:03d}R{run:02d}.edf",
                       preload=False, verbose="ERROR") for run in DATA_POLICY["eeg_runs"]]
            rates = [float(h.info["sfreq"]) for h in headers]
            available = [set(c.upper().rstrip(".") for c in h.ch_names) for h in headers]
            if rates != [160., 160., 160.] or any(not set(CHANNELS).issubset(c) for c in available):
                subject_exclusions.append(dict(subject=subject, rates=rates,
                                               reason="Incompatible rate or missing required channel"))
                continue
            retained.append(subject)
            for run in DATA_POLICY["eeg_runs"]:
                path = raw / f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"
                recording = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
                if recording.info["sfreq"] != DATA_POLICY["eeg_rate"]:
                    raise ValueError(f"Unexpected EEG sample rate for {path}")
                channel_lookup = {c.upper().rstrip("."): j for j, c in enumerate(recording.ch_names)}
                x = recording.get_data(picks=[channel_lookup[c] for c in CHANNELS])*1e6
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite EEG samples")
                x -= x.mean(0, keepdims=True)
                x = bandpass(x, 160, DATA_POLICY["eeg_filter"])
                for onset, duration, label in zip(recording.annotations.onset, recording.annotations.duration,
                                                  recording.annotations.description):
                    if label not in ("T1", "T2"):
                        continue
                    first = int(round((onset+.5)*160))
                    last = first+480
                    if duration < 3.5 or last > x.shape[1]:
                        excluded.append(dict(subject=subject, run=run, onset=float(onset), reason="Short task annotation or recording"))
                        continue
                    window = x[:, first:last]
                    if np.min(window.std(1)) <= 0:
                        raise ValueError("Flat EEG channel in selected trial")
                    windows.append(window.astype(np.float32))
                    labels.append(int(label == "T2"))
                    groups.append(subject)
                    runs.append(run)
                    onsets.append(onset)
        arrays[split+"_signals"] = np.stack(windows)
        arrays[split+"_labels"] = np.array(labels)
        arrays[split+"_subjects"] = np.array(groups)
        arrays[split+"_runs"] = np.array(runs)
        arrays[split+"_onsets"] = np.array(onsets)
        audit[split] = dict(subjects=retained, requested_subjects=ids, excluded_subjects=subject_exclusions,
                            trials=len(labels), left=int(np.sum(np.array(labels)==0)),
                            right=int(np.sum(labels)), excluded=excluded)
    arrays["channels"] = np.asarray(CHANNELS)
    arrays["fs"] = np.array(160)
    np.savez_compressed(DATA / "processed/eeg.npz", **arrays)
    print("EEG selected", audit, flush=True)
    return audit


def diagnostic_labels(codes, mapping):
    keys = ast.literal_eval(codes) if isinstance(codes, str) else codes
    present = {mapping[k] for k in keys if k in mapping}
    return np.array([c in present for c in CLASSES], dtype=int)


def select_ecg_rows(rows, mapping):
    eligible = [r for r in rows if diagnostic_labels(r["scp_codes"], mapping).any()]
    subsets = {}
    for j, (split, count) in enumerate(DATA_POLICY["ecg_counts"].items()):
        candidates = [r for r in eligible if (int(r["strat_fold"]) <= 8 if split == "train"
                       else int(r["strat_fold"]) == (9 if split == "val" else 10))]
        order = np.random.default_rng(DATA_POLICY["seed"]+j).permutation(len(candidates))[:count]
        subsets[split] = sorted([candidates[i] for i in order], key=lambda r: int(r["ecg_id"]))
    sets = [set(r["patient_id"] for r in values) for values in subsets.values()]
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i+1:])
    return subsets


def prepare_ecg(files):
    import wfdb
    raw = DATA / "raw/ecg"
    hashes = published_hashes(raw / "SHA256SUMS.txt")
    with (raw / "scp_statements.csv").open(newline="") as stream:
        mapping = {r[""]: r["diagnostic_class"] for r in csv.DictReader(stream)
                   if r["diagnostic"] == "1.0" and r["diagnostic_class"] in CLASSES}
    with (raw / "ptbxl_database.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    subsets = select_ecg_rows(rows, mapping)
    names = [r["filename_lr"]+extension for subset in subsets.values()
             for r in subset for extension in (".hea", ".dat")]
    def download(name):
        return "ecg/"+name, fetch(BASE["ecg"]+name, raw/name, hashes[name])
    with ThreadPoolExecutor(max_workers=12) as pool:
        for j, (name, info) in enumerate(pool.map(download, names)):
            files[name] = info
            if j % 500 == 0:
                print("ECG source files", j+1, "/", len(names), flush=True)
    arrays, audit = {}, {}
    for split, selected in subsets.items():
        signals, labels, subjects, indices, folds = [], [], [], [], []
        for row in selected:
            record = wfdb.rdrecord(str(raw / row["filename_lr"]))
            if record.fs != 100 or record.p_signal.shape != (1000, 12) or set(record.units) != {"mV"}:
                raise ValueError("Unexpected ECG dimensions or physical units")
            x = record.p_signal.T
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite selected ECG")
            signals.append(bandpass(x, 100, DATA_POLICY["ecg_filter"]).astype(np.float32))
            labels.append(diagnostic_labels(row["scp_codes"], mapping))
            subjects.append(float(row["patient_id"]))
            indices.append(int(row["ecg_id"]))
            folds.append(int(row["strat_fold"]))
        arrays[split+"_signals"] = np.stack(signals)
        arrays[split+"_labels"] = np.stack(labels)
        arrays[split+"_subjects"] = np.array(subjects)
        arrays[split+"_ids"] = np.array(indices)
        arrays[split+"_folds"] = np.array(folds)
        audit[split] = dict(records=len(selected), patients=len(set(subjects)),
                            positive_counts=np.sum(labels, axis=0).tolist(),
                            multilabel_records=int(np.sum(np.sum(labels, axis=1)>1)))
    arrays["channels"] = np.asarray(record.sig_name)
    arrays["classes"] = np.asarray(CLASSES)
    arrays["fs"] = np.array(100)
    np.savez_compressed(DATA / "processed/ecg.npz", **arrays)
    (DATA / "processed/ecg_selection.json").write_text(json.dumps(subsets, indent=2))
    print("ECG selected", audit, flush=True)
    return dict(source_records=len(rows), eligible_records=sum(diagnostic_labels(r["scp_codes"], mapping).any() for r in rows), splits=audit)


def prepare():
    (DATA / "processed").mkdir(parents=True, exist_ok=True)
    files = {}
    for sample in BASE:
        for name in (["SHA256SUMS.txt"] if sample == "eeg" else
                     ["SHA256SUMS.txt", "ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "ptbxl_v103_changelog.txt"]):
            print("Source metadata", sample, name, flush=True)
            files[sample+"/"+name] = fetch(BASE[sample]+name, DATA / "raw" / sample / name)
        if sample == "ecg":
            hashes = published_hashes(DATA / "raw/ecg/SHA256SUMS.txt")
            for name in ("ptbxl_database.csv", "scp_statements.csv"):
                assert checksum(DATA / "raw/ecg" / name) == hashes[name]
    audit = dict(eeg=prepare_eeg(files), ecg=prepare_ecg(files))
    manifest = dict(policy=DATA_POLICY, audit=audit, files=files,
                    preparation_sha256=checksum(Path(__file__)),
                    processed={p.name: dict(bytes=p.stat().st_size, sha256=checksum(p))
                               for p in sorted((DATA / "processed").glob("*"))})
    (DATA / "source_manifest.json").write_text(json.dumps(manifest, indent=2, default=int)+"\n")
    print("Source and subject audit saved", flush=True)


"""Fixed EEG/ECG descriptors in recorded physical units; no learned fitting."""
import numpy as np
from scipy.signal import welch

FEATURE_POLICY = dict(eeg_bands=[[8., 13.], [13., 30.]], covariance_shrinkage=.05,
    power_floor=1e-12, eeg_welch_samples=160, ecg_welch_samples=200,
    ecg_bands=[[.5, 5.], [5., 15.], [15., 40.]], ecg_wave_block=5,
)

def signals(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or not np.isfinite(x).all() or x.shape[-1] < 10:
        raise ValueError("Finite observations by channels by time required")
    return x


def powers(x, fs, length, bands):
    x = signals(x)
    frequency, density = welch(x, fs=fs, window="hann", nperseg=length,
        noverlap=length//2, detrend="constant", return_onesided=True,
        scaling="density", average="mean", axis=-1)
    step = frequency[1]-frequency[0]
    return np.stack([density[..., (frequency >= lo) & (frequency < hi)].sum(-1)*step
                     for lo, hi in bands], axis=-1)


def svec(matrix):
    a = np.asarray(matrix)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2] or not np.allclose(a, np.swapaxes(a, -1, -2)):
        raise ValueError("Symmetric square matrices required")
    row, col = np.triu_indices(a.shape[-1])
    return a[..., row, col]*np.where(row == col, 1., np.sqrt(2.))


def eeg_features(x):
    x = signals(x)
    centered = x-x.mean(-1, keepdims=True)
    covariance = centered @ np.swapaxes(centered, -1, -2)/(x.shape[-1]-1)
    c = x.shape[1]
    rho = FEATURE_POLICY["covariance_shrinkage"]
    ridge = np.trace(covariance, axis1=1, axis2=2)/c
    if np.any(ridge <= 0):
        raise ValueError("Nonzero EEG covariance required")
    regularized = (1-rho)*covariance+rho*ridge[:, None, None]*np.eye(c)
    values, vectors = np.linalg.eigh(regularized)
    if np.any(values <= 0):
        raise ValueError("Positive-definite shrinkage covariance required")
    # Input is in microvolts, so C/(1 microvolt squared) is dimensionless.
    logs = (vectors*np.log(values)[:, None, :]) @ np.swapaxes(vectors, -1, -2)
    band = np.log(powers(x, 160, FEATURE_POLICY["eeg_welch_samples"], FEATURE_POLICY["eeg_bands"])+FEATURE_POLICY["power_floor"])
    return {"Bandpower": band.reshape(len(x), -1), "LogCov": svec(logs)}


def ecg_features(x):
    x = signals(x)
    if x.shape[1:] != (12, 1000):
        raise ValueError("Ten-second, 12-lead, 100-Hz ECGs required")
    quantiles = np.moveaxis(np.quantile(x, [.05, .5, .95], axis=-1), 0, -1)
    rms = np.sqrt(np.mean(x*x, axis=-1))
    derivative = np.sqrt(np.mean((np.diff(x, axis=-1)*100)**2, axis=-1))
    spectral = np.log(powers(x, 100, FEATURE_POLICY["ecg_welch_samples"], FEATURE_POLICY["ecg_bands"])+FEATURE_POLICY["power_floor"])
    centered = x-x.mean(-1, keepdims=True)
    energy = np.sum(centered*centered, axis=-1)
    correlation = np.stack([np.divide(np.sum(centered[..., :-lag]*centered[..., lag:], axis=-1),
                            energy, out=np.zeros_like(energy), where=energy > 0) for lag in (20, 50)], axis=-1)
    descriptor = np.concatenate((quantiles, rms[..., None], derivative[..., None], spectral, correlation), axis=-1)
    return {"Waveform": x.reshape(len(x), 12, 200, 5).mean(-1).reshape(len(x), -1),
            "Descriptor": descriptor.reshape(len(x), -1)}


PRIMARY = dict(eeg="LogCov", ecg="Descriptor")
BASELINES = dict(eeg=("Bandpower", "LogCov"), ecg=("Waveform", "Descriptor"))
METHODS = ("PCA", "Diffusion", "UMAP")
SPEC=dict(pca_seed=33011,code_dimension=10,neighbors=20,umap_neighbors=30,
    umap_min_dist=.2,umap_epochs=400,umap_seed=33012,transform_seed=33013,
    probe_C=[.01,.1,1.],probe_iterations=3000,probe_tolerance=1e-7,
    bandwidth_neighbor=20,diffusion_alpha=1.,eigen_tolerance=1e-10,eigensolver_seed=32012)

def fit_feature(x, columnwise):
    x = np.asarray(x, dtype=float)
    mean = x.mean(0)
    if columnwise:
        scale = x.std(0)
        scale[scale == 0] = 1.
    else:
        scale = np.array(np.sqrt(np.mean(np.sum((x-mean)**2, axis=1))))
        if scale <= 0:
            raise ValueError("Nonconstant training features required")
    return (x-mean)/scale, dict(mean=mean, scale=scale)

def apply_feature(x, state):
    return (x-state["mean"])/state["scale"]

def persist(path, values):
    np.savez_compressed(path, **values)

def fit_geometry(features, sample, folder):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in BASELINES[sample]:
        training, state = fit_feature(features["train_"+name], name in ("Bandpower", "Descriptor"))
        persist(folder / ("feature_map_"+name+".npz"), state)
        arrays["train_"+name] = training
        for split in ("val", "test"):
            arrays[split+"_"+name] = apply_feature(features[split+"_"+name], state)
    x = arrays["train_"+PRIMARY[sample]]
    model = PCA(n_components=30, svd_solver="randomized", iterated_power=7,
                random_state=SPEC["pca_seed"]).fit(x)
    pca = dict(mean=model.mean_, basis=model.components_.T, explained=model.explained_variance_ratio_)
    persist(folder / "pca_model.npz", pca)
    for split in ("train", "val", "test"):
        arrays[split+"_input"] = (arrays[split+"_"+PRIMARY[sample]]-pca["mean"]) @ pca["basis"]
        arrays[split+"_PCA"] = arrays[split+"_input"][:, :10]
    x = arrays["train_input"]
    print(sample, "frozen diffusion fit", flush=True)
    z, state = diffusion_fit(x, 10)
    persist(folder / "diffusion_model.npz", state)
    arrays["train_Diffusion"] = z
    for split in ("val", "test"):
        arrays[split+"_Diffusion"] = diffusion_transform(arrays[split+"_input"], state)
    print(sample, "UMAP fits and transforms", flush=True)
    for dimension in (10, 2):
        model = umap.UMAP(n_components=dimension, n_neighbors=SPEC["umap_neighbors"],
            min_dist=SPEC["umap_min_dist"], n_epochs=SPEC["umap_epochs"], n_jobs=1,
            random_state=SPEC["umap_seed"], transform_seed=SPEC["transform_seed"])
        z = model.fit_transform(x)
        sparse.save_npz(folder / f"umap_graph_{dimension}.npz", model.graph_)
        if dimension == 10:
            frozen = model
            arrays["train_UMAP"] = z
            for split in ("val", "test"):
                arrays[split+"_UMAP"] = model.transform(arrays[split+"_input"])
        else:
            arrays["display_UMAP"] = z
    arrays["display_PCA"] = x[:, :2]
    arrays["display_Diffusion"] = arrays["train_Diffusion"][:, :2]
    for name in METHODS:
        arrays["display_neighbors_"+name] = neighbor_indices(arrays["display_"+name], 20)
    for name in BASELINES[sample]+METHODS:
        for split in ("test",):
            arrays[f"neighbors_{split}_{name}"] = cross_neighbors(arrays[split+"_"+name], arrays["train_"+name], 20)
    persist(folder / "geometry_arrays.npz", arrays)
    return arrays, frozen

def subject_balanced_accuracy(y, prediction, groups):
    scores = []
    for group in np.unique(groups):
        mask = groups == group
        if not all(np.any(y[mask] == c) for c in (0, 1)):
            raise ValueError("Both tasks required within each EEG assessment subject")
        scores.append(np.mean([np.mean(prediction[mask & (y == c)] == c) for c in (0, 1)]))
    return float(np.mean(scores)), np.array(scores)

def score(y, decision, groups, sample):
    if sample == "eeg":
        return subject_balanced_accuracy(y[:, 0], (decision[:, 0] >= 0).astype(int), groups)[0]
    if any(len(np.unique(y[:, j])) != 2 for j in range(5)):
        raise ValueError("Both annotation states required for every ECG AUROC")
    return float(roc_auc_score(y, decision, average="macro"))

def probe_decision(x, state):
    return ((x-state["mean"])/state["scale"]) @ state["coefficients"].T+state["intercepts"]

def fit_probe(x, y, val, vy, vgroups, sample):
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    train = (x-mean)/scale
    options, values = [], []
    for c in SPEC["probe_C"]:
        coefficients, intercepts = [], []
        for j in range(y.shape[1]):
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model = LogisticRegression(C=c, solver="lbfgs", class_weight="balanced",
                    max_iter=SPEC["probe_iterations"], tol=SPEC["probe_tolerance"]).fit(train, y[:, j])
            coefficients.append(model.coef_[0])
            intercepts.append(model.intercept_[0])
        state = dict(mean=mean, scale=scale, coefficients=np.stack(coefficients),
                     intercepts=np.array(intercepts), selected_C=np.array(c))
        options.append(state)
        values.append(score(vy, probe_decision(val, state), vgroups, sample))
    chosen = int(np.argmax(values))
    options[chosen]["validation_scores"] = np.array(values)
    return options[chosen]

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

def cross_neighbors(query, training, k=None):
    k = SPEC["neighbors"] if k is None else k
    if not 1 <= k <= len(training) or not np.isfinite(query).all() or not np.isfinite(training).all():
        raise ValueError("Finite matched feature dimensions and feasible neighbor count required.")
    return np.argsort(cdist(query, training, metric="sqeuclidean"), axis=1, kind="stable")[:, :k]

def neighbor_indices(x, k):
    x = np.asarray(x,dtype=float)
    if not isinstance(k, int) or not 1 <= k < len(x):
        raise ValueError("Neighbor count must lie between one and n-1.")
    distances = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]

def change(x, fs, sample, level):
    if level == 0:
        return x.copy()
    if sample == "ecg":
        lag = int(round(level * fs / 1000))
        assert 1000 * lag / fs == level
        # All twelve leads delayed equally, with the first sample extended at the left.
        return np.pad(x[..., :-lag], ((0, 0), (0, 0), (lag, 0)), mode="edge")
    a = x.astype(float)
    gain = np.sqrt(np.mean(a*a, axis=(1, 2))) * level
    a[:, :3] += gain[:, None, None] * np.sin(2*np.pi*20*np.arange(a.shape[-1])/fs)
    a -= a.mean(1, keepdims=True)
    return a.astype(np.float32)

def summarize(which, data, root, target, scores):
    """Export only what is needed by the selected display, plus the two chapter tables."""
    import csv
    parts, report, counts, examples, sweep = {}, {}, [], [], []
    for i, s in enumerate(["eeg","ecg"]):
        with np.load(data/"processed"/(s+".npz")) as d, np.load(root/s/"geometry_arrays.npz") as g:
            who=d["train_subjects"]
            y=d["train_labels"]
            for split in ("train","val","test"):
                counts.append([s,split,len(np.unique(d[split+"_subjects"])),len(d[split+"_subjects"])])
            if s=="eeg":
                _,ns=np.unique(who,return_counts=True)
                report["eeg"]={"subject_agreement_null":float(ns@(ns-1)/(len(who)*(len(who)-1))),"displays":{}}
                for m in ["PCA","Diffusion","UMAP"]:
                    nn=g["display_neighbors_"+m]
                    report["eeg"]["displays"][m]=dict(task_agreement=float(np.mean([(y[nn[y==v]]==v).mean() for v in (0,1)])),
                        subject_agreement=float((who[nn]==who[:,None]).mean()))
            else:
                z=g["display_Diffusion"]
                lo,hi=np.percentile(z,[1,99],axis=0)
                report["ecg"]=dict(MI=int(y[:,1].sum()),CD=int(y[:,3].sum()),
                    both=int((y[:,1]&y[:,3]).sum()),detail=int(((z>=lo)&(z<=hi)).all(1).sum()))
            if which==1:
                parts[s]=d["test_signals"][0,[8,12]] if not i else d["test_signals"][0,1]
            if which==2+i:
                parts["train_labels"]=y
                if i: parts["classes"]=d["classes"]
                else: parts["train_subjects"]=who
                for k in g.files:
                    if k.startswith("display_") and ("neighbors" not in k or not i):
                        parts[k]=g[k]
            if which==4:
                channel=8 if not i else 1
                freq=int(d["fs"])
                parts[s+"_fs"]=freq
                names=("Waveform","Descriptor") if i else ("Bandpower","LogCov")
                ids=np.stack([g["neighbors_test_"+k][0,:3] for k in names])
                ix=np.unique(ids)
                parts[s+"_training_indices"]=ix
                for k,row in zip(names,ids):
                    parts[s+"_neighbors_test_"+k]=np.searchsorted(ix,row)[None,:]
                for sp,indices in [("test",[0]),("train",ix)]:
                    parts[s+"_"+sp+"_traces"]=d[sp+"_signals"][indices,channel,:3*freq]
                    parts[s+"_"+sp+"_labels"]=d[sp+"_labels"][indices]
                    if not i: parts[s+"_"+sp+"_subjects"]=d[sp+"_subjects"][indices]
        r=scores[s]
        sweep.extend(r)
        for k in [row[2] for row in r if row[1]==0]:
            original=next(row[4] for row in r if row[1]==0 and row[2]==k)
            changed=next(row for row in r if row[1]==(.25 if not i else 40) and row[2]==k)
            examples.append([s,k,original,changed[4],changed[3]])
    for path,header,body in [
        ("table_30_1.csv","dataset,split,people,observations",counts),
        ("table_30_2.csv","dataset,representation,original,changed,R20",examples),
        ("sweep.csv","dataset,rms_ratio_or_delay_ms,representation,R20,SBA_or_macro_AUC",sweep)]:
        with (target/path).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(header.split(","))
            w.writerows(body)
    if parts:
        np.savez_compressed(target/"display.npz",**parts)
    details=dict(figure=f"30.{which}",measurements=report,
            sources=["https://physionet.org/content/eegmmidb/1.0.0/","https://physionet.org/content/ptb-xl/1.0.3/"],
            analysis="EEG sinusoid relative to trial RMS; ECG delay only (milliseconds); 20 training neighbors.",
            table_contrast="EEG 0.25; ECG 40 ms. Scores: subject-mean balanced accuracy and five-label macro-AUROC.",
            files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob("*") if p.suffix in (".npz",".csv")})
    (target/"experiment.json").write_text(json.dumps(details,indent=2)+"\n",encoding="utf-8",newline="\n")


def refit(which,target,processed_cache=None):
    """Full training and six test conditions; no download when a local cache is supplied."""
    global DATA, RESULTS
    DATA=target/"study" if processed_cache is None else Path(processed_cache)
    if processed_cache is None:
        prepare()
    RESULTS=target/"fitted"
    scores={}
    with threadpool_limits(limits=1):
        for s,levels in [("eeg",[0,.125,.25,.50,.75,1.]),("ecg",[0,10,20,40,80,120])]:
            folder=RESULTS/s
            get_features=eeg_features if s=="eeg" else ecg_features
            with np.load(DATA/"processed"/(s+".npz")) as f:
                features={}
                for split in ("train","val","test"):
                    for name,v in get_features(f[split+"_signals"]).items():
                        features[split+"_"+name]=v
                a,um=fit_geometry(features,s,folder)
                y,v=f["train_labels"],f["val_labels"]
                if s=="eeg": y,v=y[:,None],v[:,None]
                keys=(*BASELINES[s],"input",*METHODS)
                probes={k:fit_probe(a["train_"+k],y,a["val_"+k],v,f["val_subjects"],s) for k in keys}
                x=f["test_signals"]
                fs=int(f["fs"])
                people=f["test_subjects"]
                assert not np.intersect1d(people,np.r_[f["train_subjects"], f["val_subjects"]]).size
                trans={k:dict(np.load(folder/f"feature_map_{k}.npz")) for k in BASELINES[s]}
                pca=dict(np.load(folder/"pca_model.npz"))
                dm=dict(np.load(folder/"diffusion_model.npz"))
                allfits={}
                for level in levels:
                    q=get_features(change(x,fs,s,level))
                    codes={k:apply_feature(q[k],trans[k]) for k in BASELINES[s]}
                    h=(codes[PRIMARY[s]]-pca["mean"])@pca["basis"]
                    codes.update(input=h,PCA=h[:,:10],Diffusion=diffusion_transform(h,dm),UMAP=um.transform(h))
                    for k in keys:
                        nn=cross_neighbors(codes[k],a["train_"+k],20)
                        allfits[level,k]=nn,probe_decision(codes[k],probes[k])
                yt=f["test_labels"]
                if s=="eeg": yt=yt[:,None]
                scores[s]=[]
                for (level,k),(nn,g) in allfits.items():
                    clean=allfits[0,k][0]
                    r=float((clean[:,:,None]==nn[:,None,:]).any(2).mean())
                    scores[s].append([s,level,k,r,score(yt,g,people,s)])
    summarize(which,DATA,RESULTS,target,scores)
