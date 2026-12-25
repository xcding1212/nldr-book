"""Optional source-to-figure reproduction for Electronic Health Records."""
import os
os.environ["NUMBA_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import warnings
import umap
from umap import UMAP
from scipy.spatial.distance import cdist
from scipy import sparse
from scipy.sparse import load_npz
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.manifold import trustworthiness
from threadpoolctl import threadpool_limits
"""Public, versioned EHR sources; never downloads credentialed MIMIC data."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time
import zipfile
import csv
import sys
import numpy as np
import pandas as pd

DATA = None
UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
MIMIC_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"
CONTENT_CATS = ["age", "max_glu_serum", "A1Cresult", "metformin", "insulin", "change", "diabetesMed"]
CODE_FIELDS = ["diag_1", "diag_2", "diag_3"]
PROCESS_NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
               "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
PROCESS_CATS = ["admission_type_id", "admission_source_id", "medical_specialty"]
FEATURE_COLUMNS = CONTENT_CATS+CODE_FIELDS+PROCESS_NUM+PROCESS_CATS
LABS = [(50983, "Sodium", "mEq/L"), (50971, "Potassium", "mEq/L"),
        (50902, "Chloride", "mEq/L"), (50882, "Bicarbonate", "mEq/L"),
        (50931, "Glucose", "mg/dL"), (51006, "Urea nitrogen", "mg/dL"),
        (51222, "Hemoglobin", "g/dL"), (51301, "White cells", "K/uL"),
        (51265, "Platelets", "K/uL"), (50813, "Lactate", "mmol/L")]
TARGET_ITEM = 50912
DATA_POLICY = dict(seed=34000, diabetes_patient_fractions=[.7, .15, .15],
    diabetes_counts=dict(train=2000, val=600, test=1000),
    diabetes_excluded_dispositions=[11, 13, 14, 19, 20, 21],
    diabetes_target="Recorded readmission <30 days versus >30 or NO; not complete outcome ascertainment",
    diabetes_cutoff="Discharge-level encounter summary, not admission-time forecasting",
    mimic_version="2.2 demo only", mimic_patient_fractions=[.6, .2, .2],
    mimic_index="Earliest available hospital admission within each patient, not first lifetime admission",
    window_hours=12, max_hours=48, minimum_variables=3, input_labs=LABS,
    target_item=TARGET_ITEM, target_units="mg/dL", target_role="Withheld same-window creatinine reconstruction, not future prediction",
    availability="Chart time within window and max(charttime, storetime) <= cutoff; missing storetime falls back to charttime",
    units="Listed units; mmol/L and mEq/L are numerically equivalent only for the four declared monovalent electrolytes",
    thinning_keep=.5, thinning_seed=34001,
    thinning="Input laboratory events only, no change to target measurements, cohort, cutoffs or training fits")


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix+".partial")
        for attempt in range(6):
            try:
                result = subprocess.run(["curl.exe" if os.name == "nt" else "curl",
                    "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "20",
                    "--max-time", "180", "--speed-limit", "1000", "--speed-time", "30",
                    "--continue-at", "-", "--output", str(temporary), url], capture_output=True, text=True)
                if result.returncode:
                    raise IOError(result.stderr)
                if expected and checksum(temporary) != expected:
                    raise IOError("Published checksum mismatch")
                temporary.replace(path)
                break
            except Exception as error:
                print("Retry", path.name, attempt+1, str(error)[:200], flush=True)
                if attempt == 5:
                    raise
                time.sleep(2*(attempt+1))
    digest = checksum(path)
    if expected and digest != expected:
        raise ValueError("Published SHA-256 mismatch: "+str(path))
    return dict(url=url, bytes=path.stat().st_size, sha256=digest, published_sha256=expected)


def download():
    raw = DATA / "raw"
    files = {"diabetes/source.zip": fetch(UCI_URL, raw / "diabetes/source.zip")}
    with zipfile.ZipFile(raw / "diabetes/source.zip") as archive:
        for short in ("diabetic_data.csv", "IDS_mapping.csv"):
            members = [n for n in archive.namelist() if Path(n).name == short]
            assert len(members) == 1
            target = raw / "diabetes" / short
            content = archive.read(members[0])
            if not target.exists():
                target.write_bytes(content)
            assert target.read_bytes() == content
            files["diabetes/"+short] = dict(url=UCI_URL, member=members[0], bytes=target.stat().st_size,
                                              sha256=checksum(target), published_sha256=None)
    files["mimic/SHA256SUMS.txt"] = fetch(MIMIC_URL+"SHA256SUMS.txt", raw / "mimic/SHA256SUMS.txt")
    for line in (raw / "mimic/SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(None, 1)
        name = name.lstrip(" *").removeprefix("./")
        if name == "SHA256SUMS.txt":
            continue
        target = (raw / "mimic" / name).resolve()
        if not target.is_relative_to((raw / "mimic").resolve()):
            raise ValueError("Unsafe source path")
        print("Source", name, flush=True)
        files["mimic/"+name] = fetch(MIMIC_URL+name, target, digest)
    (DATA / "download_manifest.json").write_text(json.dumps(files, indent=2)+"\n")
    return files


def assign_patients(ids, first, second, seed):
    ids = np.sort(np.unique(np.asarray(ids)))
    order = np.random.default_rng(seed).permutation(ids)
    a, b = int(np.floor(first*len(ids))), int(np.floor((first+second)*len(ids)))
    return {s: np.sort(v) for s, v in zip(("train", "val", "test"), np.split(order, [a, b]))}


def expired_or_hospice(path):
    result, active = [], False
    with Path(path).open(newline="") as stream:
        for row in csv.reader(stream):
            if row and row[0] == "discharge_disposition_id":
                active = True
                continue
            if row and row[0] == "admission_source_id":
                break
            if active and len(row) >= 2 and row[0].isdigit() and any(x in row[1].lower() for x in ("expired", "hospice")):
                result.append(int(row[0]))
    return sorted(result)


def prepare_diabetes():
    raw = DATA / "raw/diabetes"
    frame = pd.read_csv(raw / "diabetic_data.csv", dtype=str, keep_default_na=False)
    frame["source_row"] = np.arange(len(frame))
    excluded = expired_or_hospice(raw / "IDS_mapping.csv")
    assert excluded == DATA_POLICY["diabetes_excluded_dispositions"]
    disposition = frame["discharge_disposition_id"].astype(int)
    eligible = frame.loc[~disposition.isin(excluded) & frame["readmitted"].isin(["<30", ">30", "NO"])].copy()
    groups = assign_patients(eligible["patient_nbr"].astype(np.int64), .7, .15, DATA_POLICY["seed"])
    arrays, audit = {}, {}
    for j, (split, count) in enumerate(DATA_POLICY["diabetes_counts"].items()):
        candidate = eligible.loc[eligible["patient_nbr"].astype(np.int64).isin(groups[split])]
        order = np.random.default_rng(DATA_POLICY["seed"]+10+j).permutation(len(candidate))[:count]
        selected = candidate.iloc[order].sort_values("encounter_id", key=lambda s: s.astype(np.int64))
        assert len(selected) == count
        selected.to_csv(DATA / "processed" / ("diabetes_"+split+".csv"), index=False)
        arrays[split+"_subjects"] = selected["patient_nbr"].to_numpy(dtype=np.int64)
        arrays[split+"_ids"] = selected["encounter_id"].to_numpy(dtype=np.int64)
        arrays[split+"_y"] = (selected["readmitted"] == "<30").to_numpy(dtype=int)
        arrays[split+"_care"] = selected["num_lab_procedures"].to_numpy(dtype=float)
        arrays[split+"_source_rows"] = selected["source_row"].to_numpy(dtype=int)
        audit[split] = dict(encounters=len(selected), patients=selected["patient_nbr"].nunique(),
                            readmission_positive=int(arrays[split+"_y"].sum()))
    np.savez_compressed(DATA / "processed/diabetes.npz", **arrays)
    (DATA / "processed/diabetes_patient_assignment.json").write_text(json.dumps({s: v.tolist() for s, v in groups.items()}, indent=2))
    print("Diabetes subsets", audit, flush=True)
    return dict(source_encounters=len(frame), eligible_encounters=len(eligible),
                excluded_disposition_counts=disposition[disposition.isin(excluded)].value_counts().to_dict(), splits=audit)


def summarize_labs(events, endpoint):
    values = np.full(10, np.nan)
    counts = np.zeros(10, dtype=int)
    gaps = np.full(10, 12.)
    for j, (item, _, _) in enumerate(LABS):
        rows = events.loc[events["itemid"] == item]
        if len(rows):
            values[j] = rows["valuenum"].median()
            counts[j] = len(rows)
            gaps[j] = endpoint-rows["chart_hour"].max()
    return values, counts, gaps


def window_events(events, start, endpoint):
    return events.loc[(events["chart_hour"] >= start) & (events["chart_hour"] < endpoint)
                      & (events["available_hour"] <= endpoint)]


def prepare_mimic():
    raw = DATA / "raw/mimic/hosp"
    admissions = pd.read_csv(raw / "admissions.csv.gz", parse_dates=["admittime", "dischtime"])
    index = admissions.sort_values(["subject_id", "admittime", "hadm_id"]).drop_duplicates("subject_id")
    source_ids = pd.read_csv(DATA / "raw/mimic/demo_subject_id.csv")["subject_id"].to_numpy()
    assert len(source_ids) == 100 and set(index["subject_id"]) == set(source_ids)
    assignment = assign_patients(source_ids, .6, .2, DATA_POLICY["seed"])
    table = pd.read_csv(raw / "labevents.csv.gz", usecols=["labevent_id", "subject_id", "hadm_id", "itemid",
        "charttime", "storetime", "valuenum", "valueuom"], low_memory=False)
    initial_rows = len(table)
    table = table.loc[table["itemid"].isin([v[0] for v in LABS]+[TARGET_ITEM])].copy()
    table = table.merge(index[["subject_id", "hadm_id", "admittime", "dischtime"]],
                        on=["subject_id", "hadm_id"], validate="many_to_one")
    table["charttime"] = pd.to_datetime(table["charttime"], errors="coerce")
    table["storetime"] = pd.to_datetime(table["storetime"], errors="coerce")
    missing_store = int(table["storetime"].isna().sum())
    table["available"] = pd.concat((table["charttime"], table["storetime"].fillna(table["charttime"])), axis=1).max(axis=1)
    table["chart_hour"] = (table["charttime"]-table["admittime"]).dt.total_seconds()/3600
    table["available_hour"] = (table["available"]-table["admittime"]).dt.total_seconds()/3600
    table["valuenum"] = pd.to_numeric(table["valuenum"], errors="coerce")
    table["valueuom"] = table["valueuom"].fillna("").str.strip()
    units = {item: {unit.lower()} for item, _, unit in LABS}
    for item in (50983, 50971, 50902, 50882):
        units[item].add("mmol/l")
    units[TARGET_ITEM] = {"mg/dl"}
    valid_units = np.array([u.lower() in units[int(i)] for i, u in zip(table["itemid"], table["valueuom"])])
    numeric = np.isfinite(table["valuenum"]) & (table["valuenum"] >= 0)
    rejected_units = table.loc[~valid_units, ["itemid", "valueuom"]].value_counts().reset_index(name="rows").to_dict("records")
    table = table.loc[valid_units & numeric & table["chart_hour"].between(0, 48, inclusive="left")].copy()
    table = table.sort_values(["subject_id", "chart_hour", "itemid", "labevent_id"])
    assert table["labevent_id"].is_unique
    input_mask = table["itemid"] != TARGET_ITEM
    table["thinning_keep"] = True
    table.loc[input_mask, "thinning_keep"] = np.random.default_rng(DATA_POLICY["thinning_seed"]).random(input_mask.sum()) < .5
    table[["labevent_id", "subject_id", "hadm_id", "itemid", "chart_hour", "available_hour", "valuenum", "valueuom", "thinning_keep"]].to_csv(DATA / "processed/mimic_events.csv", index=False)
    records, excluded = [], []
    for row in index.itertuples():
        patient = table.loc[table["subject_id"] == row.subject_id]
        length = (row.dischtime-row.admittime).total_seconds()/3600
        for window in range(4):
            start, end = 12*window, 12*(window+1)
            if end > length:
                excluded.append(dict(subject=int(row.subject_id), window=window, reason="Window extends beyond admission"))
                continue
            events = window_events(patient, start, end)
            v, n, g = summarize_labs(events, end)
            if np.isfinite(v).sum() < DATA_POLICY["minimum_variables"]:
                excluded.append(dict(subject=int(row.subject_id), window=window, reason="Fewer than three observed input variables"))
                continue
            tv, tn, tg = summarize_labs(events.loc[events["thinning_keep"]], end)
            target = events.loc[events["itemid"] == TARGET_ITEM, "valuenum"]
            split = next(s for s, ids in assignment.items() if row.subject_id in ids)
            records.append(dict(subject=int(row.subject_id), hadm=int(row.hadm_id), window=window,
                endpoint=end, split=split, values=v, counts=n, gaps=g, thin_values=tv, thin_counts=tn,
                thin_gaps=tg, y=float(target.median()) if len(target) else np.nan, target_count=len(target)))
    keys = ["values", "counts", "gaps", "thin_values", "thin_counts", "thin_gaps"]
    arrays = {k: np.stack([r[k] for r in records]) for k in keys}
    arrays.update({k: np.asarray([r[k] for r in records]) for k in ("subject", "hadm", "window", "endpoint", "split", "y", "target_count")})
    arrays["lab_names"] = np.asarray([v[1] for v in LABS])
    arrays["lab_units"] = np.asarray([v[2] for v in LABS])
    np.savez_compressed(DATA / "processed/mimic.npz", **arrays)
    (DATA / "processed/mimic_patient_assignment.json").write_text(json.dumps({s: v.tolist() for s, v in assignment.items()}, indent=2))
    audit = {s: dict(windows=int(np.sum(arrays["split"] == s)),
                    patients=int(len(np.unique(arrays["subject"][arrays["split"] == s]))),
                    targets=int(np.sum(np.isfinite(arrays["y"][arrays["split"] == s])))) for s in assignment}
    print("MIMIC subsets", audit, flush=True)
    return dict(source_patients=len(source_ids), source_admissions=len(admissions), index_admissions=len(index),
                source_lab_rows=initial_rows, eligible_event_rows=len(table), missing_storetime_fallbacks=missing_store,
                rejected_units=rejected_units, exclusions=excluded, splits=audit)


def prepare():
    (DATA / "processed").mkdir(parents=True, exist_ok=True)
    files = json.loads((DATA / "download_manifest.json").read_text())
    for name, entry in files.items():
        assert checksum(DATA / "raw" / name) == entry["sha256"], name
    audit = dict(diabetes=prepare_diabetes(), mimic=prepare_mimic())
    manifest = dict(policy=DATA_POLICY, files=files, audit=audit, preparation_sha256=checksum(Path(__file__)),
                    processed={p.name: dict(bytes=p.stat().st_size, sha256=checksum(p))
                               for p in sorted((DATA / "processed").glob("*"))})
    (DATA / "source_manifest.json").write_text(json.dumps(manifest, indent=2, default=int)+"\n")
    print("Verified source manifest saved", flush=True)


"""Training-only encodings and explicitly weighted EHR feature blocks."""
from collections import Counter
import numpy as np
import pandas as pd

FEATURE_POLICY = dict(category_minimum=5, code_minimum_documents=5, maximum_codes=200,
    tfidf="Raw code count times smoothed log IDF, then row L2; empty known-code bag stays zero",
    missing="Empty string and ?; None additionally denotes unmeasured A1C/glucose, not a normal value",
    categorical="Training observed mode; rare/unseen values map to reserved OTHER",
    clinical="Equal total-energy categorical and diagnosis-code blocks; not purified physiology",
    process="Equal total-energy numeric/missingness and admission/specialty categorical blocks",
    gamma=1., gamma_grid=[0., .5, 1., 2.],
    mimic="Log1p laboratory medians, observed-training median imputation/centering and observed-training SD; masks, log counts, within-window gaps",
    patient_attributes="Patient and record IDs are never features; race and gender are not in the fitted feature list")


def fit_block(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Finite feature matrix required")
    mean = x.mean(0)
    radius = float(np.sqrt(np.mean(np.sum((x-mean)**2, axis=1))))
    if radius == 0:
        radius = 1.
    state = dict(mean=mean, radius=radius)
    return (x-mean)/radius, state


def apply_block(x, state):
    return (np.asarray(x)-np.asarray(state["mean"]))/state["radius"]


def fit_columns(x):
    x = np.asarray(x, dtype=float)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    return dict(mean=mean, scale=scale)


def apply_columns(x, state):
    return (np.asarray(x)-np.asarray(state["mean"]))/np.asarray(state["scale"])


def missing(series, name):
    s = series.astype(str).str.strip()
    return s.isin(["", "?"]+(["None"] if name in ("A1Cresult", "max_glu_serum") else []))


def fit_categories(frame, names):
    state = {}
    for name in names:
        observed = frame.loc[~missing(frame[name], name), name].astype(str)
        counts = observed.value_counts()
        mode = sorted(counts.index, key=lambda s: (-int(counts[s]), s))[0] if len(counts) else "__NO_SUPPORT__"
        vocabulary = sorted(counts.index[counts >= FEATURE_POLICY["category_minimum"]].tolist())
        vocabulary = [v for v in vocabulary if v != "__OTHER__"]+["__OTHER__"]
        state[name] = dict(mode=mode, vocabulary=vocabulary)
    return state


def apply_categories(frame, state):
    blocks = []
    for name, rule in state.items():
        values = frame[name].astype(str).str.strip().copy()
        values.loc[missing(values, name)] = rule["mode"]
        vocabulary = rule["vocabulary"]
        values = values.where(values.isin(vocabulary), "__OTHER__")
        blocks.append(np.column_stack([(values == v).to_numpy(dtype=float) for v in vocabulary]))
    return np.column_stack(blocks)


def documents(frame):
    return [[str(v).strip() for v in row if str(v).strip() not in ("", "?")]
            for row in frame[CODE_FIELDS].itertuples(index=False, name=None)]


def fit_codes(docs):
    totals, df = Counter(), Counter()
    for row in docs:
        totals.update(row)
        df.update(set(row))
    eligible = [key for key in totals if df[key] >= FEATURE_POLICY["code_minimum_documents"]]
    chosen = sorted(eligible, key=lambda key: (-totals[key], key))[:FEATURE_POLICY["maximum_codes"]]
    vocabulary = sorted(chosen)
    if not vocabulary:
        raise ValueError("No supported training diagnosis codes")
    idf = np.array([1+np.log((1+len(docs))/(1+df[key])) for key in vocabulary])
    return dict(vocabulary=vocabulary, idf=idf, document_counts=np.array([df[k] for k in vocabulary]))


def apply_codes(docs, state):
    lookup = {s: j for j, s in enumerate(state["vocabulary"])}
    x = np.zeros((len(docs), len(lookup)))
    for i, row in enumerate(docs):
        for word, count in Counter(row).items():
            if word in lookup:
                x[i, lookup[word]] = count
    x *= np.asarray(state["idf"])
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def process_numeric(frame):
    x = frame[PROCESS_NUM].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Nonnegative recorded count/duration features required")
    masks = np.column_stack([missing(frame[name], name).to_numpy(dtype=float)
                             for name in ("max_glu_serum", "A1Cresult")])
    diagnosis_missing = np.mean(np.column_stack([missing(frame[name], name) for name in CODE_FIELDS]), axis=1)
    return np.column_stack((np.log1p(x), masks, diagnosis_missing))


def join_blocks(content, process, gamma=1.):
    if gamma < 0 or len(content) != len(process) or not np.isfinite(gamma):
        raise ValueError("Matched blocks and a finite nonnegative weight required")
    return np.column_stack((content, gamma*process))/np.sqrt(1+gamma*gamma)


def fit_diabetes(training):
    if set(training.columns) != set(FEATURE_COLUMNS):
        raise ValueError("Pass only declared feature columns, never identifiers or targets")
    state = dict(content_categories=fit_categories(training, CONTENT_CATS),
                 process_categories=fit_categories(training, PROCESS_CATS), codes=fit_codes(documents(training)))
    c1 = apply_categories(training, state["content_categories"])
    c2 = apply_codes(documents(training), state["codes"])
    _, state["content_cat_block"] = fit_block(c1)
    _, state["code_block"] = fit_block(c2)
    numeric = process_numeric(training)
    state["process_columns"] = fit_columns(numeric)
    _, state["process_numeric_block"] = fit_block(apply_columns(numeric, state["process_columns"]))
    _, state["process_cat_block"] = fit_block(apply_categories(training, state["process_categories"]))
    return state


def apply_diabetes(frame, state):
    c1 = apply_block(apply_categories(frame, state["content_categories"]), state["content_cat_block"])
    c2 = apply_block(apply_codes(documents(frame), state["codes"]), state["code_block"])
    content = np.column_stack((c1, c2))/np.sqrt(2.)
    p1 = apply_block(apply_columns(process_numeric(frame), state["process_columns"]), state["process_numeric_block"])
    p2 = apply_block(apply_categories(frame, state["process_categories"]), state["process_cat_block"])
    process = np.column_stack((p1, p2))/np.sqrt(2.)
    return dict(Content=content, Process=process, Joint=join_blocks(content, process, FEATURE_POLICY["gamma"]))


def mimic_values(values, state):
    x = np.log1p(np.asarray(values, dtype=float))
    x = np.where(np.isfinite(x), x, np.asarray(state["median"]))
    return (x-np.asarray(state["median"]))/np.asarray(state["sd"])


def mimic_process(values, counts, gaps):
    return np.column_stack((np.isfinite(values).astype(float), np.log1p(counts), np.asarray(gaps)/12.))


def fit_mimic(values, counts, gaps):
    x = np.log1p(np.asarray(values, dtype=float))
    if np.any(np.isfinite(x).sum(0) < 5):
        raise ValueError("Every declared laboratory needs at least five observed training windows")
    sd = np.nanstd(x, axis=0)
    sd[sd == 0] = 1.
    state = dict(median=np.nanmedian(x, axis=0), sd=sd,
                 observed_training=np.isfinite(x).sum(0))
    _, state["value_block"] = fit_block(mimic_values(values, state))
    raw = mimic_process(values, counts, gaps)
    state["process_columns"] = fit_columns(raw)
    _, state["process_block"] = fit_block(apply_columns(raw, state["process_columns"]))
    return state


def apply_mimic(values, counts, gaps, state):
    content = apply_block(mimic_values(values, state), state["value_block"])
    raw = mimic_process(values, counts, gaps)
    process = apply_block(apply_columns(raw, state["process_columns"]), state["process_block"])
    return dict(Content=content, Process=process, Joint=join_blocks(content, process, FEATURE_POLICY["gamma"]))


def serializable(x):
    if isinstance(x, dict):
        return {k: serializable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [serializable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    return x

BASELINES = ("Content", "Joint")
METHODS = ("PCA", "Diffusion", "UMAP")
PIPELINES = BASELINES+METHODS
FIGURES = ("ehr_observation_process", "ehr_diabetes", "ehr_mimic", "ehr_neighbor_profiles", "ehr_assessment")
SPEC = dict(seed=34020, pca_seed=34021, input_pcs=dict(diabetes=30, mimic=15), dimension=10,
    neighbors=15, umap_neighbors=dict(diabetes=30, mimic=15), umap_min_dist=.2, umap_epochs=400,
    umap_seed=34022, transform_seed=34023, logistic_C=[.01, .1, 1.], ridge_alpha=[.1, 1., 10., 100.],
    probe_iterations=3000, probe_tolerance=1e-7, bootstrap_replicates=500, bootstrap_seed=34040,
    inference="Conditional whole-patient resampling without refitting; MIMIC demo is not a clinical benchmark",
    diffusion=dict(alpha=1., time=1, bandwidth_neighbor=20, helper="Finite Gaussian operator"),
    tuning="Validation AUROC for encounters, observed-validation MSE for log1p creatinine; first best in ascending grid",
    geometry="Joint gamma=1; fixed geometry settings, no tuning by outcome-colored figures",
    test_policy="Both studies' selected probes and test predictions fixed before test outcomes are evaluated")
def persist(path, values):
    np.savez_compressed(path, **values)


# %% Training-only feature blocks and label-free compressed maps
def features_for(sample):
    arrays = {}
    if sample == "diabetes":
        frames = {s: pd.read_csv(DATA / "processed" / ("diabetes_"+s+".csv"),
            dtype=str, keep_default_na=False, usecols=FEATURE_COLUMNS) for s in ("train", "val", "test")}
        state = fit_diabetes(frames["train"])
        for split, frame in frames.items():
            arrays.update({split+"_"+k: v for k, v in apply_diabetes(frame, state).items()})
    else:
        with np.load(DATA / "processed/mimic.npz") as d:
            training = d["split"] == "train"
            state = fit_mimic(d["values"][training], d["counts"][training], d["gaps"][training])
            for split in ("train", "val", "test"):
                mask = d["split"] == split
                arrays.update({split+"_"+k: v for k, v in
                    apply_mimic(d["values"][mask], d["counts"][mask], d["gaps"][mask], state).items()})
            mask = d["split"] == "test"
            arrays.update({"thin_"+k: v for k, v in
                apply_mimic(d["thin_values"][mask], d["thin_counts"][mask], d["thin_gaps"][mask], state).items()})
    return arrays, state


def fit_geometry(arrays, sample, folder):
    folder.mkdir(parents=True, exist_ok=True)
    splits = ("train", "val", "test", "thin") if sample == "mimic" else ("train", "val", "test")
    x = arrays["train_Joint"]
    n_components = SPEC["input_pcs"][sample]
    model = PCA(n_components=n_components, svd_solver="randomized", iterated_power=7,
                random_state=SPEC["pca_seed"]).fit(x)
    state = dict(mean=model.mean_, basis=model.components_.T, explained=model.explained_variance_ratio_)
    persist(folder / "pca_model.npz", state)
    for split in splits:
        arrays[split+"_input"] = (arrays[split+"_Joint"]-state["mean"]) @ state["basis"]
        arrays[split+"_PCA"] = arrays[split+"_input"][:, :10]
    x = arrays["train_input"]
    print(sample, "diffusion fit", flush=True)
    z, dm = diffusion_fit(x, 10)
    arrays["train_Diffusion"] = z
    persist(folder / "diffusion_model.npz", dm)
    for split in splits[1:]:
        arrays[split+"_Diffusion"] = diffusion_transform(arrays[split+"_input"], dm)
    print(sample, "UMAP fits and transforms", flush=True)
    for dim in (10, 2):
        model = umap.UMAP(n_components=dim, n_neighbors=SPEC["umap_neighbors"][sample],
            min_dist=SPEC["umap_min_dist"], n_epochs=SPEC["umap_epochs"], n_jobs=1,
            random_state=SPEC["umap_seed"], transform_seed=SPEC["transform_seed"])
        z = model.fit_transform(x)
        sparse.save_npz(folder / f"umap_graph_{dim}.npz", model.graph_)
        if dim == 10:
            arrays["train_UMAP"] = z
            for split in splits[1:]:
                arrays[split+"_UMAP"] = model.transform(arrays[split+"_input"])
        else:
            arrays["display_UMAP"] = z
    arrays["display_PCA"] = x[:, :2]
    arrays["display_Diffusion"] = arrays["train_Diffusion"][:, :2]
    for name in METHODS:
        arrays["display_neighbors_"+name] = neighbor_indices(arrays["display_"+name], SPEC["neighbors"])
    for name in PIPELINES:
        for split in splits[2:]:
            arrays[f"neighbors_{split}_{name}"] = cross_neighbors(arrays[split+"_"+name], arrays["train_"+name], SPEC["neighbors"])
    persist(folder / "geometry_arrays.npz", arrays)
    return arrays


# %% Distinct supervised tasks and fixed-fit patient-bootstrap intervals
def fit_probe(x, y, validation, vy, sample):
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    sx, sv = (x-center)/scale, (validation-center)/scale
    mask, vm = np.isfinite(y), np.isfinite(vy)
    candidates = SPEC["logistic_C"] if sample == "diabetes" else SPEC["ridge_alpha"]
    choices, scores = [], []
    if sample == "mimic":
        target_sd = float(np.std(y[mask]))
        if target_sd <= 0:
            raise ValueError("Nonconstant observed training target required")
    else:
        target_sd = 1.
    for penalty in candidates:
        if sample == "diabetes":
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model = LogisticRegression(C=penalty, solver="lbfgs", class_weight="balanced",
                    max_iter=SPEC["probe_iterations"], tol=SPEC["probe_tolerance"]).fit(sx[mask], y[mask])
            coef, intercept = model.coef_[0], model.intercept_[0]
        else:
            model = Ridge(alpha=penalty, solver="cholesky").fit(sx[mask], y[mask])
            coef, intercept = model.coef_, model.intercept_
        prediction = sv @ coef+intercept
        value = float(roc_auc_score(vy[vm], prediction[vm])) if sample == "diabetes" else -float(np.mean((prediction[vm]-vy[vm])**2))
        choices.append(dict(mean=center, scale=scale, coefficients=coef, intercept=np.array(intercept),
                            penalty=np.array(penalty), target_sd=np.array(target_sd)))
        scores.append(value)
    index = int(np.argmax(scores))
    choices[index]["validation_scores"] = np.array(scores)
    return choices[index]


def probe_predict(x, state):
    return ((x-state["mean"])/state["scale"]) @ state["coefficients"]+state["intercept"]


def score(y, prediction, sample, target_sd=1.):
    finite = np.isfinite(y)
    if not finite.any():
        return np.nan
    y, prediction = y[finite], prediction[finite]
    if sample == "diabetes":
        return float(roc_auc_score(y, prediction)) if len(np.unique(y)) == 2 else np.nan
    return float(np.sqrt(np.mean((y-prediction)**2))/target_sd)


def bootstrap(y, predictions, groups, sample, target_sd):
    ids = np.unique(groups)
    draws = np.random.default_rng(SPEC["bootstrap_seed"]).integers(0, len(ids), (SPEC["bootstrap_replicates"], len(ids)))
    rows = [np.flatnonzero(groups == s) for s in ids]
    values = []
    for draw in draws:
        index = np.concatenate([rows[j] for j in draw])
        values.append([score(y[index], p[index], sample, target_sd) for p in predictions])
    values = np.asarray(values)
    return np.nanquantile(values, [.025, .975], axis=0).T, values, draws


def outcome_arrays(sample):
    """Call for training/validation at fitting; test annotations enter assessment only."""
    if sample == "diabetes":
        with np.load(DATA / "processed/diabetes.npz") as d:
            return {s: (d[s+"_y"].astype(float), d[s+"_subjects"], d[s+"_care"]) for s in ("train", "val", "test")}
    with np.load(DATA / "processed/mimic.npz") as d:
        return {s: (np.log1p(d["y"][d["split"] == s]), d["subject"][d["split"] == s],
                    d["counts"][d["split"] == s].sum(1)) for s in ("train", "val", "test")}


def fit_outcomes(arrays, sample, folder):
    # Only training and validation target rows enter fitting or selection.
    if sample == "diabetes":
        with np.load(DATA / "processed/diabetes.npz") as d:
            y, vy = d["train_y"].astype(float), d["val_y"].astype(float)
    else:
        with np.load(DATA / "processed/mimic.npz") as d:
            y = np.log1p(d["y"][d["split"] == "train"])
            vy = np.log1p(d["y"][d["split"] == "val"])
    for name in PIPELINES:
        state = fit_probe(arrays["train_"+name], y, arrays["val_"+name], vy, sample)
        state["test_prediction"] = probe_predict(arrays["test_"+name], state)
        if sample == "mimic":
            state["thin_prediction"] = probe_predict(arrays["thin_"+name], state)
        persist(folder / ("probe_"+name+".npz"), state)


def retention(first, second):
    return float(np.mean([len(set(a).intersection(b))/first.shape[1] for a, b in zip(first, second)]))


def assess(sample, arrays):
    annotations = outcome_arrays(sample)
    y, groups, care = annotations["test"]
    train_y, train_groups, train_care = annotations["train"]
    folder = RESULTS / sample
    report = dict(pipelines={}, displays={}, test_patients=len(np.unique(groups)),
        test_records=len(y), assessed_targets=int(np.isfinite(y).sum()),
        umap_graph_components={str(dim): int(connected_components(sparse.load_npz(folder / f"umap_graph_{dim}.npz"), directed=False)[0]) for dim in (2, 10)})
    for name in PIPELINES:
        with np.load(folder / ("probe_"+name+".npz")) as p:
            predictions = [p["test_prediction"]]
            if sample == "mimic":
                predictions.append(p["thin_prediction"])
            intervals, replications, draws = bootstrap(y, predictions, groups, sample, float(p["target_sd"]))
            info = dict(original=score(y, predictions[0], sample, float(p["target_sd"])),
                intervals=intervals.tolist(), selected_penalty=float(p["penalty"]),
                valid_bootstrap=np.isfinite(replications).sum(0).tolist())
            if sample == "diabetes":
                info["average_precision"] = float(average_precision_score(y, predictions[0]))
            else:
                info["thinned"] = score(y, predictions[1], sample, float(p["target_sd"]))
                info["retention"] = retention(arrays["neighbors_test_"+name], arrays["neighbors_thin_"+name])
            report["pipelines"][name] = info
            persist(folder / ("bootstrap_"+name+".npz"), dict(scores=replications, group_draws=draws, groups=np.unique(groups)))
    for name in METHODS:
        report["displays"][name] = dict(trustworthiness=float(trustworthiness(arrays["train_input"], arrays["display_"+name], n_neighbors=10)),
            care_neighbor_difference=float(np.mean(np.abs(np.log1p(train_care[arrays["display_neighbors_"+name]])-np.log1p(train_care[:, None])))))
    if sample == "diabetes":
        report["prevalence"] = float(y.mean())
        reference = arrays["neighbors_test_Joint"]
        weights = {}
        for gamma in FEATURE_POLICY["gamma_grid"]:
            train = join_blocks(arrays["train_Content"], arrays["train_Process"], gamma)
            query = join_blocks(arrays["test_Content"], arrays["test_Process"], gamma)
            neighbors = cross_neighbors(query, train, SPEC["neighbors"])
            weights[str(gamma)] = retention(reference, neighbors)
            arrays["weight_neighbors_"+str(gamma)] = neighbors
        report["gamma_retention"] = weights
    else:
        sd = np.std(train_y[np.isfinite(train_y)])
        report["training_mean_nrmse"] = score(y, np.full(len(y), np.nanmean(train_y)), sample, sd)
    persist(folder / "geometry_arrays.npz", arrays)
    return report, annotations


# %% Point clouds with separate clinical and care-process colorings

SPEC.update(code_dimension=10,bandwidth_neighbor=20,diffusion_alpha=1.,eigen_tolerance=1e-10,eigensolver_seed=32012)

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

S=SPEC
K=S["neighbors"]
STEPS=[1.,.8,.6,.5,.4,.2]
SEEDS=[DATA_POLICY["thinning_seed"],*range(34101,34130)]
NAMES=["Content","Joint","input",*METHODS]


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def compare_input(s,g):
    d=outcome_arrays(s)
    a,b,y=[d[k][0] for k in ("train","val","test")]
    p=fit_probe(g["train_input"],a,g["val_input"],b,s)
    pred=probe_predict(g["test_input"],p)
    val=score(y,pred,s,float(p["target_sd"]))
    extra=average_precision_score(y,pred) if s=="diabetes" else None
    print(s,"PCA input score / AP:",val,extra)
    np.savez_compressed(OUT/f"{s}_input_probe.npz",**p,predictions=pred)
    (OUT/f"{s}_baseline.json").write_text(json.dumps(dict(dimension=g["train_input"].shape[1],
        score=val,average_precision=extra),indent=2))
    for name in METHODS:
        z=g["display_"+name]
        print(s,name,np.round(np.percentile(z,[0,1,50,99,100],axis=0),5).tolist())
    print(s,"training count and target",np.percentile(d["train"][2],[0,25,50,75,100]),np.nanpercentile(a,[0,25,50,75,100]),np.isfinite(a).sum())
    return p


def weighting():
    g=load(ARCH/"diabetes/geometry_arrays.npz")
    compare_input("diabetes",g)
    rows=[]
    alln=[]
    ref=g["neighbors_test_Joint"]
    c,p=[cdist(g["test_"+k],g["train_"+k],"sqeuclidean") for k in ("Content","Process")]
    for v in np.round(np.linspace(0,2,41),2):
        if v in (0.,.5,1.,2.):
            tr,ts=(join_blocks(g[k+"_Content"],g[k+"_Process"],v) for k in ["train","test"])
            nn=cross_neighbors(ts,tr,K)
            np.testing.assert_array_equal(g["weight_neighbors_"+str(v)],nn)
        else:
            nn=np.argsort(c+v*v*p,axis=1,kind="stable")[:,:K]
        keep=(ref[:,:,None]==nn[:,None,:]).any(2)
        r=keep.mean()
        rows.append([v,r,keep[0].sum()])
        alln.append(nn)
        if v in (0.,.5,1.,2.):
            np.testing.assert_allclose(r,REF["diabetes"]["gamma_retention"][str(v)])
            print("gamma",v,"all / first:",r,keep[0].sum(),nn[0])
    pd.DataFrame(rows,columns=["gamma","R15","query_shared"]).to_csv(OUT/"weights.csv",index=False)
    np.savez_compressed(OUT/"weights.npz",neighbors=alln,query_content_sq=c[0],query_process_sq=p[0])


def prepare_events(d):
    e=pd.read_csv(DATA/"processed/mimic_events.csv")
    e=e.loc[e.itemid!=DATA_POLICY["target_item"]].reset_index(drop=True)
    te=d["split"]=="test"
    windows=[]
    for s,h,t in zip(d["subject"][te],d["hadm"][te],d["endpoint"][te]):
        idx=e[(e.subject_id==s)&(e.hadm_id==h)&(e.chart_hour>=t-12)&(e.chart_hour<t)&(e.available_hour<=t)]
        windows.append((t,[idx.index[idx.itemid==item].to_numpy() for item,_,_ in LABS]))
    v=e.valuenum.to_numpy()
    ts=e.chart_hour.to_numpy()
    def summarize(keep):
        a=np.full((len(windows),10),np.nan)
        n=np.zeros(a.shape,int)
        gaps=np.full(a.shape,12.)
        for i,(t,ls) in enumerate(windows):
            for j,ix in enumerate(ls):
                ok=ix[keep[ix]]
                if ok.size:
                    n[i,j]=len(ok)
                    a[i,j]=np.median(v[ok])
                    gaps[i,j]=t-ts[ok].max()
        return a,n,gaps
    def draw(seed):
        return np.random.default_rng(seed).random(len(e))
    np.testing.assert_array_equal(draw(SEEDS[0])<.5,e.thinning_keep.to_numpy())
    for q,tag in [(1.,""),(.5,"thin_")]:
        for x,name in zip(summarize(draw(SEEDS[0])<q),("values","counts","gaps")):
            np.testing.assert_allclose(x,d[tag+name][te],atol=1e-11)
    print("full and archived half-sample lab summaries verified",len(windows))
    return summarize,draw


def sweep():
    root=ARCH/"mimic"
    d=load(DATA/"processed/mimic.npz")
    g=load(root/"geometry_arrays.npz")
    probes={n:load(root/("probe_"+n+".npz")) for n in PIPELINES}
    probes["input"]=compare_input("mimic",g)
    summarize,draw=prepare_events(d)
    tr=d["split"]=="train"
    te=d["split"]=="test"
    y=np.log1p(d["y"][te])
    assert len(y)==48 and np.isfinite(y).sum()==47
    state=fit_mimic(*(d[k][tr] for k in ("values","counts","gaps")))
    pca,dm=(load(root/(z+"_model.npz")) for z in ("pca","diffusion"))
    um=UMAP(n_components=10,n_neighbors=S["umap_neighbors"]["mimic"],min_dist=S["umap_min_dist"],
        n_epochs=S["umap_epochs"],random_state=S["umap_seed"],transform_seed=S["transform_seed"],n_jobs=1)
    um.fit(g["train_input"])
    assert (um.graph_!=load_npz(root/"umap_graph_10.npz")).nnz==0
    np.testing.assert_allclose(um.embedding_,g["train_UMAP"],atol=1e-6,rtol=0)
    print("UMAP graph and training coordinates verified")
    reference={n:cross_neighbors(g["test_"+n],g["train_"+n],K) for n in NAMES}
    rows=[]
    ids=[]
    preds=[]
    for i,seed in enumerate(SEEDS):
        # Shared uniforms give nested subsets for each replicate. Keep the transform batch fixed.
        u=draw(seed)
        for q in (STEPS if i==0 else STEPS[1:]):
            blocks=apply_mimic(*summarize(u<q),state)
            h=(blocks["Joint"]-pca["mean"])@pca["basis"]
            blocks.update(input=h,PCA=h[:,:10],Diffusion=diffusion_transform(h,dm),UMAP=um.transform(h))
            for name in NAMES:
                val=blocks[name]
                nn=cross_neighbors(val,g["train_"+name],K)
                pr=probe_predict(val,probes[name])
                err=score(y,pr,"mimic",float(probes[name]["target_sd"]))
                ret=retention(reference[name],nn)
                if i==0 and q in [1.,.5]:
                    key="test" if q==1 else "thin"
                    np.testing.assert_allclose(val,g[key+"_"+name],atol=1e-6,rtol=1e-6)
                    if name!="input":
                        np.testing.assert_array_equal(nn,g["neighbors_"+key+"_"+name])
                        ref=REF["mimic"]["pipelines"][name]
                        np.testing.assert_allclose([err,ret],[ref["original"],1.] if q==1 else [ref["thinned"],ref["retention"]],atol=1e-7)
                rows.append([seed,q,name,ret,err])
                ids.append(nn)
                preds.append(pr)
        if i%5==0: print("Verified / completed thinning draw",i+1)
    results=pd.DataFrame(rows,columns=["seed","q","method","R15","NRMSE"])
    results.to_csv(OUT/"replicates.csv",index=False)
    np.savez_compressed(OUT/"paired_evaluation.npz",neighbors=ids,predictions=preds)
    summary=results.groupby(["method","q"])[["R15","NRMSE"]].mean()
    summary.to_csv(OUT/"thinning_means.csv")
    print(summary.round(4).to_string())


def summarize(which,study,fit,report,run,target):
    """Only plotting arrays, local ordinal ranks and aggregate scores leave the study."""
    import hashlib, shutil
    parts={}
    counts=[]
    for s in ("diabetes","mimic"):
        with np.load(study/"processed"/(s+".npz")) as d:
            seen=set()
            for role in ("train","val","test"):
                if s=="diabetes":
                    ids,y=d[role+"_subjects"],d[role+"_y"]
                else:
                    use=d["split"]==role
                    ids,y=d["subject"][use],d["y"][use]
                assert not seen.intersection(ids)
                seen.update(ids)
                counts.append([s,role,len(np.unique(ids)),len(y),np.isfinite(y).sum(),int(y.sum()) if s=="diabetes" else ""])
            if which==1 and s=="mimic":
                te=d["split"]=="test"
                patient,index=d["subject"][te][0],d["hadm"][te][0]
                mask=te&(d["subject"]==patient)&(d["hadm"]==index)
                e=pd.read_csv(study/"processed/mimic_events.csv")
                e=e.loc[(e.subject_id==patient)&(e.hadm_id==index)&(e.itemid!=50912)]
                parts.update(counts=d["counts"][te],ends=d["endpoint"][mask])
                for field in ("itemid","chart_hour","available_hour"):
                    parts[field]=e[field].to_numpy()
            if (s,which) in (("diabetes",2),("mimic",4)):
                if which==2:
                    parts.update(target=d["train_y"],count=d["train_care"])
                else:
                    use=d["split"]=="train"
                    parts.update(target=d["y"][use],count=d["counts"][use].sum(1))
                with np.load(fit/s/"geometry_arrays.npz") as z:
                    for m in ("PCA","Diffusion","UMAP"):
                        parts["display_"+m]=z["display_"+m]
    if which==3:
        with np.load(run/"weights.npz") as z:
            # Convert training indices to anonymous consecutive codes for this one query.
            parts["neighbors"]=np.unique(z["neighbors"][:,0,:],return_inverse=True)[1].reshape(-1,15)
    if parts:
        np.savez_compressed(target/"display.npz",**parts)
    for n in ("replicates.csv","weights.csv"):
        if (run/n).resolve()!=(target/n).resolve():
            (target/n).write_text((run/n).read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    sweeps=pd.read_csv(run/"replicates.csv")
    half=sweeps.loc[sweeps.q==.5].groupby("method")[["NRMSE","R15"]].mean()
    measures=[]
    for name in ["Content","Joint","input","PCA","Diffusion","UMAP"]:
        if name=="input":
            d,m=[json.loads((run/(s+"_baseline.json")).read_text()) for s in ("diabetes","mimic")]
            u,a,v=d["score"],d["average_precision"],m["score"]
        else:
            d,m=[report[s]["pipelines"][name] for s in ("diabetes","mimic")]
            u,a,v=d["original"],d["average_precision"],m["original"]
        np.testing.assert_allclose(v,sweeps.loc[(sweeps.method==name)&(sweeps.q==1),"NRMSE"].iloc[0])
        measures.append([name,u,a,v,*half.loc[name].tolist()])
    for name,columns,rows in [
            ("table_31_1","dataset,split,patients,units,available_targets,readmissions",counts),
            ("table_31_2","representation,AUROC,AP,NRMSE,mean_NRMSE_q05,mean_R15_q05",measures)]:
        pd.DataFrame(rows,columns=columns.split(",")).to_csv(target/(name+".csv"),index=False,lineterminator="\n")
    obj=dict(figure=f"31.{which}",neighbors=15,pc_inputs=[30,15],code_dimension=10,
        test_retention="15 training neighbors. Reference: gamma=1 for encounters; unthinned for lab windows.",
        sources=["https://doi.org/10.24432/C5230J","https://doi.org/10.13026/dp1f-ex47"],
        licenses=["CC BY 4.0 (UCI)","ODbL 1.0 (MIMIC-IV demo, derived databases)"],
        displays={s:report[s]["displays"] for s in ("diabetes","mimic")},
        files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.iterdir())
                      if p.name in ["weights.csv","replicates.csv","table_31_1.csv","table_31_2.csv","display.npz"]})
    (target/"experiment.json").write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8",newline="\n")

def refit(which,target,cache=None):
    """Rebuild both studies. The optional cache is a local, read-only set of processed files."""
    global DATA, RESULTS, REF, ARCH, OUT
    OUT=target
    target.mkdir(parents=True,exist_ok=True)
    DATA=target/"study" if cache is None else Path(cache)
    if cache is None:
        download()
        prepare()
    ARCH=RESULTS=target/"fitted"
    REF={}
    with threadpool_limits(limits=1):
        for s in ("diabetes","mimic"):
            arrays,state=features_for(s)
            folder=ARCH/s
            fit_geometry(arrays,s,folder)
            fit_outcomes(arrays,s,folder)
            REF[s],_=assess(s,arrays)
        weighting()
        sweep()
    summarize(which,DATA,ARCH,REF,OUT,target)
