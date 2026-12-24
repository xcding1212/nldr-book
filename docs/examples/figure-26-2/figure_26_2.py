"""Figure 26.2 and Table 26.1: Learning an explicitly supplied invariance.

The default uses archived fits. Pass --recompute to train all twelve models.
"""
import os
from pathlib import Path
import argparse
import subprocess
import tempfile
import shutil
from copy import deepcopy
import json
import csv

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DESIGN = "populations"
IMAGE = "contrastive_population_pairs"
NAVY = "#14385C"
INK = "#294459"
POP = np.array(["#126E87", "#D0711B"])
N_SHOW = 36
NORM = matplotlib.colors.Normalize(1.5*np.pi, 4.5*np.pi)
CMAP = plt.get_cmap("viridis")
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "font.weight": "bold",
         "axes.labelweight": "bold", "axes.labelsize": 8.5, "axes.labelcolor": INK,
         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .62,
         "axes.titlecolor": NAVY, "axes.titlesize": 9.4, "axes.titleweight": "bold",
         "axes.edgecolor": "#698294", "xtick.color": INK, "ytick.color": INK,
         "xtick.labelsize": 7.7, "ytick.labelsize": 7.7, "xtick.major.width": .6,
         "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
         "xtick.major.pad": 2.3, "ytick.major.pad": 2.3, "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "axes.labelpad": 1.5}

def prefix(name, condition, i):
    return f"{name}_{condition.replace(' ', '_')}_{i}_"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


PARAMETERS = ("w0", "b0", "w1", "b1", "w2", "b2", "w3", "b3")
CONDITIONS = {"surface": (("Weak views", .10, False), ("Strong views", .75, False)),
              "populations": (("Generic views", .10, False), ("Nuisance-aware views", .10, True))}


def finite_matrix(x, name="data"):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite matrix.")
    return x


def standardizer(x):
    x = finite_matrix(x)
    mean = x.mean(0)
    scale = np.sqrt(np.mean((x-mean)**2))
    if scale <= 0:
        raise ValueError("Training data must have positive spread.")
    return mean, float(scale)


def adam_update(parameters, gradients, state, learning_rate=.001):
    if len(parameters) != len(gradients) or learning_rate <= 0:
        raise ValueError("Matched parameters/gradients and a positive step are required.")
    if not state:
        state.update(step=0, first=[np.zeros_like(p) for p in parameters],
                     second=[np.zeros_like(p) for p in parameters])
    state["step"] += 1
    t = state["step"]
    for j, (parameter, gradient) in enumerate(zip(parameters, gradients)):
        state["first"][j] *= .9
        state["first"][j] += .1*gradient
        state["second"][j] *= .999
        state["second"][j] += .001*gradient**2
        m = state["first"][j]/(1-.9**t)
        v = state["second"][j]/(1-.999**t)
        parameter -= learning_rate*m/(np.sqrt(v)+1e-8)


def arc_length(t):
    t = np.asarray(t)
    return .5*(t*np.sqrt(1+t*t)+np.arcsinh(t))


def draw_design(name, n, seed, p=12):
    if name not in ("surface", "populations") or n < 2 or p < 3:
        raise ValueError("Unknown design or invalid sample/feature count.")
    rng = np.random.default_rng(seed)
    clean = np.zeros((n, p))
    if name == "surface":
        t = rng.uniform(1.5*np.pi, 4.5*np.pi, n)
        h = rng.uniform(-10, 10, n)
        clean[:, :3] = np.column_stack((t*np.cos(t), h, t*np.sin(t)))/10
        reference = np.column_stack((arc_length(t), h))/10
        group, nuisance, color = None, h/10, t
        sigma = .04
    else:
        t = rng.uniform(-1, 1, n)
        group = rng.integers(0, 2, n)
        nuisance = rng.uniform(-1, 1, n)
        clean[:, :3] = np.column_stack((t, .6*t*t+.28*(2*group-1), 1.7*nuisance))
        reference, color = clean[:, :2].copy(), group
        sigma = .035
    return dict(x=clean+sigma*rng.standard_normal((n, p)), clean=clean,
                reference=reference, group=group, nuisance=nuisance, color=color,
                sigma=sigma, seed=seed)


def neighbor_indices(x, k):
    x = finite_matrix(x)
    if not isinstance(k, int) or not 1 <= k < len(x):
        raise ValueError("Neighbor count must lie between one and n-1.")
    distances = cdist(x, x, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


def neighbor_retention(reference, code, k=10):
    if len(reference) != len(code):
        raise ValueError("Evaluation identities must match.")
    a, b = neighbor_indices(reference, k), neighbor_indices(code, k)
    return float(np.mean([len(set(u) & set(v))/k for u, v in zip(a, b)]))


def group_purity(code, group, k=10):
    group = np.asarray(group)
    if group.shape != (len(code),):
        raise ValueError("Matched evaluation groups are required.")
    return float(np.mean(group[neighbor_indices(code, k)] == group[:, None]))


def display_code(z):
    z = z-z.mean(0)
    return z/np.sqrt(np.mean(np.sum(z*z, axis=1)))


def initialize(p, dimension=2, width=48, head_width=16, projection=8, seed=0):
    sizes = (p, width, dimension, head_width, projection)
    if any(not isinstance(v, int) or v < 1 for v in sizes):
        raise ValueError("Layer sizes must be positive integers.")
    rng = np.random.default_rng(seed)
    model = dict(mean=np.zeros(p), scale=1.)
    for j, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        model[f"w{j}"] = rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b))
        model[f"b{j}"] = np.zeros(b)
    return model


def normalized(x):
    x = finite_matrix(x)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(lengths <= 1e-12):
        raise FloatingPointError("Projection normalization requires nonzero vectors.")
    return x/lengths, lengths


def forward(model, x):
    x = finite_matrix(x)
    a = np.tanh(x @ model["w0"]+model["b0"])
    h = a @ model["w1"]+model["b1"]
    b = np.tanh(h @ model["w2"]+model["b2"])
    u = b @ model["w3"]+model["b3"]
    q, lengths = normalized(u)
    return h, q, (x, a, h, b, q, lengths)


def encode(model, x):
    return forward(model, (finite_matrix(x)-model["mean"])/model["scale"])[0]


def project(model, x):
    return forward(model, (finite_matrix(x)-model["mean"])/model["scale"])[1]


def ntxent(q, temperature=.2):
    q = finite_matrix(q)
    m = len(q)
    if m < 4 or m % 2 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Two matched views of at least two objects and positive temperature are required.")
    logits = q @ q.T/temperature
    np.fill_diagonal(logits, -np.inf)
    positive = (np.arange(m)+m//2) % m
    maximum = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits-maximum)
    probability = exp/exp.sum(axis=1, keepdims=True)
    loss = np.mean(maximum[:, 0]+np.log(exp.sum(axis=1))-logits[np.arange(m), positive])
    a = probability.copy()
    a[np.arange(m), positive] -= 1
    a /= m*temperature
    # Each feature vector participates as both an anchor and a candidate.
    gradient = (a+a.T) @ q
    return float(loss), gradient


def loss_gradient(model, views, temperature=.2):
    _, q, (x, a, h, b, q, lengths) = forward(model, views)
    loss, dq = ntxent(q, temperature)
    du = (dq-q*np.sum(dq*q, axis=1, keepdims=True))/lengths
    db = (du @ model["w3"].T)*(1-b*b)
    dh = db @ model["w2"].T
    da = (dh @ model["w1"].T)*(1-a*a)
    gradients = dict(w3=b.T @ du, b3=du.sum(0), w2=h.T @ db, b2=db.sum(0),
                     w1=a.T @ dh, b1=dh.sum(0), w0=x.T @ da, b0=da.sum(0))
    return loss, gradients


# %% Observed-data views and validation-only checkpoint selection
def make_views(x, alpha, noise_rng, replacement_rng, pool=None):
    x = finite_matrix(x)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Perturbation scale must be finite and nonnegative.")
    pair = np.stack((x.copy(), x.copy()))
    if pool is not None:
        pool = np.asarray(pool, dtype=float)
        if x.shape[1] < 3 or pool.ndim != 1 or len(pool) < 1 or not np.isfinite(pool).all():
            raise ValueError("A finite training-derived pool for coordinate three is required.")
        pair[:, :, 2] = replacement_rng.choice(pool, size=(2, len(x)), replace=True)
    pair += alpha*noise_rng.standard_normal(pair.shape)
    return pair.reshape(2*len(x), x.shape[1])


def validation_views(x, alpha, pool=None):
    return make_views(x, alpha, np.random.default_rng(26080), np.random.default_rng(26081), pool)


def bank_loss(model, bank, batch_size=60, temperature=.2):
    n = len(bank)//2
    if n < 2 or len(bank) != 2*n or batch_size < 2:
        raise ValueError("A matched view bank and batches of at least two objects are required.")
    loss, objects = 0., 0
    for offset in range(0, n, batch_size):
        indices = np.arange(offset, min(offset+batch_size, n))
        if len(indices) < 2:
            raise ValueError("Singleton final batches are not contrastive comparisons.")
        both = np.concatenate((bank[indices], bank[n+indices]))
        value = ntxent(forward(model, both)[1], temperature)[0]
        loss += len(indices)*value
        objects += len(indices)
    return loss/objects


def train_contrastive(train, validation, seed=0, alpha=.1, nuisance_aware=False,
                      epochs=800, batch_size=60, patience=120, temperature=.2,
                      learning_rate=.001, dimension=2, width=48, head_width=16, projection=8):
    train, validation = finite_matrix(train), finite_matrix(validation)
    if min(epochs, patience) < 1 or batch_size < 2:
        raise ValueError("Positive fitting budgets and batch size at least two are required.")
    if train.shape[1] != validation.shape[1] or len(train) % batch_size or len(validation) % batch_size:
        raise ValueError("Matched feature counts and complete equal-sized batches are required.")
    model = initialize(train.shape[1], dimension, width, head_width, projection, seed)
    model["mean"], model["scale"] = standardizer(train)
    x = (train-model["mean"])/model["scale"]
    v = (validation-model["mean"])/model["scale"]
    pool = x[:, 2].copy() if nuisance_aware else None
    bank = validation_views(v, alpha, pool)
    shuffle = np.random.default_rng(seed+10000)
    noise = np.random.default_rng(seed+20000)
    replacement = np.random.default_rng(seed+30000)
    state, history = {}, []
    best, best_loss, best_epoch = deepcopy(model), np.inf, 0
    for epoch in range(1, epochs+1):
        order = shuffle.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            views = make_views(x[order[offset:offset+batch_size]], alpha, noise, replacement, pool)
            _, gradient = loss_gradient(model, views, temperature)
            adam_update([model[k] for k in PARAMETERS], [gradient[k] for k in PARAMETERS], state, learning_rate)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            score = bank_loss(model, bank, batch_size, temperature)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite fitting trajectory.")
            history.append(dict(epoch=epoch, validation_loss=score))
            if score < best_loss-1e-8:
                best, best_loss, best_epoch = deepcopy(model), score, epoch
            if epoch-best_epoch >= patience:
                break
    return best, dict(seed=seed, alpha=alpha, nuisance_aware=nuisance_aware,
        max_epochs=epochs, stopped_epoch=epoch, best_epoch=best_epoch,
        validation_loss=best_loss, history=history, batch_size=batch_size,
        patience=patience, temperature=temperature, learning_rate=learning_rate,
        dimension=dimension, width=width, head_width=head_width, projection=projection)


def effective_rank(h):
    h = finite_matrix(h)
    values = np.linalg.eigvalsh(np.atleast_2d(np.cov(h, rowvar=False, bias=True)))
    values = np.maximum(values, 0)
    if values.sum() <= 1e-24:
        return 0.
    weights = values[values > 0]/values.sum()
    return float(np.exp(-np.sum(weights*np.log(weights))))


def relative_change(h, changed):
    h, changed = finite_matrix(h), finite_matrix(changed)
    if h.shape != changed.shape or len(h) < 2:
        raise ValueError("Matched representations of at least two objects are required.")
    denominator = 2*len(h)/(len(h)-1)*np.sum(h.var(0))
    if denominator <= 1e-24:
        return None
    return float(np.mean(np.sum((changed-h)**2, axis=1))/denominator)


def representation_metrics(test, h, changed=None):
    metrics = dict(retention=neighbor_retention(test["reference"], h), effective_rank=effective_rank(h))
    if test["group"] is not None:
        metrics["purity"] = group_purity(h, test["group"])
        metrics["nuisance_response"] = relative_change(h, changed)
    return metrics


def projection_metrics(model, test, train, name):
    pool = ((train-model["mean"])/model["scale"])[:, 2] if name == "populations" else None
    x = (test-model["mean"])/model["scale"]
    views = make_views(x, .1, np.random.default_rng(26090), np.random.default_rng(26091), pool)
    q = forward(model, views)[1]
    n = len(x)
    alignment = np.mean(np.sum((q[:n]-q[n:])**2, axis=1))
    original = project(model, test)
    distances = np.maximum(2-2*(original @ original.T), 0)
    uniformity = np.log(np.exp(-2*distances)[~np.eye(n, dtype=bool)].mean())
    return dict(probe_alignment=float(alignment), uniformity=float(uniformity),
                head_effective_rank=effective_rank(original))


def evaluate(recompute=False):
    """Compare both layers under a common test policy within each design."""
    report = json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    with np.load(DATA/"fit.npz", allow_pickle=False) as a:
        arrays = dict(a) if not recompute else {}
    if recompute:
        history = []
    else:
        with (DATA/"history.csv").open(newline="", encoding="utf-8") as fh:
            history = list(csv.DictReader(fh))
    rows, table = [], []
    for design in report["designs"]:
        name = design["name"]
        samples = {}
        for j, split in enumerate(("train", "validation", "test")):
            sample = draw_design(name, design["sizes"][split], design["master_seed"]+j)
            samples[split] = sample
            for key, value in sample.items():
                if not isinstance(value, np.ndarray):
                    continue
                path = f"{name}_{split}_{key}"
                if recompute:
                    arrays[path] = value
                else:
                    np.testing.assert_allclose(arrays[path], value, rtol=0, atol=1e-12)
                    sample[key] = arrays[path]
        test = samples["test"]
        train = samples["train"]["x"]
        changed = test["x"].copy()
        changed[:, 2] = np.random.default_rng(26100).choice(train[:, 2], len(changed))
        for condition, alpha, aware in CONDITIONS[name]:
            group = []
            for i, stored in enumerate(design["fits"][condition]):
                seed = stored["info"]["seed"]
                key = prefix(name, condition, i)
                if recompute:
                    model, info = train_contrastive(train, samples["validation"]["x"],
                                                    seed=seed, alpha=alpha, nuisance_aware=aware)
                    for entry in info["history"]:
                        history.append(dict(design=name, policy=condition, seed=seed, **entry))
                    for param in PARAMETERS+("mean", "scale"):
                        arrays[key+param] = np.asarray(model[param])
                else:
                    info = stored["info"]
                    model = {k:arrays[key+k] for k in PARAMETERS+("mean", "scale")}
                h = encode(model, test["x"])
                q = project(model, test["x"])
                np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-12, rtol=0)
                metrics = representation_metrics(test, h, encode(model, changed))
                metrics.update(projection_metrics(model, test["x"], train, name))
                if recompute:
                    arrays[key+"code"] = h
                else:
                    np.testing.assert_allclose(h, arrays[key+"code"], atol=1e-11, rtol=0)
                    for field, value in metrics.items():
                        np.testing.assert_allclose(value, stored["metrics"][field], atol=1e-9, rtol=0)
                metrics["head_retention"] = neighbor_retention(test["reference"], q, 10)
                record = dict(design=name, policy=condition, seed=seed,
                              best_epoch=info["best_epoch"], validation_loss=info["validation_loss"])
                for field in ("probe_alignment", "retention", "head_retention", "purity",
                              "nuisance_response", "uniformity", "effective_rank", "head_effective_rank"):
                    record[field] = metrics.get(field)
                group.append(record)
            rows.extend(group)
            summary = dict(design=name, policy=condition)
            for field in ("probe_alignment", "retention", "head_retention", "purity", "nuisance_response"):
                summary[field] = (float(np.mean([r[field] for r in group]))
                                  if group[0][field] is not None else None)
            table.append(summary)
    return arrays, rows, table, history


def export(out, arrays, rows, table, history):
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"runs.csv", rows)
    write_csv(out/"table_26_1.csv", table)
    write_csv(out/"history.csv", history)
    pairs, codes, _ = panel_data(arrays, DESIGN)
    labels = arrays[DESIGN+"_test_color"]
    xy, links = [], []
    for j, (policy, _, _) in enumerate(CONDITIONS[DESIGN]):
        original = arrays[prefix(DESIGN, policy, 0)+"code"]
        for i, (code, drawn) in enumerate(zip(original, codes[j])):
            base = dict(policy=policy, test_index=i, color_value=labels[i])
            xy.append(dict(**base, h1=code[0], h2=code[1], display_1=drawn[0], display_2=drawn[1]))
            if i < N_SHOW:
                first, second = pairs[j][:, i, :]
                links.append(dict(**base, first_x=first[0], first_y=first[1],
                                  second_x=second[0], second_y=second[1]))
    write_csv(out/"coordinates.csv", xy)
    write_csv(out/"pairs.csv", links)


def supplementary(rows, history, path):
    """Show per-policy losses and projection spread, not accuracy rankings."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), layout="constrained")
    for j, (policy, _, _) in enumerate(CONDITIONS[DESIGN]):
        group = [r for r in rows if r["design"] == DESIGN and r["policy"] == policy]
        for i, row in enumerate(group):
            selected = [r for r in history if r["design"] == DESIGN and
                        r["policy"] == policy and int(r["seed"]) == row["seed"]]
            axes[0].plot([int(r["epoch"]) for r in selected],
                         [float(r["validation_loss"]) for r in selected],
                         lw=1.3, color=POP[j], alpha=.8, label=policy if not i else None)
            axes[1].scatter(row["uniformity"], row["probe_alignment"], s=32,
                            color=POP[j], marker=["o", "^"][j])
    axes[0].set(title="Policy-specific validation", xlabel="Epoch", ylabel="NT-Xent")
    axes[1].set(title="Common test pairs", xlabel="Uniformity on original inputs",
                ylabel="Alignment", yscale="log")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="outside lower center", frameon=False)
    fig.savefig(path, format="svg")
    plt.close(fig)


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.4", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def panel_data(a, name):
    train, test = a[name+"_train_x"], a[name+"_test_x"]
    m, s = standardizer(train)
    cols = [0, 2] if name == "surface" else [1, 2]
    pairs, embeddings = [], []
    for condition, alpha, aware in CONDITIONS[name]:
        pool = ((train-m)/s)[:, 2] if aware else None
        bank = make_views((test[:N_SHOW]-m)/s, alpha, np.random.default_rng(26110),
                             np.random.default_rng(26111), pool)
        pairs.append((m+s*bank)[:, cols].reshape(2, N_SHOW, 2))
        h = a[prefix(name, condition, 0)+"code"]
        embeddings.append(display_code(h))
    values = a[name+"_test_color"]
    colors = CMAP(NORM(values)) if name == "surface" else POP[values.astype(int)]
    return pairs, embeddings, colors


def limits(points, shape, equal):
    cloud = np.reshape(points, (-1, 2))
    center = (cloud.min(0)+cloud.max(0))/2
    span = np.ptp(cloud, axis=0)*1.12
    if equal:
        span = shape*np.max(span/shape)
    return np.stack([center-span/2, center+span/2], axis=1)


def scatter_pairs(ax, uv, colors, surface):
    if surface:
        t = np.linspace(1.5*np.pi, 4.5*np.pi, 320)
        ax.plot(t*np.cos(t)/10, t*np.sin(t)/10, color="#DBE3EB", lw=1.85, zorder=0)
    ax.add_collection(LineCollection(uv.transpose(1, 0, 2), colors="#74899A",
                                     linewidth=.77, alpha=.83, zorder=1))
    ax.scatter(*uv[0].T, s=16, c=colors[:N_SHOW], linewidths=.36, edgecolors="white", zorder=2)
    ax.scatter(*uv[1].T, s=13, c="white", linewidths=1.8, marker="x", zorder=3)
    ax.scatter(*uv[1].T, s=13, c=colors[:N_SHOW], linewidths=1.04, marker="x", zorder=4)


def figure(a, name):
    surface = name == "surface"
    pairs, codes, colors = panel_data(a, name)
    titles = (["(a) Weak views", "(b) Strong views", "(c) Weak-view code", "(d) Strong-view code"]
              if surface else ["(a) Generic views", "(b) Nuisance-aware views",
                               "(c) Generic code", "(d) Nuisance-aware code"])
    W, H = 360, 340
    shape = np.array([133., 102.])
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white")
    for row, points in enumerate([pairs, codes]):
        lim = limits(points, shape, row == 1 or surface)
        if row == 0 and surface:
            # Include the complete noiseless spiral, not just the sampled angles.
            t = np.linspace(1.5*np.pi, 4.5*np.pi, 320)
            guide = np.column_stack((t*np.cos(t), t*np.sin(t)))/10
            lim = limits(np.vstack([np.reshape(points, (-1, 2)), guide]), shape, True)
        for col in range(2):
            ax = fig.add_axes([(33+181*col)/W, (208-155*row)/H, shape[0]/W, shape[1]/H])
            ax.set_title(titles[2*row+col], pad=6)
            ax.set_xlim(*lim[0])
            ax.set_ylim(*lim[1])
            ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            if not row:
                if not surface:
                    ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
                scatter_pairs(ax, points[col], colors, surface)
                ax.set_xlabel(r"$\mathbf{X}_1$" if surface else r"$\mathbf{X}_2$")
                ax.set_ylabel(r"$\mathbf{X}_3$")
            else:
                order = np.random.default_rng(26112).permutation(len(colors))
                ax.scatter(*points[col][order].T, s=5.4, c=colors[order], edgecolors="none", alpha=.86)
                ax.set_xlabel("Code 1")
                ax.set_ylabel("Code 2")
    if surface:
        cax = fig.add_axes([111/W, 17/H, 173/W, 5.2/H])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                           orientation="horizontal", ticks=np.pi*np.array([1.5, 3, 4.5]))
        # Keep the color key vector-based in the print PDF.
        bar.solids.set_rasterized(False)
        bar.ax.set_xticklabels([r"$3\pi/2$", r"$3\pi$", r"$9\pi/2$"])
        bar.ax.tick_params(length=1.7, pad=1.6, labelsize=8)
        bar.outline.set_visible(False)
        fig.text(101/W, 19.5/H, r"Roll $t$", ha="right", va="center", color=INK)
    else:
        markers = [Line2D([], [], linestyle="none", marker="o", ms=6, mec="none",
                          mfc=c, label=f"Population {i+1}") for i, c in enumerate(POP)]
        fig.legend(handles=markers, ncol=2, loc="center", bbox_to_anchor=(.51, .038),
                   frameon=False, handlelength=1., handletextpad=.42, labelcolor=INK)
    return fig, bar.solids if surface else None


def main(output_dir="outputs", *, recompute=False, cmyk=False):
    folder=Path(output_dir).resolve()
    if folder==DATA or folder.is_relative_to(DATA) or folder/"data"==DATA:
        raise ValueError("Choose an output directory separate from the archived data.")
    (folder/"data").mkdir(exist_ok=True,parents=True)
    a, rows, table, history = evaluate(recompute)
    export(folder/"data", a, rows, table, history)
    if recompute:
        np.savez_compressed(folder/"data"/"fit.npz", **a)
    pdf = folder/(IMAGE+".pdf")
    with plt.rc_context(STYLE):
        fig, color_key = figure(a, DESIGN)
        try:
            fig.savefig(pdf.with_suffix(".png"),dpi=240)
            if color_key is not None:
                # Slightly overlap adjacent color bands to prevent PDF hairlines.
                color_key.set_edgecolor("face")
                color_key.set_linewidth(1.0)
            if cmyk:
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    rgb=Path(temp)/"source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb,pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
        supplementary(rows,history,folder/"diagnostics.svg")
    return pdf


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs"))
    parser.add_argument("--recompute",action="store_true",help="Train all twelve networks from scratch.")
    color=parser.add_mutually_exclusive_group()
    color.add_argument("--rgb",dest="cmyk",action="store_false")
    color.add_argument("--cmyk",dest="cmyk",action="store_true")
    parser.set_defaults(cmyk=False)
    print(main(**vars(parser.parse_args())))
