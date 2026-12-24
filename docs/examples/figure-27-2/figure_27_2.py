"""Figure 27.2 and Table 27.1: Noncollapse and nuisance variation.

The default uses archived fits. Pass --recompute to train all 36 models.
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

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DESIGN = "populations"
IMAGE = "self_supervised_nuisance_comparison"
NAVY = "#14385C"
INK = "#294459"
POP = np.array(["#126E87", "#D0711B"])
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


METHODS = ("Agreement only", "SimSiam-style", "VICReg")
SHOW = ("Weak views", "Generic views", "Nuisance-aware views")
W, H = 360., 340.


def prefix(name, policy, method, index):
    return f"{name}_{policy}_{method}_{index}_".replace(" ", "_")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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


def base_initialize(p, dimension=2, width=48, head_width=16, projection=8, seed=0):
    sizes = (p, width, dimension, head_width, projection)
    if any(not isinstance(v, int) or v < 1 for v in sizes):
        raise ValueError("Layer sizes must be positive integers.")
    rng = np.random.default_rng(seed)
    model = dict(mean=np.zeros(p), scale=1.)
    for j, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        model[f"w{j}"] = rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b))
        model[f"b{j}"] = np.zeros(b)
    return model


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


BASE = tuple(f"{kind}{j}" for j in range(4) for kind in ("w", "b"))


def initialize(p, seed=0):
    model = base_initialize(p, seed=seed)
    rng = np.random.default_rng(seed+40000)
    for j, (a, b) in enumerate(((8, 4), (4, 8)), start=4):
        model[f"w{j}"] = rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b))
        model[f"b{j}"] = np.zeros(b)
    return model


def forward(model, x):
    x = finite_matrix(x)
    a = np.tanh(x @ model["w0"]+model["b0"])
    h = a @ model["w1"]+model["b1"]
    b = np.tanh(h @ model["w2"]+model["b2"])
    z = b @ model["w3"]+model["b3"]
    return h, z, (x, a, h, b)


def backward(model, cache, dz):
    x, a, h, b = cache
    db = (dz @ model["w3"].T)*(1-b*b)
    dh = db @ model["w2"].T
    da = (dh @ model["w1"].T)*(1-a*a)
    return dict(w3=b.T @ dz, b3=dz.sum(0), w2=h.T @ db, b2=db.sum(0),
                w1=a.T @ dh, b1=dh.sum(0), w0=x.T @ da, b0=da.sum(0))


def encode(model, x):
    return forward(model, (finite_matrix(x)-model["mean"])/model["scale"])[0]


def project(model, x):
    return forward(model, (finite_matrix(x)-model["mean"])/model["scale"])[1]


def cosine_loss_gradient(p, target, floor=1e-12):
    p, target = finite_matrix(p), finite_matrix(target)
    if p.shape != target.shape or floor <= 0:
        raise ValueError("Matched predictions/targets and positive norm floor required.")
    lp = np.linalg.norm(p, axis=1, keepdims=True)
    lt = np.linalg.norm(target, axis=1, keepdims=True)
    # max-floor defines a continuous extension at zero, with a stated branch derivative.
    pn, tn = p/np.maximum(lp, floor), target/np.maximum(lt, floor)
    dot = np.sum(pn*tn, axis=1, keepdims=True)
    gradient = -tn/np.maximum(lp, floor)
    gradient += np.where(lp > floor, pn*dot/np.maximum(lp, floor), 0.)
    return float(-dot.mean()), gradient/len(p)


def vicreg_terms(z, target, weights=(25., 25., 1.), gamma=1., epsilon=1e-4):
    z, target = finite_matrix(z), finite_matrix(target)
    if z.shape != target.shape or len(z) < 2:
        raise ValueError("Matched batches of at least two objects are required.")
    if len(weights) != 3 or not np.isfinite(weights).all() or min(weights) < 0:
        raise ValueError("Three finite nonnegative weights required.")
    if not np.isfinite([gamma, epsilon]).all() or gamma <= np.sqrt(epsilon) or epsilon <= 0:
        raise ValueError("Positive epsilon and gamma greater than sqrt(epsilon) required.")
    n, r = z.shape
    invariance = np.mean((z-target)**2)
    gradients = [weights[0]*2*(z-target)/(n*r), weights[0]*2*(target-z)/(n*r)]
    variance, covariance = 0., 0.
    for branch, values in enumerate((z, target)):
        centered = values-values.mean(0)
        cov = centered.T @ centered/(n-1)
        std = np.sqrt(np.diag(cov)+epsilon)
        active = std < gamma
        variance += .5*np.maximum(gamma-std, 0).mean()
        off = cov.copy()
        np.fill_diagonal(off, 0.)
        covariance += np.sum(off*off)/r
        gradients[branch] -= .5*weights[1]*centered*(active/std)/(r*(n-1))
        gradients[branch] += weights[2]*4*centered @ off/(r*(n-1))
    parts = dict(invariance=float(invariance), variance=float(variance), covariance=float(covariance))
    return float(np.dot(weights, tuple(parts.values()))), gradients, parts


def loss_gradient(model, views, method, frozen_targets=None):
    if method not in METHODS:
        raise ValueError("Unknown objective.")
    _, z, cache = forward(model, views)
    if len(z) < 4 or len(z) % 2:
        raise ValueError("Two matched views with batch size at least two required.")
    n = len(z)//2
    if method == "VICReg":
        loss, dz, parts = vicreg_terms(z[:n], z[n:])
        gradient = backward(model, cache, np.concatenate(dz))
    elif method == "Agreement only":
        difference = z[:n]-z[n:]
        loss = float(np.mean(difference*difference))
        dz = 2*difference/difference.size
        gradient = backward(model, cache, np.concatenate((dz, -dz)))
        parts = dict(invariance=loss)
    else:
        a = np.tanh(z @ model["w4"]+model["b4"])
        p = a @ model["w5"]+model["b5"]
        targets = np.concatenate((z[n:], z[:n])) if frozen_targets is None else frozen_targets
        loss, dp = cosine_loss_gradient(p, targets)
        da = (dp @ model["w5"].T)*(1-a*a)
        gradient = backward(model, cache, da @ model["w4"].T)
        gradient.update(w5=a.T @ dp, b5=dp.sum(0), w4=z.T @ da, b4=da.sum(0))
        parts = dict(negative_cosine=loss)
    return loss, gradient, parts


# %% Label-free fitting and fixed validation banks
def bank_loss(model, bank, method, batch_size=60):
    n = len(bank)//2
    if len(bank) != 2*n or n % batch_size or batch_size < 2:
        raise ValueError("Matched complete validation batches required.")
    scores = []
    for offset in range(0, n, batch_size):
        indices = np.arange(offset, offset+batch_size)
        views = np.concatenate((bank[indices], bank[n+indices]))
        scores.append(loss_gradient(model, views, method)[0])
    return float(np.mean(scores))


def spread(x):
    x = finite_matrix(x)
    return float(np.sqrt(np.mean((x-x.mean(0))**2)))


def resolved(x, threshold=1e-6):
    # A numerical reporting guard, not an invariant statistical definition of collapse.
    x = finite_matrix(x)
    return spread(x) > threshold*max(1., float(np.sqrt(np.mean(x*x))))


def normalized_spread(z):
    lengths = np.linalg.norm(z, axis=1, keepdims=True)
    return spread(z/np.maximum(lengths, 1e-12))


def train_ssl(train, validation, method, seed=27000, alpha=.1,
              nuisance_aware=False, epochs=800, batch_size=60, patience=120,
              learning_rate=.001):
    train, validation = finite_matrix(train), finite_matrix(validation)
    if method not in METHODS or min(epochs, patience) < 1 or batch_size < 2:
        raise ValueError("Known method, positive budget, batch size at least two required.")
    if train.shape[1] != validation.shape[1] or len(train) % batch_size or len(validation) % batch_size:
        raise ValueError("Matched features and complete batches required.")
    model = initialize(train.shape[1], seed)
    model["mean"], model["scale"] = standardizer(train)
    x, v = ((a-model["mean"])/model["scale"] for a in (train, validation))
    pool = x[:, 2].copy() if nuisance_aware else None
    bank = validation_views(v, alpha, pool)
    shuffle, noise, replacement = (np.random.default_rng(seed+j) for j in (10000, 20000, 30000))
    keys = BASE+tuple(f"{kind}{j}" for j in (4, 5) for kind in ("w", "b")) if method == "SimSiam-style" else BASE
    state, history = {}, []
    best, best_loss, best_epoch = deepcopy(model), np.inf, 0
    for epoch in range(1, epochs+1):
        order = shuffle.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            views = make_views(x[order[offset:offset+batch_size]], alpha, noise, replacement, pool)
            _, gradient, _ = loss_gradient(model, views, method)
            adam_update([model[k] for k in keys], [gradient[k] for k in keys], state, learning_rate)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            score = bank_loss(model, bank, method, batch_size)
            h, z, _ = forward(model, v)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite optimization trajectory.")
            history.append(dict(epoch=epoch, validation_loss=score,
                encoder_spread=spread(h), head_spread=spread(z),
                direction_spread=normalized_spread(z)))
            if score < best_loss-1e-8:
                best, best_loss, best_epoch = deepcopy(model), score, epoch
            if epoch-best_epoch >= patience:
                break
    return best, dict(method=method, seed=seed, alpha=alpha, nuisance_aware=nuisance_aware,
        max_epochs=epochs, stopped_epoch=epoch, best_epoch=best_epoch, validation_loss=best_loss,
        batch_size=batch_size, patience=patience, learning_rate=learning_rate, history=history)


# %% Independent test geometry, absolute spread, and frozen contrastive baselines
def metrics(test, h, z, changed):
    usable = resolved(h)
    result = dict(encoder_spread=spread(h), head_spread=spread(z),
        direction_spread=normalized_spread(z), encoder_effective_rank=effective_rank(h),
        head_effective_rank=effective_rank(z), numerically_resolved=usable,
        retention=neighbor_retention(test["reference"], h) if usable else None)
    if test["group"] is not None:
        result.update(purity=group_purity(h, test["group"]) if usable else None,
            nuisance_response=relative_change(h, changed) if usable else None)
    return result


def evaluate(recompute=False):
    """Recover all four design-policy combinations for Table 27.1."""
    report = json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    arrays, history, rows, table = {}, [], [], []
    if not recompute:
        with np.load(DATA/"fit.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        with (DATA/"history.csv").open(encoding="utf-8", newline="") as f:
            history = list(csv.DictReader(f))
    fields = ("encoder_spread", "direction_spread", "head_spread", "retention",
              "purity", "nuisance_response", "encoder_effective_rank", "head_effective_rank")
    for case in report["designs"]:
        name = case["name"]
        splits = {}
        for j, split in enumerate(("train", "validation", "test")):
            sample = draw_design(name, case["sizes"][split], case["master_seed"]+j)
            for k, value in sample.items():
                if value is None:
                    continue
                key = f"{name}_{split}_{k}"
                if recompute:
                    arrays[key] = np.asarray(value)
                else:
                    np.testing.assert_allclose(arrays[key], value, atol=1e-12, rtol=0)
                    sample[k] = arrays[key]
            splits[split] = sample
        train = splits["train"]["x"]
        test = splits["test"]
        swapped = test["x"].copy()
        swapped[:, 2] = np.random.default_rng(26100).choice(train[:, 2], len(swapped))
        for policy, alpha, aware in CONDITIONS[name]:
            for method in METHODS:
                group = []
                for i, fit in enumerate(case["fits"][policy][method]):
                    p = prefix(name, policy, method, i)
                    info = fit["info"]
                    seed = info["seed"]
                    if recompute:
                        model, info = train_ssl(train, splits["validation"]["x"], method,
                                                seed=seed, alpha=alpha, nuisance_aware=aware)
                        for event in info["history"]:
                            history.append(dict(design=name, policy=policy, method=method,
                                                seed=seed, **event))
                        for k, value in model.items():
                            arrays[p+k] = np.asarray(value)
                    else:
                        model = {k:arrays[p+k] for k in BASE+("mean", "scale")}
                    h, z = encode(model, test["x"]), project(model, test["x"])
                    if recompute:
                        arrays[p+"code"], arrays[p+"head"] = h, z
                    else:
                        np.testing.assert_allclose(h, arrays[p+"code"], atol=1e-11, rtol=0)
                        np.testing.assert_allclose(z, arrays[p+"head"], atol=1e-11, rtol=0)
                    met = metrics(test, h, z, encode(model, swapped))
                    if not met["numerically_resolved"]:
                        raise ValueError("Unresolved code: do not display or score it as a resolved fit.")
                    norms = np.linalg.norm(z, axis=1, keepdims=True)
                    if np.any(norms <= 1e-12):
                        raise ValueError("Head direction is undefined at the numerical floor.")
                    center = (z/norms).mean(axis=0)
                    np.testing.assert_allclose(z.shape[1]*met["direction_spread"]**2,
                                               1-center@center, atol=1e-12, rtol=0)
                    if not recompute:
                        for k, v in met.items():
                            np.testing.assert_allclose(v, fit["metrics"][k], rtol=0, atol=1e-9)
                    row = dict(design=name, policy=policy, method=method, seed=seed,
                               best_epoch=info["best_epoch"], validation_loss=info["validation_loss"])
                    row.update({k:met.get(k) for k in fields})
                    group.append(row)
                rows.extend(group)
                mean = dict(design=name, policy=policy, method=method)
                mean.update({k:np.mean([r[k] for r in group]) if group[0][k] is not None else None
                             for k in fields})
                table.append(mean)
    return arrays, rows, table, history


def export(out, a, rows, table, history):
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"runs.csv", rows)
    write_csv(out/"table_27_1.csv", table)
    write_csv(out/"history.csv", history)
    xy = []
    policies = SHOW[:1] if DESIGN == "surface" else SHOW[1:]
    methods = METHODS if DESIGN == "surface" else METHODS[1:]
    labels = a[DESIGN+"_test_color"]
    for method in methods:
        for policy in policies:
            code = a[prefix(DESIGN, policy, method, 0)+"code"]
            for i, (h, scaled) in enumerate(zip(code, display_code(code))):
                xy.append(dict(method=method, policy=policy, test_index=i, color_value=labels[i],
                               h1=h[0], h2=h[1], display_1=scaled[0], display_2=scaled[1]))
    write_csv(out/"coordinates.csv", xy)


def supplementary(history, path):
    """Show validation loss and both spreads on the first matched start."""
    policies = [p[0] for p in CONDITIONS[DESIGN]]
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 6.5), layout="constrained", sharex=True)
    headings = ("Validation loss", "Encoder spread", "Head-direction spread")
    for i, method in enumerate(METHODS):
        for j, field in enumerate(("validation_loss", "encoder_spread", "direction_spread")):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(headings[j])
            if j == 0:
                ax.set_ylabel(method)
            if i == 2:
                ax.set_xlabel("Epoch")
            if j or i == 0:
                ax.set_yscale("log")
            for c, policy in enumerate(policies):
                selected = [r for r in history if r["design"] == DESIGN and
                            r["policy"] == policy and r["method"] == method and int(r["seed"]) == 27000]
                ax.plot([int(r["epoch"]) for r in selected], [float(r[field]) for r in selected],
                        lw=1.6, color=POP[c], ls=("-", "--")[c], label=policy)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="outside lower center", frameon=False)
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


def area(fig, row, col):
    shape = np.array([131., 108.])
    ax = fig.add_axes([(32+180*col)/W, (211-154*row)/H, shape[0]/W, shape[1]/H])
    return ax, shape


def draw_code(fig, row, col, h, colors, title):
    ax, shape = area(fig, row, col)
    assert resolved(h) and len(h) == len(colors) == 600
    xy = display_code(h)
    span = shape*1.13*np.max(np.ptp(xy, axis=0)/shape)
    center = (xy.min(0)+xy.max(0))/2
    (left, bottom), (right, top) = center-span/2, center+span/2
    ax.set(xlim=(left, right), ylim=(bottom, top), xlabel="Code 1", ylabel="Code 2")
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_title(title, pad=6)
    order = np.random.default_rng(27112).permutation(len(xy))
    ax.scatter(*xy[order].T, c=colors[order], s=5.5, alpha=.84, edgecolors="none")
    print(title, "range", xy.min(0).round(2), xy.max(0).round(2))


def draw_spreads(fig, rows):
    ax, _ = area(fig, 1, 1)
    ax.set_title("(d) Representation spread", pad=6)
    ax.set(yscale="log", xlim=(-.51, 2.51), ylim=(1.1e-4, 9.5),
           xlabel="Method", ylabel="RMS spread")
    ax.set_xticks([0, 1, 2], ["(a)", "(b)", "(c)"])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_ylim(1e-4, 10)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", length=0, pad=4)
    ax.grid(axis="y", color="#D7E1E8", lw=.47, zorder=0)
    for j, method in enumerate(METHODS):
        group = [r for r in rows if r["policy"] == SHOW[0] and r["method"] == method]
        assert len(group) == 3
        x = j+np.array([-.184, 0., .184])
        h = np.array([r["encoder_spread"] for r in group])
        z = np.array([r["direction_spread"] for r in group])
        ax.vlines(x, z, h, color="#97ACBC", lw=.85, zorder=2)
        ax.scatter(x, h, c="#126E87", s=21, marker="o", zorder=3, edgecolors="white", linewidth=.4)
        ax.scatter(x, z, c="#BC5319", s=22, marker="D", zorder=3, edgecolors="white", linewidth=.4)
    symbols = [Line2D([], [], ls="", marker=m, color=c, markersize=5.6,
                      markeredgewidth=0, label=l) for m,c,l in
               [("o","#126E87","Encoder"), ("D","#BC5319","Head directions")]]
    fig.legend(handles=symbols, ncol=2, loc="center", bbox_to_anchor=(277/W, 15/H),
               frameon=False, handlelength=.9, handletextpad=.42, columnspacing=1.12,
               labelcolor=INK, fontsize=8)


def surface_plot(a, rows):
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white")
    colors = CMAP(NORM(a["surface_test_color"]))
    for j, method in enumerate(METHODS):
        h = a[prefix("surface", SHOW[0], method, 0)+"code"]
        draw_code(fig, j//2, j%2, h, colors, f"({chr(97+j)}) {method}")
    draw_spreads(fig, rows)
    cax = fig.add_axes([52/W, 17/H, 112/W, 5.6/H])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                       orientation="horizontal", ticks=np.pi*np.array([1.5, 3, 4.5]))
    bar.solids.set_rasterized(False)
    bar.ax.set_xticklabels([r"$3\pi/2$", r"$3\pi$", r"$9\pi/2$"])
    bar.ax.tick_params(length=1.7, pad=1.6, labelsize=8)
    bar.outline.set_visible(False)
    fig.text(44/W, 19.8/H, r"Roll $t$", ha="right", va="center", color=INK)
    return fig, bar.solids


def population_plot(a):
    fig = plt.figure(figsize=(W/72, H/72), facecolor="white")
    colors = POP[a["populations_test_color"].astype(int)]
    for row, method in enumerate(METHODS[1:]):
        for col, policy in enumerate(SHOW[1:]):
            j = 2*row+col
            subtitle = "generic" if not col else "aware"
            h = a[prefix("populations", policy, method, 0)+"code"]
            draw_code(fig, row, col, h, colors, f"({chr(97+j)}) {method}, {subtitle}")
    symbols = [Line2D([], [], linestyle="none", marker="o", markersize=6, markeredgewidth=0,
                      markerfacecolor=c, label=f"Population {i+1}") for i, c in enumerate(POP)]
    fig.legend(handles=symbols, ncol=2, loc="center", bbox_to_anchor=(.51, 16/H),
               frameon=False, handlelength=1., handletextpad=.42, labelcolor=INK)
    return fig, None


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
        fig, color_key = surface_plot(a, rows) if DESIGN == "surface" else population_plot(a)
        try:
            fig.savefig(pdf.with_suffix(".png"),dpi=240)
            if color_key is not None:
                # Overlapping neighboring bands prevents white seams in the PDF.
                color_key.set_edgecolor("face")
                color_key.set_linewidth(1.)
            if cmyk:
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    rgb=Path(temp)/"source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb,pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
        supplementary(history,folder/"diagnostics.svg")
    return pdf


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs"))
    parser.add_argument("--recompute",action="store_true",help="Train all 36 networks from scratch.")
    color=parser.add_mutually_exclusive_group()
    color.add_argument("--rgb",dest="cmyk",action="store_false")
    color.add_argument("--cmyk",dest="cmyk",action="store_true")
    parser.set_defaults(cmyk=False)
    print(main(**vars(parser.parse_args())))
