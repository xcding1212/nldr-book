"""Chapter 24: reconstruction, geometry, and nuisance variation.

An explicit float64 NumPy autoencoder makes the gradients and fitting rule
auditable. Clean signals, latent coordinates, and group labels are evaluation
variables only. They are not arguments to the training procedure.
"""

# %% Models, gradients, and train-only preprocessing
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from copy import deepcopy
from pathlib import Path
import json
import csv
import argparse
import subprocess
import tempfile
import shutil
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

CASE = "populations"
SEED = 24124
DATA = Path(__file__).resolve().parent/"data"
METHODS = ("PCA", "AE", "DAE")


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


def initialize(p, dimension=2, width=48, seed=0):
    if any(not isinstance(v, int) or v < 1 for v in (p, dimension, width)):
        raise ValueError("Layer sizes must be positive integers.")
    rng = np.random.default_rng(seed)
    sizes = (p, width, dimension, width, p)
    weights = [rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b))
               for a, b in zip(sizes[:-1], sizes[1:])]
    return dict(weights=weights, biases=[np.zeros(s) for s in sizes[1:]],
                mean=np.zeros(p), scale=1.0)


def forward(model, x, start=0, stop=4, cache=False):
    a = finite_matrix(x)
    if not 0 <= start < stop <= 4:
        raise ValueError("Invalid layer interval.")
    activations = [a]
    for j in range(start, stop):
        a = a @ model["weights"][j] + model["biases"][j]
        if j in (0, 2):
            a = np.tanh(a)
        activations.append(a)
    return (a, activations) if cache else a


def loss_gradient(model, inputs, targets, l2=1e-5):
    inputs, targets = finite_matrix(inputs), finite_matrix(targets)
    if inputs.shape != targets.shape or l2 < 0:
        raise ValueError("Matched inputs/targets and nonnegative ridge are required.")
    output, activations = forward(model, inputs, cache=True)
    residual = output-targets
    loss = .5*np.mean(np.sum(residual**2, axis=1))
    loss += .5*l2*sum(np.sum(w*w) for w in model["weights"])
    delta = residual/len(inputs)
    dw, db = [None]*4, [None]*4
    for j in range(3, -1, -1):
        if j in (0, 2):
            delta = delta*(1-activations[j+1]**2)
        dw[j] = activations[j].T @ delta + l2*model["weights"][j]
        db[j] = delta.sum(0)
        delta = delta @ model["weights"][j].T
    return float(loss), dw, db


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


def encode(model, x):
    x = finite_matrix(x)
    return forward(model, (x-model["mean"])/model["scale"], stop=2)


def decode(model, code):
    return model["mean"]+model["scale"]*forward(model, code, start=2)


def reconstruct(model, x):
    return decode(model, encode(model, x))


def train_autoencoder(train, validation, seed=0, corruption=0., dimension=2,
                      width=48, epochs=1200, batch_size=128, patience=120,
                      learning_rate=.001, l2=1e-5):
    train, validation = finite_matrix(train), finite_matrix(validation)
    if train.shape[1] != validation.shape[1] or corruption < 0:
        raise ValueError("Feature counts must match and corruption must be nonnegative.")
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("Positive epoch, batch, and patience budgets are required.")
    model = initialize(train.shape[1], dimension, width, seed)
    model["mean"], model["scale"] = standardizer(train)
    x = (train-model["mean"])/model["scale"]
    v = (validation-model["mean"])/model["scale"]
    shuffle_rng = np.random.default_rng(seed+10000)
    corruption_rng = np.random.default_rng(seed+20000)
    state, history = {}, []
    best, best_score, best_epoch = deepcopy(model), np.inf, 0
    for epoch in range(1, epochs+1):
        order = shuffle_rng.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            target = x[order[offset:offset+batch_size]]
            inputs = target+corruption*corruption_rng.standard_normal(target.shape)
            _, dw, db = loss_gradient(model, inputs, target, l2)
            adam_update(model["weights"]+model["biases"], dw+db, state, learning_rate)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            train_mse = float(np.mean((forward(model, x)-x)**2)*model["scale"]**2)
            val_mse = float(np.mean((forward(model, v)-v)**2)*model["scale"]**2)
            if not np.isfinite(train_mse+val_mse):
                raise FloatingPointError("Nonfinite training trajectory.")
            history.append(dict(epoch=epoch, train_mse=train_mse, validation_mse=val_mse))
            if val_mse < best_score-1e-9:
                best, best_score, best_epoch = deepcopy(model), val_mse, epoch
            if epoch-best_epoch >= patience:
                break
    info = dict(seed=seed, best_epoch=best_epoch, stopped_epoch=epoch,
                validation_mse=best_score, history=history, corruption=corruption,
                dimension=dimension, width=width, batch_size=batch_size,
                learning_rate=learning_rate, l2=l2, max_epochs=epochs, patience=patience)
    return best, info


def pca_fit(train, dimension=2):
    train = finite_matrix(train)
    if not isinstance(dimension, int) or not 1 <= dimension <= min(train.shape):
        raise ValueError("Invalid PCA dimension.")
    mean = train.mean(0)
    _, singular, vt = np.linalg.svd(train-mean, full_matrices=False)
    return dict(mean=mean, basis=vt[:dimension].T, singular=singular)


def pca_encode(model, x):
    return (finite_matrix(x)-model["mean"]) @ model["basis"]


def reparameterize(model, factors):
    factors = np.asarray(factors, dtype=float)
    d = model["weights"][1].shape[1]
    if factors.shape != (d,) or not np.isfinite(factors).all() or np.any(factors == 0):
        raise ValueError("An invertible diagonal latent transformation is required.")
    changed = deepcopy(model)
    changed["weights"][1] *= factors
    changed["biases"][1] *= factors
    changed["weights"][2] /= factors[:, None]
    return changed


# %% Independent designs and evaluation-only reference structures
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


def evaluate(test, code, reconstruction):
    result = dict(observed_mse=float(np.mean((reconstruction-test["x"])**2)),
                  clean_mse=float(np.mean((reconstruction-test["clean"])**2)),
                  retention=neighbor_retention(test["reference"], code))
    if test["group"] is not None:
        result["purity"] = group_purity(code, test["group"])
    return result


def run_design(name, master_seed, seeds=(0, 1, 2), epochs=1200):
    sizes = dict(train=1200, validation=300, test=600)
    data = {split: draw_design(name, n, master_seed+j)
            for j, (split, n) in enumerate(sizes.items())}
    pca = pca_fit(data["train"]["x"])
    z = pca_encode(pca, data["test"]["x"])
    reconstruction = pca["mean"]+z @ pca["basis"].T
    fits = {"PCA": [dict(code=z, reconstruction=reconstruction, model=pca,
                          info=dict(seed=None), metrics=evaluate(data["test"], z, reconstruction))]}
    for method, corruption in (("AE", 0.), ("DAE", .15)):
        fits[method] = []
        for seed in seeds:
            print(f"{name}: {method}, initialization {seed}", flush=True)
            model, info = train_autoencoder(data["train"]["x"], data["validation"]["x"],
                                            seed=24000+seed, corruption=corruption, epochs=epochs)
            z = encode(model, data["test"]["x"])
            reconstruction = decode(model, z)
            fits[method].append(dict(code=z, reconstruction=reconstruction, model=model,
                info=info, metrics=evaluate(data["test"], z, reconstruction)))
    return dict(name=name, master_seed=master_seed, sizes=sizes, data=data, fits=fits)


NAVY = "#14385C"
GROUPS = ("#126E87", "#D0711B")
WIDTH = 360
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.9, "text.color":NAVY,
         "axes.labelcolor": NAVY, "mathtext.fontset":"dejavusans", "pdf.fonttype":42,
         "xtick.color":NAVY, "ytick.color":NAVY, "axes.unicode_minus":True}


def draw(case, codes, colors):
    rolled = case=="surface"
    titles = ("(a)  Intrinsic reference" if rolled else "(a)  Scientific reference",
              "(b)  PCA", "(c)  Autoencoder", "(d)  Denoising autoencoder")
    h = 111
    span = h+26
    bottom = 32 if rolled else 23
    H = 2*span+bottom
    fig=plt.figure(figsize=(WIDTH/72,H/72),facecolor="white",dpi=180)
    for j,values in enumerate(codes):
        center = 87+186*(j%2)
        low = bottom+(1-j//2)*span
        ax=fig.add_axes([(center-81)/WIDTH,low/H,162/WIDTH,h/H])
        fig.text(center/WIDTH,(low+h+11.5)/H,titles[j],ha="center",va="center",
                 weight="bold",color=NAVY,fontsize=9.9)
        z=values-(values.min(axis=0)+values.max(axis=0))/2
        points_per_unit=min(155/np.ptp(z[:,0]),105/np.ptp(z[:,1]))
        z*=points_per_unit
        ax.set(xlim=(-81,81),ylim=(-h/2,h/2),aspect="equal")
        ax.set_axis_off()
        if rolled:
            dots=ax.scatter(*z.T,c=colors,cmap="viridis",norm=Normalize(1.5*np.pi,4.5*np.pi),
                            s=7 if j==0 else 9.2,linewidths=.16,edgecolors="white")
        else:
            ax.scatter(*z.T,c=np.array(GROUPS)[colors.astype(int)],
                       s=7.1 if j==0 else 10.1,linewidths=.25,edgecolors="white")
    if rolled:
        bar=fig.colorbar(dots,cax=fig.add_axes([99/WIDTH,18/H,162/WIDTH,5.7/H]),orientation="horizontal")
        bar.solids.set_rasterized(False)
        bar.set_ticks(np.array([1.5,3,4.5])*np.pi,labels=[r"$3\pi/2$",r"$3\pi$",r"$9\pi/2$"])
        bar.ax.tick_params(labelsize=8.4,length=2.4,width=.65,pad=2.5)
        bar.outline.set_linewidth(.35)
        bar.outline.set_edgecolor("#667885")
    else:
        handles=[Line2D([],[],marker="o",linestyle="none",markerfacecolor=c,markeredgewidth=0,
                        markersize=6.6,label=f"Population {i+1}") for i,c in enumerate(GROUPS)]
        fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,9.1/H),ncol=2,
                   handlelength=1,handletextpad=.4,fontsize=9.2,columnspacing=2.8,frameon=False)
    return fig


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


def from_archive():
    """Recreate every test code from the frozen parameters, without training."""
    test = draw_design(CASE, 600, SEED+2)
    fits = {method: [] for method in METHODS}
    histories = {}
    with (DATA/"history.csv").open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["method"],int(row["seed"]))
            histories.setdefault(key,[]).append(dict(epoch=int(row["epoch"]),
                train_mse=float(row["train_mse"]),validation_mse=float(row["validation_mse"])))
    settings = json.loads((DATA/"experiment.json").read_text(encoding="utf-8"))
    with np.load(DATA/"fit.npz",allow_pickle=False) as files:
        for key, value in test.items():
            if isinstance(value,np.ndarray):
                np.testing.assert_allclose(value,files["test_"+key],rtol=0,atol=1e-12)
                test[key] = files["test_"+key]
        for method in METHODS:
            for i,info in enumerate(settings["fits"][method]):
                k = f"{method}_{i}_"
                model = dict(mean=files[k+"mean"])
                if method=="PCA":
                    model["basis"] = files[k+"basis"]
                    z = pca_encode(model,test["x"])
                    rec = model["mean"]+z@model["basis"].T
                else:
                    info["history"] = histories[method,info["seed"]]
                    model.update(scale=float(files[k+"scale"]),
                                 weights=[files[k+f"weight{j}"] for j in range(4)],
                                 biases=[files[k+f"bias{j}"] for j in range(4)])
                    z = encode(model,test["x"])
                    rec = decode(model,z)
                np.testing.assert_allclose(z,files[k+"code"],rtol=0,atol=1e-11)
                np.testing.assert_allclose(rec,files[k+"reconstruction"],rtol=0,atol=1e-11)
                z,rec=files[k+"code"],files[k+"reconstruction"]
                fits[method].append(dict(code=z,reconstruction=rec,info=info,model=model,
                                         metrics=evaluate(test,z,rec)))
    return dict(name=CASE, data={"test":test}, fits=fits)


def write_csv(path, keys, rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.writer(handle,lineterminator="\n")
        writer.writerow(keys)
        writer.writerows(rows)


def export(result, folder):
    test=result["data"]["test"]
    keys=["observed_mse","clean_mse","retention"]
    if CASE=="populations":
        keys.append("purity")
    runs,summary,retained,history=[],[],[],[]
    points=[test["reference"]]
    print("Table 24.1 |",CASE,"|",*keys)
    for method in METHODS:
        fits=result["fits"][method]
        points.append(fits[0]["code"])
        samples=[]
        for fit in fits:
            seed=fit["info"]["seed"]
            metrics=[fit["metrics"][k] for k in keys]
            samples.append(metrics)
            runs.append([CASE,method,seed,*metrics])
            for r in fit["info"].get("history",[]):
                history.append([method,seed,r["epoch"],r["train_mse"],r["validation_mse"]])
            for k in (5,10,20,40):
                retained.append([method,seed,k,neighbor_retention(test["reference"],fit["code"],k)])
        row=[CASE,method]
        printed=[]
        for key,values in zip(keys,zip(*samples)):
            digits=5 if key.endswith("mse") else 3
            avg=np.mean(values)
            sd=np.std(values,ddof=1) if len(values)>1 else None
            row.extend([avg,sd])
            printed.append(f"{avg:.{digits}f}"+(f" +/- {sd:.{digits}f}" if sd is not None else ""))
        summary.append(row)
        print(method, " | ".join(printed))
    write_csv(folder/"table_rows.csv",["design","method"]+
              [k+s for k in keys for s in ("_mean","_sd")],summary)
    write_csv(folder/"history.csv",["method","seed","epoch","train_mse","validation_mse"],history)
    write_csv(folder/"retention.csv",["method","seed","k","retention"],retained)
    write_csv(folder/"runs.csv",["design","method","seed",*keys],runs)
    write_csv(folder/"coordinates.csv",["test_index","roll_parameter" if CASE=="surface" else "group"]+
              [m+"_"+a for m in ("reference",*METHODS) for a in ("1","2")],
              ([i,col,*coords] for i,(col,coords) in enumerate(zip(test["color"],np.column_stack(points)))))
    if CASE=="surface":
        fit=result["fits"]["AE"][0]
        transformed=reparameterize(fit["model"], [8.,1/8])
        delta=np.max(np.abs(reconstruct(transformed,test["x"])-fit["reconstruction"]))
        np.testing.assert_allclose(delta,0.,atol=1e-11)
        before=fit["metrics"]["retention"]
        after=neighbor_retention(test["reference"],encode(transformed,test["x"]))
        write_csv(folder/"rescaling.csv",["original_R10","transformed_R10","max_abs_difference"],
                  [[before,after,delta]])
        print(f"Compensated change: R10 {before:.3f} to {after:.3f}; max reconstruction change {delta:.3g}")
    return points


def diagnostics(result, path):
    """Supplementary loss curves and reference-neighbor retention, first fit only."""
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.35),layout="constrained")
    for method,color in zip(METHODS,("#45638A","#146F81","#BC610C")):
        fit=result["fits"][method][0]
        history=fit["info"].get("history",[])
        if history:
            for split,style in (("train","-"),("validation","--")):
                axes[0].plot([r["epoch"] for r in history],[r[split+"_mse"] for r in history],
                             style,color=color,label=method+" "+split,linewidth=1.6)
        ks=[5,10,20,40]
        axes[1].plot(ks,[neighbor_retention(result["data"]["test"]["reference"],fit["code"],k)
                         for k in ks],"o-",color=color,label=method,linewidth=1.8)
    axes[0].set(xlabel="Epoch",yscale="log",ylabel="Observed reconstruction MSE")
    axes[1].set(xlabel="Neighbors (k)",ylabel="Reference-neighbor retention",ylim=(0,1),xticks=ks)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=8)
    fig.savefig(path,format="svg",metadata={"Date":None})
    plt.close(fig)


def main(output_dir="outputs", *, recompute=False, cmyk=False):
    folder=Path(output_dir).resolve()
    if folder==DATA or folder.is_relative_to(DATA) or folder/"data"==DATA:
        raise ValueError("Choose an output directory separate from the archived data.")
    (folder/"data").mkdir(exist_ok=True,parents=True)
    result=run_design(CASE,SEED) if recompute else from_archive()
    codes=export(result,folder/"data")
    pdf=folder/("autoencoder_"+CASE+"_layouts.pdf")
    with plt.rc_context(STYLE):
        fig=draw(CASE,codes,result["data"]["test"]["color"])
        try:
            fig.savefig(pdf.with_suffix(".png"),dpi=240)
            if cmyk:
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    rgb=Path(temp)/"source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb,pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
        diagnostics(result,folder/"diagnostics.svg")
    return pdf


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs"))
    parser.add_argument("--recompute",action="store_true",help="Train all six networks from scratch.")
    color=parser.add_mutually_exclusive_group()
    color.add_argument("--rgb",dest="cmyk",action="store_false")
    color.add_argument("--cmyk",dest="cmyk",action="store_true")
    parser.set_defaults(cmyk=False)
    print(main(**vars(parser.parse_args())))
