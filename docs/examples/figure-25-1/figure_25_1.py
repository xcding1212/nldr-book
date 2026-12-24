"""Figure 25.1 and Table 25.1: posterior means and probability contours.

Run with the included archive or use --recompute to train all twelve models.
The reference coordinates and group labels are used only in evaluation.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from copy import deepcopy
from pathlib import Path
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

from matplotlib.patches import Ellipse
import matplotlib.patheffects as pe

DATA = Path(__file__).resolve().parent / "data"
NAVY, INK, AXIS = "#14385c", "#294861", "#8093A1"
PALETTE = ("#126E87", "#D0711B")
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.4, "text.color": NAVY,
         "mathtext.fontset": "dejavusans", "axes.labelcolor": INK, "pdf.fonttype": 42,
         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": AXIS,
         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .64,
         "axes.titleweight": "bold", "axes.titlesize": 9.6, "axes.titlecolor": NAVY}
DESIGNS = ["surface", "populations"]
METRICS = ["observed_mse","expected_mse","kl","retention","purity","negative_elbo"]


def gap(x):
    return np.abs(x[:,1]-.6*x[:,0]**2)<.14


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


def evaluate(test, code, reconstruction):
    result = dict(observed_mse=float(np.mean((reconstruction-test["x"])**2)),
                  clean_mse=float(np.mean((reconstruction-test["clean"])**2)),
                  retention=neighbor_retention(test["reference"], code))
    if test["group"] is not None:
        result["purity"] = group_purity(code, test["group"])
    return result


PARAMETERS = ("we", "be", "wm", "bm", "wv", "bv", "wd", "bd", "wo", "bo")


def initialize(p, dimension=2, width=48, seed=0, tau=.15):
    if any(not isinstance(k, int) or k < 1 for k in (p, dimension, width)) or tau <= 0:
        raise ValueError("Positive layer sizes and observation scale are required.")
    rng = np.random.default_rng(seed)
    def weight(a, b):
        return rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b))
    return dict(we=weight(p, width), be=np.zeros(width),
                wm=weight(width, dimension), bm=np.zeros(dimension),
                wv=weight(width, dimension), bv=np.zeros(dimension),
                wd=weight(dimension, width), bd=np.zeros(width),
                wo=weight(width, p), bo=np.zeros(p), mean=np.zeros(p),
                scale=1., tau=float(tau))


def posterior_standardized(model, x):
    h = np.tanh(finite_matrix(x) @ model["we"]+model["be"])
    return h @ model["wm"]+model["bm"], h @ model["wv"]+model["bv"]


def posterior(model, x):
    return posterior_standardized(model, (finite_matrix(x)-model["mean"])/model["scale"])


def decode_standardized(model, z):
    return np.tanh(finite_matrix(z) @ model["wd"]+model["bd"]) @ model["wo"]+model["bo"]


def decode(model, z):
    return model["mean"]+model["scale"]*decode_standardized(model, z)


def gaussian_kl(mu, logvar):
    mu, logvar = finite_matrix(mu), finite_matrix(logvar)
    if mu.shape != logvar.shape:
        raise ValueError("Posterior parameters must have matching shapes.")
    return .5*np.sum(mu*mu+np.exp(logvar)-1-logvar, axis=1)


def loss_gradient(model, x, epsilon, beta=1.):
    x, epsilon = finite_matrix(x), finite_matrix(epsilon)
    if epsilon.shape != (len(x), len(model["bm"])) or beta <= 0:
        raise ValueError("Matched latent noise and positive KL weight are required.")
    h = np.tanh(x @ model["we"]+model["be"])
    mu, v = h @ model["wm"]+model["bm"], h @ model["wv"]+model["bv"]
    sd = np.exp(.5*v)
    z = mu+sd*epsilon
    a = np.tanh(z @ model["wd"]+model["bd"])
    output = a @ model["wo"]+model["bo"]
    r, n, tau = output-x, len(x), model["tau"]
    # Omit only the parameter-independent Gaussian normalization in fitting.
    loss = np.mean(np.sum(r*r, axis=1)/(2*tau*tau)+beta*gaussian_kl(mu, v))
    dout = r/(n*tau*tau)
    da = (dout @ model["wo"].T)*(1-a*a)
    dz = da @ model["wd"].T
    dmu = dz+beta*mu/n
    dv = .5*dz*sd*epsilon+.5*beta*(np.exp(v)-1)/n
    dh = (dmu @ model["wm"].T+dv @ model["wv"].T)*(1-h*h)
    gradients = dict(wo=a.T @ dout, bo=dout.sum(0), wd=z.T @ da, bd=da.sum(0),
        wm=h.T @ dmu, bm=dmu.sum(0), wv=h.T @ dv, bv=dv.sum(0),
        we=x.T @ dh, be=dh.sum(0))
    return float(loss), gradients


def noise_bank(n, d, draws=16, seed=0):
    if draws < 2 or draws % 2:
        raise ValueError("Use a positive even number of antithetic draws.")
    e = np.random.default_rng(seed).standard_normal((draws//2, n, d))
    return np.concatenate((e, -e), axis=0)


def diagnostics(model, x, epsilon):
    x = finite_matrix(x)
    mu, v = posterior(model, x)
    epsilon = np.asarray(epsilon, dtype=float)
    if epsilon.ndim != 3 or epsilon.shape[1:] != mu.shape or not np.isfinite(epsilon).all():
        raise ValueError("Monte Carlo noise has shape (draws, objects, dimension).")
    codes = mu[None]+np.exp(.5*v)[None]*epsilon
    recon = decode(model, codes.reshape(-1, mu.shape[1])).reshape(len(epsilon), *x.shape)
    sq = np.sum((recon-x[None])**2, axis=2)
    sd = model["scale"]*model["tau"]
    nll = x.shape[1]*np.log(np.sqrt(2*np.pi)*sd)+sq/(2*sd*sd)
    kl = gaussian_kl(mu, v)
    return dict(expected_mse=float(sq.mean()/x.shape[1]),
                kl=float(kl.mean()), negative_elbo=float(nll.mean()+kl.mean()),
                mean_reconstruction=decode(model, mu),
                posterior_predictive_mean=recon.mean(0), code=mu, logvar=v,
                coordinate_kl=np.mean(.5*(mu*mu+np.exp(v)-1-v), axis=0).tolist(),
                mean_code_variance=mu.var(0).tolist(),
                mean_posterior_variance=np.exp(v).mean(0).tolist())


def train_vae(train, validation, seed=0, beta=1., dimension=2, width=48,
              tau=.15, epochs=1500, batch_size=128, patience=200, learning_rate=.001):
    train, validation = finite_matrix(train), finite_matrix(validation)
    if train.shape[1] != validation.shape[1] or beta <= 0:
        raise ValueError("Matched feature counts and a positive KL weight are required.")
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("Positive training budgets are required.")
    model = initialize(train.shape[1], dimension, width, seed, tau)
    model["mean"], model["scale"] = standardizer(train)
    x = (train-model["mean"])/model["scale"]
    shuffle = np.random.default_rng(seed+10000)
    noise = np.random.default_rng(seed+20000)
    # A fixed bank reduces checkpoint noise; it never uses the test set.
    bank = noise_bank(len(validation), dimension, draws=8, seed=25080)
    state, history = {}, []
    best, best_score, best_epoch = deepcopy(model), np.inf, 0
    for epoch in range(1, epochs+1):
        order = shuffle.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            batch = x[order[offset:offset+batch_size]]
            _, gradients = loss_gradient(model, batch, noise.standard_normal((len(batch), dimension)), beta)
            adam_update([model[k] for k in PARAMETERS], [gradients[k] for k in PARAMETERS],
                        state, learning_rate)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            d = diagnostics(model, validation, bank)
            score = d["negative_elbo"]+(beta-1)*d["kl"]
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite variational fitting trajectory.")
            history.append(dict(epoch=epoch, validation_objective=score,
                negative_elbo=d["negative_elbo"], kl=d["kl"], expected_mse=d["expected_mse"]))
            if score < best_score-1e-8:
                best, best_score, best_epoch = deepcopy(model), score, epoch
            if epoch-best_epoch >= patience:
                break
    info = dict(seed=seed, beta=beta, tau=tau, dimension=dimension, width=width,
        max_epochs=epochs, batch_size=batch_size, patience=patience, learning_rate=learning_rate,
        validation_draws=8, validation_seed=25080, best_epoch=best_epoch,
        stopped_epoch=epoch, best_validation_objective=best_score, history=history)
    return best, info


def generate(model, n=600, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, len(model["bm"])))
    means = decode(model, z)
    samples = means+model["scale"]*model["tau"]*rng.standard_normal(means.shape)
    return dict(prior_code=z, decoder_mean=means, observation=samples)


SEEDS = (25000, 25001, 25002)
GAP_NAMES = ("observed", "plug", "prior_mean", "generated")
CONTOURS = np.array([25, 145, 265, 385, 505])


def evaluate_models(recompute):
    """Use the original splits. Validation, not the test set, selects checkpoints."""
    saved = {}
    if not recompute:
        with np.load(DATA / "fit.npz", allow_pickle=False) as archive:
            saved = dict(archive)
    arrays, rows, history = {}, [], []
    if not recompute:
        with (DATA / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
    bank = noise_bank(600, 2, draws=32, seed=25090)
    for name, seed in zip(DESIGNS, (24024, 24124)):
        data = {part: draw_design(name, n, seed+i)
                for i, (part, n) in enumerate((("train",1200), ("validation",300), ("test",600)))}
        if not recompute:
            for part, values in data.items():
                np.testing.assert_allclose(values["x"], saved[f"{name}_{part}_x"], rtol=0, atol=1e-12)
        test = data["test"]
        for k in ("x","color","group"):
            arrays[name+"_test_"+k] = test[k]
        for beta in (1,4):
            for j, init in enumerate(SEEDS):
                p = f"{name}_beta{beta}_{j}_"
                if recompute:
                    print(f"Fitting {name}: beta={beta}, seed={init}", flush=True)
                    model, info = train_vae(data["train"]["x"], data["validation"]["x"], init, beta)
                    history.extend(dict(design=name, beta=beta, seed=init, **rec) for rec in info["history"])
                else:
                    model = {k:saved[p+k] for k in PARAMETERS+("mean","scale","tau")}
                fit = diagnostics(model, test["x"], bank)
                sample = generate(model, n=600, seed=25100)
                for k in ("code","logvar","mean_reconstruction","posterior_predictive_mean"):
                    arrays[p+k] = fit[k]
                arrays.update({p+k:val for k,val in sample.items()})
                if not recompute:
                    for k in ("code","logvar","mean_reconstruction","posterior_predictive_mean",
                              "prior_code","decoder_mean","observation"):
                        np.testing.assert_allclose(arrays[p+k], saved[p+k], rtol=0, atol=1e-11)
                values = evaluate(test,fit["code"],fit["mean_reconstruction"])
                values.update({k:fit[k] for k in ("expected_mse","kl","negative_elbo")})
                area = 2*np.pi*np.log(10)*np.exp(.5*fit["logvar"].sum(axis=1))
                row = dict(design=name,beta=beta,seed=init,
                           **{k:values.get(k) for k in METRICS},median_area=np.median(area))
                if name=="populations":
                    clouds = (test["x"], fit["mean_reconstruction"], sample["decoder_mean"], sample["observation"])
                    for k,x in zip(GAP_NAMES,clouds):
                        row[k+"_gap"] = int(gap(x).sum())
                rows.append(row)
    return arrays, rows, history


def write_rows(file, data):
    with file.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out,fieldnames=data[-1].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def export(folder, arrays, rows, history):
    write_rows(folder/"runs.csv",rows)
    write_rows(folder/"history.csv",history)
    grouped, gaps = [], []
    print("Table 25.1: design | beta | plug-in | MC | KL | R10 | P10")
    for name in DESIGNS:
        for beta in (1,4):
            group = [r for r in rows if r["design"]==name and r["beta"]==beta]
            row = dict(design=name,beta=beta)
            for k in METRICS:
                v = [r[k] for r in group if r[k] is not None]
                row[k+"_mean"] = np.mean(v) if v else None
                row[k+"_sd"] = np.std(v,ddof=1) if v else None
            grouped.append(row)
            formatted = []
            for k in METRICS[:5]:
                avg = row[k+"_mean"]
                places = 5 if k.endswith("mse") else 3
                formatted.append("--" if avg is None else f"{avg:.{places}f}")
            print(name, beta, " | ".join(formatted))
    for r in rows:
        if r["design"]=="populations":
            for panel,k in zip("abcd",GAP_NAMES):
                count=r[k+"_gap"]
                gaps.append(dict(beta=r["beta"],seed=r["seed"],panel=panel,source=k,
                                 inside=count,total=600,percent=100*count/600))
                if r["seed"]==SEEDS[0] and r["beta"]==1:
                    print(f"{k}: {count}/600 ({count/600:.1%} in gap)")
    write_rows(folder/"gap_counts.csv",gaps)
    write_rows(folder/"table_25_1.csv",grouped)
    write_rows(folder/"coordinates.csv",coordinates(arrays))


def supplementary(rows,history,path):
    """Validation trajectories and scores for the selected fits, not tuning curves."""
    fig,axs=plt.subplots(2,2,figsize=(9.5,6.0),layout="constrained")
    for col,case in enumerate(DESIGNS):
        for beta,color,mark in zip((1,4),PALETTE,("o","s")):
            hist=[r for r in history if r["design"]==case and int(r["beta"])==beta and int(r["seed"])==SEEDS[0]]
            axs[0,col].plot([int(h["epoch"]) for h in hist],[float(h["kl"]) for h in hist],
                            color=color,label=rf"$\beta={beta}$",lw=1.8)
            pts=[r for r in rows if r["design"]==case and r["beta"]==beta]
            axs[1,col].scatter([r["kl"] for r in pts],[r["expected_mse"] for r in pts],
                               s=42,color=color,marker=mark)
        axs[0,col].set(xlabel="Epoch",ylabel="Validation KL per object")
        axs[0,col].legend(loc="lower center",title=case.capitalize(),bbox_to_anchor=(.5,1.01),
                          frameon=False,ncol=2)
        axs[1,col].set(xlabel="Test KL per object",ylabel="Expected reconstruction MSE")
    fig.savefig(path,format="svg",metadata={"Date":None})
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


def axes(fig,xywh):
    w,h = fig.get_size_inches()*72
    ax=fig.add_axes(np.array(xywh)/[w,h,w,h])
    ax.tick_params(length=2.4,width=.6,pad=2.1,labelsize=8)
    return ax


def coordinates(a):
    out=[]
    for case in DESIGNS:
        for beta in (1,4):
            p=f"{case}_beta{beta}_0_"
            for i,(z,v) in enumerate(zip(a[p+"code"],a[p+"logvar"])):
                r=np.sqrt(2*np.log(10))*np.exp(.5*v)
                color=a[case+"_test_color"][i]
                out.append(dict(design=case,beta=beta,index=i,mean_1=z[0],mean_2=z[1],
                                radius_1=r[0],radius_2=r[1],draw_outline=int(i in CONTOURS),
                                roll_parameter=color if case=="surface" else None,
                                group=int(color) if case=="populations" else None))
    return out


def embedding(a):
    w,h=360,391
    fig=plt.figure(figsize=(w/72,h/72),facecolor="white")
    idx=CONTOURS
    print("Contour indices (zero-based)",idx)
    for i in range(4):
        case=DESIGNS[i//2]
        roll=i<2
        beta=(1,4)[i%2]
        key=f"{case}_beta{beta}_0_"
        z=a[key+"code"]
        radii=np.sqrt(2*np.log(10))*np.exp(.5*a[key+"logvar"][idx])
        lim=3.08 if roll else 2.65
        for b in (1,4):
            key2=f"{case}_beta{b}_0_"
            coords=a[key2+"code"]
            ext=np.sqrt(2*np.log(10))*np.exp(.5*a[key2+"logvar"][idx])
            lim=max(lim,np.abs(coords).max()+.22,(np.abs(coords[idx])+ext).max()+.22)
        ax=axes(fig,[24+181*(i%2),235 if roll else 37,143,135])
        ax.set(aspect="equal",xlim=(-lim,lim),ylim=(-lim+.14,lim-.14),
               xticks=[-2,0,2],yticks=[-2,0,2])
        name="Surface" if roll else "Populations"
        ax.set_title("("+chr(97+i)+")  "+name+rf",  $\beta={beta}$",pad=6)
        if roll:
            dots=ax.scatter(*z.T,c=a[case+"_test_color"],cmap="viridis",s=7.5,
                            linewidths=.18,edgecolors="white",norm=Normalize(1.5*np.pi,4.5*np.pi))
        else:
            ax.scatter(*z.T,c=np.array(PALETTE)[a[case+"_test_group"].astype(int)],
                       s=8.4,linewidths=.22,edgecolors="white")
        for j,r in zip(idx,radii):
            e=Ellipse(z[j],*(2*r),edgecolor="#152837",lw=.86,facecolor="none",zorder=4)
            e.set_path_effects([pe.Stroke(linewidth=1.85,foreground="white"),pe.Normal()])
            ax.add_patch(e)
    cax=fig.add_axes([108/w,211/h,144/w,5/h])
    cb=fig.colorbar(dots,cax=cax,orientation="horizontal")
    cb.set_ticks([1.5*np.pi,3*np.pi,4.5*np.pi],labels=[r"$3\pi/2$",r"$3\pi$",r"$9\pi/2$"])
    cb.ax.tick_params(length=2,pad=1.6,labelsize=8)
    cb.outline.set_linewidth(.38)
    handles=[Line2D([],[],marker="o",linestyle="none",markerfacecolor=c,markeredgewidth=0,
                    markersize=6.2,label=f"Population {i+1}") for i,c in enumerate(PALETTE)]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,9/h),ncol=2,
               handlelength=1,handletextpad=.4,columnspacing=2.4,fontsize=8.8,frameon=False)
    return fig


def main(output_dir="outputs", *, recompute=False, cmyk=False):
    folder=Path(output_dir).resolve()
    if folder==DATA or folder.is_relative_to(DATA) or folder/"data"==DATA:
        raise ValueError("Choose an output directory separate from the archived data.")
    (folder/"data").mkdir(exist_ok=True,parents=True)
    a, rows, history = evaluate_models(recompute)
    export(folder/"data", a, rows, history)
    pdf = folder/"vae_posterior_comparison.pdf"
    with plt.rc_context(STYLE):
        fig=embedding(a)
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
