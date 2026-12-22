"""Figure 15.1. Chords, arcs and affine tangent planes."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Polygon
import numpy as np

W, H = 334, 168
NAVY, INK = "#16365B", "#152F49"
TEAL, OCHRE = "#007C7D", "#BF5510"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
         "pdf.fonttype": 42, "ps.fonttype": 42, "lines.solid_capstyle": "round"}


def label(ax, at, text, color=INK, size=11, title=False):
    ax.text(*at, text, color=color, fontsize=size, ha="center", va="center",
            weight="bold" if title else "normal", zorder=12)


def dot(ax, at, r, color=INK):
    ax.add_patch(Circle(at, r, facecolor=color, edgecolor="white", lw=.57, zorder=10))


def circle_example(ax):
    o, r = np.array([82., 75.]), 59
    x, y = o - [r, 0], o + [r, 0]
    t = np.linspace(0, np.pi, 241)
    for sign, color, lw in ((-1, "#B7C9D3", 1.05), (1, TEAL, 1.95)):
        ax.plot(o[0]+r*np.cos(t), o[1]+sign*r*np.sin(t), lw=lw, color=color)
    ax.plot(*np.array([x, y]).T, color=OCHRE, lw=1.52)
    end = o + r*np.array([np.cos(np.pi/6), np.sin(np.pi/6)])
    ax.plot(*np.array([o, end]).T, lw=.8, color="#637D90", ls=(0,(3,2)))
    dot(ax, o, 1.65)
    dot(ax, x, 2.45)
    dot(ax, y, 2.45)
    label(ax, x + [-8,.3], r"$x$", size=12)
    label(ax, y + [8,.3], r"$y$", size=12)
    label(ax, o + [0,-8], r"$O$", size=10.1)
    label(ax, o + [32,9.5], r"$R$", size=10.9)
    label(ax, o + [-3,32], r"$d_{\mathcal{M}}(x,y)=\pi R$", TEAL, 11.7)
    label(ax, o + [0,-28], r"$\Vert x-y\Vert_2=2R$", OCHRE, 11.7)
    return {"circle_radius": np.array(r), "endpoints": np.stack([x-o, y-o])}


def sphere(ax, o, r):
    # Nested disks keep the highlight in the vector artwork.
    dark, light = [np.array(to_rgb(c)) for c in ("#B0C8D6", "#F6FBFC")]
    for f in np.linspace(0, 1, 145):
        fill = dark + (light-dark)*(1-(1-f)**2.25)
        ax.add_patch(Circle(o + f*r*np.array([-.27,.46]), r*(1-f),
                            facecolor=fill, lw=0, zorder=1))
    pitch = np.deg2rad(17)
    def grid(lat, lon, width=.3):
        u = np.cos(lat)*np.sin(lon)
        v = np.sin(lat)*np.cos(pitch) - np.cos(lat)*np.cos(lon)*np.sin(pitch)
        depth = np.sin(lat)*np.sin(pitch) + np.cos(lat)*np.cos(lon)*np.cos(pitch)
        x, y = np.where(depth >= 0, np.array([u,v]), np.nan)
        ax.plot(o[0]+r*x, o[1]+r*y, color="#93AFBF", alpha=.52, lw=width, zorder=2)
    for lat in np.arange(-60,90,30):
        grid(np.deg2rad(lat),np.linspace(-np.pi,np.pi,721),.42 if lat==0 else .29)
    for lon in np.arange(-165,180,30):
        grid(np.linspace(-np.pi/2,np.pi/2,361),np.deg2rad(lon))
    ax.add_patch(Circle(o, r, facecolor="none", edgecolor="#8BA9BA", lw=.63, zorder=3))


def tangent(ax, o, r, name, phi, depth, turn, color, wash, text, stem, vector, offset, voffset):
    # Construct both tangent directions in 3D before orthographic projection.
    phi, turn = np.deg2rad([phi,turn])
    rho = np.sqrt(1-depth**2)
    normal = np.array([rho*np.cos(phi), rho*np.sin(phi), depth])
    e = np.array([-np.sin(phi), np.cos(phi), 0.])
    if name == "x":
        e = -e
    f = np.array([depth*np.cos(phi),depth*np.sin(phi),-rho])
    a = np.cos(turn)*e + np.sin(turn)*f
    b = -np.sin(turn)*e + np.cos(turn)*f
    p = r*normal
    corners = np.array([p + i*26*a + j*22*b for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
    np.testing.assert_allclose(corners@normal, r, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(a@normal, 0., atol=1.e-12)
    base = o + p[:2]
    rim = o + corners[:,:2]
    ax.plot(*np.array([o,base]).T, lw=.86, ls=(0,(2.6,1.85)), color="#4C697B", zorder=4)
    ax.add_patch(Polygon(rim, facecolor=wash, alpha=.78, lw=0, zorder=5))
    ax.add_patch(Polygon(rim, facecolor="none", edgecolor=color, lw=.87, zorder=6))
    label(ax, text, "$"+name+"+T_"+name+r"\mathcal{M}$", color, 11.0)
    edge = (rim[2]+rim[3])/2
    ax.plot(*np.array([stem,edge]).T, color=color, lw=.63, zorder=7)
    tip = base+20*a[:2]
    ax.annotate("", xy=tip, xytext=base, zorder=9,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=9.3, color=color,
                                lw=1.65, shrinkA=0, shrinkB=0))
    dot(ax,base,2.4)
    label(ax,base+offset,"$"+name+"$",INK,11.5)
    label(ax,tip+voffset,"$"+vector+"$",color,12)
    return {name: p, vector: 20*a, "plane_" + name: corners}


def draw():
    fig = plt.figure(figsize=(W/72,H/72), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(0,H), aspect="equal")
    ax.set_axis_off()
    label(ax, [82,159], "(a) Ambient and intrinsic distances", NAVY, 8.0, True)
    label(ax, [251,159], "(b) Tangent planes on a sphere", NAVY, 8.0, True)
    geometry = circle_example(ax)
    o = np.array([250.,75.])
    radius = 55
    sphere(ax, o, radius)
    geometry["sphere_radius"] = np.array(radius)
    geometry.update(tangent(ax,o,radius,"x",137,.56,20,TEAL,"#A9E1D9",
            (195,137),(195,130),"v",(-9,-2),(-7.3,-1.3)))
    geometry.update(tangent(ax,o,radius,"y",-55,.56,25,OCHRE,"#FFDCAD",
            (299,12),(289,18),"w",(-1,-7.8),(-4.4,5.6)))
    dot(ax,o,1.48,"#4C697B")
    fig.canvas.draw()
    for item in ax.texts:
        if item.get_text():
            bounds = item.get_window_extent().transformed(fig.transFigure.inverted())
            assert 0 < bounds.x0 < bounds.x1 < 1 and 0 < bounds.y0 < bounds.y1 < 1, item.get_text()
    return fig, geometry


def check_geometry(data):
    """Use coordinates centered at the corresponding circle or sphere center."""
    radius = float(data["circle_radius"])
    x, y = data["endpoints"]
    chord = np.linalg.norm(x-y)
    np.testing.assert_allclose(x, -y)
    np.testing.assert_allclose(chord, 2*radius)
    sphere_radius = float(data["sphere_radius"])
    for point, vector in (("x", "v"), ("y", "w")):
        p = data[point]
        corners = data["plane_" + point]
        np.testing.assert_allclose(np.linalg.norm(p), sphere_radius)
        np.testing.assert_allclose(corners.mean(axis=0), p)
        np.testing.assert_allclose((corners-p) @ p, 0, atol=1e-10)
        np.testing.assert_allclose(data[vector] @ p, 0, atol=1e-10)
    return {
        "figure": "15.1",
        "circle": {"radius": radius, "ambient_distance": float(chord),
                   "intrinsic_distance": float(np.pi * radius)},
        "sphere": {"radius": sphere_radius, "projection": "orthographic onto axes 1 and 2",
                   "tangent_vectors": {"x": "v", "y": "w"}},
        "source": "Deterministic geometric construction, not sampled data.",
    }


def to_cmyk(rgb, output):
    gs = os.environ.get("GHOSTSCRIPT_BIN") or next(
        (p for cmd in ("gswin64c", "gswin32c", "gs", "mgs")
         if (p := shutil.which(cmd))), None)
    if not gs:
        raise RuntimeError("Set GHOSTSCRIPT_BIN or install Ghostscript for --cmyk.")
    subprocess.run([
        gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.3", "-dPDFSETTINGS=/prepress",
        "-r600", "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
        "-dColorImageFilter=/FlateEncode",
        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK",
        "-dOverrideICC", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(rgb),
    ], check=True)


def main(output_dir="outputs", *, cmyk=False):
    out = Path(output_dir)
    if (out / "data").resolve() == Path(__file__).resolve().parent / "data":
        raise ValueError("Choose a separate output directory to protect the reference data.")
    (out / "data").mkdir(parents=True, exist_ok=True)
    pdf = out / "graph_geometry_schematic.pdf"
    with plt.rc_context(STYLE):
        fig, data = draw()
        try:
            info = check_geometry(data)
            fig.savefig(pdf.with_suffix(".png"), dpi=324)
            if cmyk:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    rgb = Path(temp) / "source.pdf"
                    fig.savefig(rgb)
                    to_cmyk(rgb, pdf)
            else:
                fig.savefig(pdf)
        finally:
            plt.close(fig)
    np.savez_compressed(out / "data/geometry.npz", **data)
    (out / "data/geometry.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--rgb", dest="cmyk", action="store_false")
    color.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=False)
    args = parser.parse_args()
    print(main(args.output_dir, cmyk=args.cmyk))
