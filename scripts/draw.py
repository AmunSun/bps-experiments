"""Rebuild the three experiment figures from the recorded summaries.
Run via python reproduce.py from the repository root.
"""

import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paths import ROOT

DATA = ROOT
teal, rust, blue, gold = "#006c63", "#ae4419", "#305b9a", "#af700e"
ink, slate, rose, violet = "#172d41", "#516477", "#b13050", "#734696"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#8294a5",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": slate,
        "ytick.color": slate,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.labelpad": 3,
        "axes.titleweight": "bold",
        "axes.titlesize": 9.3,
        "legend.frameon": False,
        "legend.fontsize": 7.6,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.52,
        "legend.borderaxespad": 0.25,
        "legend.labelspacing": 0.45,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dbe3e9",
        "grid.linewidth": 0.6,
        "axes.titlepad": 7,
    }
)


def finish(fig, name):
    for ax in fig.axes:
        ax.minorticks_off()
    fig.savefig(ROOT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def line(ax, x, y, label, color, marker="o", style="-", err=None, fill=True):
    ax.errorbar(
        x,
        y,
        yerr=err,
        label=label,
        lw=1.45,
        linestyle=style,
        color=color,
        marker=marker,
        ms=4,
        markeredgewidth=0.9,
        markerfacecolor=color if fill else "white",
        capsize=2,
        elinewidth=0.9,
        zorder=3,
    )


def tolerance(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.09, 5.6e-7)
    ax.set_xticks(
        [0.05, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
        ["0.05", r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$", r"$10^{-5}$", r"$10^{-6}$"],
    )
    ax.set_xlabel(r"Target TV tolerance $\varepsilon$  (tighter →)")


def costs():
    with (DATA / "costs.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.47))
    fig.subplots_adjust(left=0.107, right=0.98, bottom=0.205, top=0.855, wspace=0.42)
    for ax, title, yname in [
        (a, "A   Changing the bounce clock", "Block queries per output"),
        (b, "B   Restarts vs. finer smoothing", "Block queries per output"),
    ]:
        ax.set_title(title, loc="left")
        ax.set_yscale("log")
        ax.set_ylabel(yname)
    for ax, key, name, color, mark, style in [
        (a, "window", "Windowed BPS", rust, "s", "--"),
        (a, "anchors", "TR-BPS", teal, "o", "-"),
        (b, "smooth", "Direct smoothing", rust, "s", "--"),
        (b, "corrected", "TR-BPS", teal, "o", "-"),
    ]:
        x, y, lo, hi = np.array(
            [
                [float(row[k]) for k in ("x", "estimate", "lower", "upper")]
                for row in rows
                if row["method"] == key
            ]
        ).T
        line(ax, x, y, name, color, mark, style, [y - lo, hi - y], fill=(color == teal))
    a.set_xscale("log", base=2)
    a.set(xlabel=r"Dimension $d$", xlim=(3.1, 338), ylim=(43, 5800))
    a.set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
    a.set_yticks([50, 100, 300, 1000, 3000], ["50", "100", "300", "1,000", "3,000"])
    tolerance(b)
    b.set_ylim(920, 119000)
    b.set_yticks([1000, 3000, 10000, 30000, 100000], ["1k", "3k", "10k", "30k", "100k"])
    for ax in (a, b):
        ax.legend(loc="upper left")
    finish(fig, "comparison")


def ablations():
    def read(f):
        return np.genfromtxt(DATA / f, names=True, delimiter=",")

    c, d, ref = read("terminal.csv"), read("ball.csv"), read("reference.csv")
    fig, ((a, b), (e, f)) = plt.subplots(2, 2, figsize=(6.5, 4.9))
    fig.subplots_adjust(
        left=0.106, right=0.979, bottom=0.098, top=0.925, wspace=0.37, hspace=0.57
    )
    for ax, title in [
        (a, "C1   Gap versus cost"),
        (b, "C2   Gap at matched horizons"),
        (e, r"D1   Fixed scale  $\eta=1/2$"),
        (f, r"D2   At least 50% acceptance"),
    ]:
        ax.set_title(title, loc="left")
    for k, label, color, mark, style in [
        ("off", "Test off", rust, "s", "--"),
        ("on", "Test on", teal, "o", "-"),
    ]:
        for ax in (a, b):
            late = c["T"] >= 64 if ax == b else c["T"] > 0
            x = c["T"] if ax == b else c["cost_" + k]
            line(
                ax,
                x[late],
                1e4 * c["err_" + k][late],
                label,
                color,
                mark,
                style,
                1e4 * c["err_" + k + "_halfwidth"][late],
                fill=k == "on",
            )
    for ax in (a, b):
        ax.set_ylabel(r"Signed gap  ($10^{-4}$)")
        ax.axhline(1e4 * ref["gap"], color=rust, ls=":", lw=1)
        ax.axhline(0, color=teal, ls=":", lw=1)
    a.set_xscale("log")
    a.set(
        ylim=(-4, 69),
        yticks=[0, 20, 40, 60],
        xlim=(12, 10300),
        xlabel="Block queries per output",
    )
    a.set_xticks([20, 100, 500, 2000, 8000], ["20", "100", "500", "2,000", "8,000"])
    a.legend(loc="upper right")
    b.set(
        xlim=(57, 168),
        ylim=(-2.2, 6.1),
        yticks=[-2, 0, 2, 4, 6],
        xlabel=r"BPS horizon $T$",
    )
    b.set_xticks(
        [64, 83.919374, 108, 135.590146, 160], ["64", "84", "108", "136", "160"]
    )
    b.legend(loc="upper right", ncol=2, columnspacing=1.1, fontsize=7.3)
    for key, label, color, mark, style in [
        ("full", "Full smoothing", rust, "s", "--"),
        ("peel", "Quadratic peeling", teal, "o", "-"),
    ]:
        for ax, col in [(e, "accept_"), (f, "kappa_")]:
            line(
                ax, d["d"], d[col + key], label, color, mark, style, fill=key == "peel"
            )
    for ax in (e, f):
        ax.set_yscale("log")
        ax.set_xlabel(r"Dimension $d$")
    e.set_xscale("log", base=2)
    e.set(xlim=(1.6, 625), ylim=(1e-48, 1e2), ylabel="Equilibrium acceptance")
    e.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
    e.set_yticks(
        [1e-45, 1e-30, 1e-15, 1], [r"$10^{-45}$", r"$10^{-30}$", r"$10^{-15}$", "1"]
    )
    e.legend(loc="lower left")
    f.set_xscale("log", base=2)
    f.set(xlim=(1.6, 625), ylim=(2, 580), ylabel=r"Condition number $\kappa$")
    f.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
    f.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    f.legend(loc="upper left")
    finish(fig, "ablations")


def logistic():
    data = json.loads((DATA / "logistic.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(6.5, 5.15))
    a = fig.add_axes([0.107, 0.605, 0.55, 0.315])
    b = fig.add_axes([0.107, 0.103, 0.368, 0.305])
    c = fig.add_axes([0.615, 0.103, 0.362, 0.305])
    a.set_title(
        r"E1   Mean absolute difference between neighbors  ($d=16$)", loc="left"
    )
    b.set_title(r"E2   Terminal test  ($d=16$)", loc="left")
    c.set_title("E3   Increasing dimension", loc="left")
    part = data["part1_highprec"]
    methods = part["methods"]
    mc = 1.96 * methods["Crossing TR-BPS (ours)"][-1]["edge_se"]
    a.axhspan(1e-4, mc, color="#e9eff4", zorder=0)
    a.axhline(mc, color="#8099a8", ls="--", lw=0.8)
    a.axhline(part["smooth_edge_bias"], color=ink, ls=":", lw=1)
    for key, label, col, mk, style in [
        ("ULPDA (1:1)", "ULPDA (1:1)", rose, "x", "--"),
        ("MYULA (h=0.02)", "MYULA (h = 0.02)", violet, "v", "-."),
        ("MYULA (h=0.005)", "MYULA (h = 0.005)", blue, "^", ":"),
        ("Direct Moreau BPS", "Moreau BPS\n(no terminal test)", rust, "s", "--"),
        ("Crossing TR-BPS (ours)", "Crossing TR-BPS (ours)", teal, "o", "-"),
        ("TR-MALA (ours red.)", "TR-MALA (ours)", gold, "D", "-"),
    ]:
        pts = methods[key]
        line(
            a,
            [p["Q_mean"] for p in pts],
            [p["edge_abs_err"] for p in pts],
            label,
            col,
            mk,
            style,
            fill=mk not in ("v", "s", "^"),
        )
    a.set(
        xscale="log",
        yscale="log",
        xlim=(150, 21100),
        ylim=(1e-4, 1),
        xlabel="Block queries per output",
        ylabel="Absolute error",
    )
    a.set_xticks(
        [200, 500, 1000, 2000, 5000, 10000], ["200", "500", "1k", "2k", "5k", "10k"]
    )
    a.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    a.legend(
        loc="center left", bbox_to_anchor=(1.01, 0.5), labelspacing=0.44, fontsize=7.25
    )
    a.text(164, 0.00166, "Smoothing bias", fontsize=7.3, color=ink, va="bottom")
    a.text(164, 0.000155, "MC noise", fontsize=7.3, color=slate, va="bottom")
    for ax, group, field in [
        (b, "part2_highacc", "eps"),
        (c, "part3_dim_scaling", "d"),
    ]:
        rows = data[group]["rows"]
        x = [r[field] for r in rows]
        series = [
            ("unif", "Uniform TR-BPS (ours)", blue, "^", "-."),
            ("cross", "Crossing TR-BPS (ours)", teal, "o", "-"),
        ]
        if ax == b:
            series = [
                ("direct", "Uniform: off", rust, "s", "--"),
                ("unif", "Uniform: on", blue, "^", "-."),
                ("cross", "Crossing: on", teal, "o", "-"),
                ("plain", "Crossing: off", violet, "x", ":"),
            ]
        for k, label, col, mark, style in series:
            q = [r[k + "_Q"] for r in rows]
            err = [1.96 * r[k + "_Q_se"] for r in rows]
            line(
                ax,
                x,
                q,
                label,
                col,
                mark,
                style,
                err,
                fill=k == "unif" or (k == "cross" and ax != b),
            )
        ax.set_yscale("log")
        ax.set_ylabel("Block queries per output")
    tolerance(b)
    b.set_ylim(1e5, 5.0e8)
    b.set_yticks([1e5, 1e6, 1e7, 1e8])
    handles, labels = b.get_legend_handles_labels()
    order = [0, 1, 3, 2]
    b.legend(
        [handles[j] for j in order],
        [labels[j] for j in order],
        loc="upper left",
        ncol=2,
        columnspacing=0.7,
        fontsize=6.9,
        handlelength=1.3,
        labelspacing=0.28,
    )
    c.set_xscale("log", base=2)
    c.set(xlabel=r"Dimension $d$", xlim=(6.5, 225), ylim=(870, 3.7e5))
    c.set_xticks([8, 16, 32, 64, 128], ["8", "16", "32", "64", "128"])
    c.set_yticks(
        [1000, 3000, 10000, 30000, 100000, 300000],
        ["1k", "3k", "10k", "30k", "100k", "300k"],
    )
    c.legend(loc="upper left", fontsize=7.35)
    last = data["part3_dim_scaling"]["rows"][-1]
    c.annotate(
        "",
        xy=(128, 0.86 * last["unif_Q"]),
        xytext=(128, 1.16 * last["cross_Q"]),
        arrowprops=dict(arrowstyle="<->", lw=0.9, color=ink),
    )
    c.text(
        136, 68000, f"{last['speedup']:.2f}×", fontsize=7.4, va="center", weight="bold"
    )
    finish(fig, "double_l1_logreg")


if __name__ == "__main__":
    costs()
    ablations()
    logistic()
