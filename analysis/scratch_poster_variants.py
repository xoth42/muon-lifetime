"""Scratch: two layout options for the poster's primary figure (all decays, no binning, fit from 500 ns).

opt1: main plot shows the full 0-20 us; inset magnifies the box x=10-20 us, y=0..max (true zoom).
opt3: main plot 0-10 us with a dashed line at the fitted background C; inset shows the 10-20 us tail.
Writes fig_poster_primary_opt1.pdf, fig_poster_primary_opt3.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patches
import numpy as np

import scratch_fits as sf
from scratch_sensitivity import times

HERE = Path(__file__).resolve().parent
T_END = 20000
FS = 18
PT = 7  # scatter point size


def data():
    t = np.concatenate([times(n)[0] for n in sf.RUNS])
    t = t[t < T_END]
    hours = 0.0
    for n in sf.RUNS:
        _, ep = sf.load(sf.RUNS[n][0])
        hours += (ep.max() - ep.min()) / 3600
    vals, counts = np.unique(t, return_counts=True)
    return t, vals, counts, hours, sf.binned(t, sf.BIN_NS, t0=500)


def base(ax, t, vals, counts, hours, r, tt, model):
    ax.plot(tt / 1000, model, color="tab:blue", lw=3, zorder=1,
            label=(f"Fit $N(t)=A e^{{-t/\\tau}}+C$\n"
                   f"$\\tau$ = {r['tau']/1000:.3f} $\\pm$ {r['dtau']/1000:.3f} $\\mu$s,  "
                   f"$\\chi^2/\\nu$ = {r['chi2']/r['dof']:.2f}"))
    ax.scatter(vals / 1000, counts, s=PT, color="0.1", lw=0, zorder=3, rasterized=True,
               label=f"All {t.size} recorded decays (no binning)")
    ax.axvspan(0, 0.5, color="tab:red", alpha=0.15, zorder=0, label="Excluded: < 500 ns")
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Time between two clicks, decay time $t$ ($\mu$s)", fontsize=FS)
    ax.set_ylabel("Decays recorded per 20 ns", fontsize=FS)
    ax.set_title(f"All runs, floors 3 + 10 ({hours:.0f} h)", fontsize=FS)
    ax.tick_params(labelsize=FS - 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2, markerscale=2.5, framealpha=0.95, loc="upper right")


def tail_inset(ax, rect, vals, counts, tt, model, title):
    ins = ax.inset_axes(rect)
    tail = vals >= 10000
    ins.plot(tt / 1000, model, color="tab:blue", lw=2.5, zorder=1)
    ins.scatter(vals[tail] / 1000, counts[tail], s=PT, color="0.1", lw=0, zorder=3, rasterized=True)
    ins.set_xlim(10, 20)
    ins.set_ylim(0, counts[tail].max() + 1)
    ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ins.set_title(title, fontsize=FS - 3)
    ins.tick_params(labelsize=FS - 5)
    ins.grid(alpha=0.3)
    return ins


def main():
    t, vals, counts, hours, r = data()
    tt = np.linspace(0, T_END, 1000)
    model = (r["A0"] * np.exp(-tt / r["tau"]) + r["B"]) * 20 / sf.BIN_NS
    C20 = r["B"] * 20 / sf.BIN_NS

    # option 1: full range, true zoom inset
    fig, ax = plt.subplots(figsize=(10, 7))
    base(ax, t, vals, counts, hours, r, tt, model)
    ax.set_xlim(0, 20)
    ins = tail_inset(ax, [0.45, 0.22, 0.52, 0.36], vals, counts, tt, model, r"Zoom: 10–20 $\mu$s")
    ins.spines[:].set_edgecolor("tab:red")
    ins.spines[:].set_linewidth(1.5)
    ax.indicate_inset_zoom(ins, edgecolor="tab:red", lw=1.8, alpha=1)
    fig.tight_layout()
    fig.savefig(HERE / "fig_poster_primary_opt1.pdf", dpi=200)
    plt.close(fig)

    # option 3: zoomed main view, background line, plain tail inset
    fig, ax = plt.subplots(figsize=(10, 7))
    base(ax, t, vals, counts, hours, r, tt, model)
    ax.set_xlim(0, 10)
    ax.axhline(C20, color="tab:green", ls="--", lw=2, zorder=2)
    ax.text(0.7, C20 + 8, f"background C ≈ {C20:.1f} per 20 ns", color="tab:green", fontsize=FS - 3)
    tail_inset(ax, [0.42, 0.24, 0.55, 0.34], vals, counts, tt, model, r"Tail, 10–20 $\mu$s (not shown above)").axhline(
        C20, color="tab:green", ls="--", lw=1.8, zorder=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_poster_primary_opt3.pdf", dpi=200)
    plt.close(fig)
    print(f"C = {C20:.2f} per 20 ns")

    # option 4: main panel magnifies the start (0-4 us) so the bad first 500 ns is shown largest;
    # inset shows the full 0-20 us decay; legend sits above the axes so it covers no data
    XMAX = 4.0
    fig, ax = plt.subplots(figsize=(10, 8.2))
    early = vals < 500
    fit_tt = tt[tt >= 500]
    ax.plot(fit_tt / 1000, model[tt >= 500], color="tab:blue", lw=3, zorder=1,
            label=(f"Fit $N(t)=A e^{{-t/\\tau}}+C$:  $\\tau$ = {r['tau']/1000:.3f} $\\pm$ {r['dtau']/1000:.3f} $\\mu$s,"
                   f"  $\\chi^2/\\nu$ = {r['chi2']/r['dof']:.2f}"))
    ax.plot(tt[tt <= 500] / 1000, model[tt <= 500], color="tab:blue", lw=2.5, ls="--", zorder=1,
            label="Fit extended into the excluded region")
    ax.scatter(vals[~early] / 1000, counts[~early], s=PT + 5, color="0.1", lw=0, zorder=3, rasterized=True,
               label=f"All {t.size} recorded decays (no binning)")
    ax.scatter(vals[early] / 1000, counts[early], s=PT + 14, color="tab:red", lw=0, zorder=4,
               label="Decays < 500 ns: off the fit, excluded")
    ax.axvspan(0, 0.5, color="tab:red", alpha=0.12, zorder=0)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, counts.max() * 1.05)
    ax.set_xlabel(r"Time between two clicks, decay time $t$ ($\mu$s)", fontsize=FS)
    ax.set_ylabel("Decays recorded per 20 ns", fontsize=FS)
    ax.tick_params(labelsize=FS - 2)
    ax.grid(alpha=0.3)
    fig.legend(fontsize=FS - 3, markerscale=2, loc="upper center", ncol=1, frameon=False,
               bbox_to_anchor=(0.55, 0.995))

    ins = ax.inset_axes([0.40, 0.40, 0.57, 0.50])
    ins.plot(fit_tt / 1000, model[tt >= 500], color="tab:blue", lw=2, zorder=1)
    ins.scatter(vals[~early] / 1000, counts[~early], s=2.5, color="0.1", lw=0, zorder=3, rasterized=True)
    ins.scatter(vals[early] / 1000, counts[early], s=6, color="tab:red", lw=0, zorder=4)
    ins.axhline(C20, color="tab:green", ls="--", lw=1.5, zorder=2)
    ins.text(19.5, C20 + 18, f"background C ≈ {C20:.1f}", color="tab:green", fontsize=FS - 6, ha="right")
    ins.set_xlim(0, 20)
    ins.set_ylim(0, counts.max() * 1.05)
    ins.set_title(r"Full range, 0–20 $\mu$s (all data)", fontsize=FS - 4)
    ins.tick_params(labelsize=FS - 6)
    ins.grid(alpha=0.3)
    ins.add_patch(matplotlib.patches.Rectangle((0, 0), XMAX, counts.max() * 1.05, fill=False, ec="tab:orange",
                                               lw=2, zorder=5))
    ins.text(XMAX + 0.3, counts.max() * 0.9, "main\nview", color="tab:orange", fontsize=FS - 6, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(HERE / "fig_poster_primary_opt4.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


def floors_figure():
    """Option 4 layout, floors separated: floor 3 blue, floor 10 green, each with its own fit from 500 ns."""
    XMAX = 4.0
    groups = {"Floor 3": (("Floor3_run1", "Floor3_run2"), "tab:blue", "navy"),
              "Floor 10": (("Floor10_run1", "Floor10_run2"), "tab:green", "darkgreen")}
    tt = np.linspace(0, T_END, 1000)
    fig, ax = plt.subplots(figsize=(10, 8.6))
    ins = ax.inset_axes([0.40, 0.40, 0.57, 0.50])
    ymax = 0
    for name, (runs, c, cfit) in groups.items():
        t = np.concatenate([times(n)[0] for n in runs])
        t = t[t < T_END]
        vals, counts = np.unique(t, return_counts=True)
        r = sf.binned(t, sf.BIN_NS, t0=500)
        model = (r["A0"] * np.exp(-tt / r["tau"]) + r["B"]) * 20 / sf.BIN_NS
        ymax = max(ymax, counts.max())
        early = vals < 500
        ax.plot(tt[tt >= 500] / 1000, model[tt >= 500], color=cfit, lw=2.8, zorder=2,
                label=(f"{name} fit: $\\tau$ = {r['tau']/1000:.3f} $\\pm$ {r['dtau']/1000:.3f} $\\mu$s, "
                       f"$\\chi^2/\\nu$ = {r['chi2']/r['dof']:.2f}"))
        ax.plot(tt[tt <= 500] / 1000, model[tt <= 500], color=cfit, lw=2.2, ls="--", zorder=2)
        ax.scatter(vals[~early] / 1000, counts[~early], s=PT + 5, color=c, lw=0, zorder=3, rasterized=True,
                   label=f"{name}: {t.size} decays (no binning)")
        ax.scatter(vals[early] / 1000, counts[early], s=PT + 22, color=c, ec="tab:red", lw=0.7, zorder=4)
        ins.plot(tt[tt >= 500] / 1000, model[tt >= 500], color=cfit, lw=1.8, zorder=2)
        ins.scatter(vals / 1000, counts, s=2.5, color=c, lw=0, zorder=3, rasterized=True)
    ax.axvspan(0, 0.5, color="tab:red", alpha=0.12, zorder=0, label="Excluded: < 500 ns (red-edged points)")
    ax.plot([], [], color="0.3", ls="--", lw=2, label="Fits extended into the excluded region")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, ymax * 1.05)
    ax.set_xlabel(r"Time between two clicks, decay time $t$ ($\mu$s)", fontsize=FS)
    ax.set_ylabel("Decays recorded per 20 ns", fontsize=FS)
    ax.tick_params(labelsize=FS - 2)
    ax.grid(alpha=0.3)
    fig.legend(fontsize=FS - 5, markerscale=2, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    ins.set_xlim(0, 20)
    ins.set_ylim(0, ymax * 1.05)
    ins.set_title(r"Full range, 0–20 $\mu$s (all data)", fontsize=FS - 4)
    ins.tick_params(labelsize=FS - 6)
    ins.grid(alpha=0.3)
    ins.add_patch(matplotlib.patches.Rectangle((0, 0), XMAX, ymax * 1.05, fill=False, ec="tab:orange", lw=2, zorder=5))
    ins.text(XMAX + 0.3, ymax * 0.9, "main\nview", color="tab:orange", fontsize=FS - 6, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(HERE / "fig_poster_primary_floors.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__" and True:
    floors_figure()
