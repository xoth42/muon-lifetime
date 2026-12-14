"""Scratch: numbers + figures for the poster panels.

Recommended analysis: sqrt(N) least-squares fit of N(t) = A e^{-t/tau} + C, 500 ns bins,
fit window 500 ns - 20 us (removes the early-time excess seen on floor 10).

Outputs
  poster_numbers.tex   \newcommand macros used in the poster section of muon_scratch.tex
  poster_syst.tex      uncertainty-budget rows
  fig_poster_primary.pdf   all data, every recorded decay (per 20 ns tick, no bins) + fit
  fig_poster_t0scan.pdf    tau vs fit start for every run (key analysis figure)
  fig_poster_early.pdf     per-day count of decays < 200 ns (shows the floor-10 excess turning on)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scratch_fits as sf
from scratch_sensitivity import times

HERE = Path(__file__).resolve().parent
T0 = 500
T_END = 20000
TAU_FREE = 2196.98  # ns, PDG free mu+ lifetime (2.1969811 us)
TAU_C = 2043.0      # ns, mu- lifetime in carbon, Reiter (1960)
DTAU_C = 3.0
GF_PDG = 1.1663787  # 1e-5 GeV^-2


def rho_from_tau(tau, tp=TAU_FREE, tm=TAU_C):
    """Charge ratio rho = N+/N- from 1/tau_obs = (1/tau- + rho/tau+)/(1+rho)."""
    return (tp / tm) * (tau - tm) / (tp - tau)


def tau_from_rho(rho, tp=TAU_FREE, tm=TAU_C):
    return (1 + rho) / (1 / tm + rho / tp)


def signal_count(t, r, t0=T0, T=T_END, w=sf.BIN_NS):
    """Background-subtracted number of muon decays, extrapolated to all decay times.
    S = (N_window - C (T - t0)/w) / (e^{-t0/tau} - e^{-T/tau});  sqrt(N) error on N_window, plus dC."""
    nwin = np.sum((t >= t0) & (t < T))
    bkg = r["B"] * (T - t0) / w
    frac = np.exp(-t0 / r["tau"]) - np.exp(-T / r["tau"])
    S = (nwin - bkg) / frac
    dS = np.hypot(np.sqrt(nwin), r["dB"] * (T - t0) / w) / frac
    return S, dS


def main():
    runs = {n: times(n)[0] for n in sf.RUNS}
    live = {}
    for n in sf.RUNS:
        col1, ep = sf.load(sf.RUNS[n][0])
        live[n] = (ep.max() - ep.min()) / 3600.0
    sets = {
        "Floor3": np.concatenate([runs["Floor3_run1"], runs["Floor3_run2"]]),
        "Floor10": np.concatenate([runs["Floor10_run1"], runs["Floor10_run2"]]),
        "All": np.concatenate(list(runs.values())),
    }
    hours = {"Floor3": live["Floor3_run1"] + live["Floor3_run2"],
             "Floor10": live["Floor10_run1"] + live["Floor10_run2"]}
    fit = {k: sf.binned(v, sf.BIN_NS, t0=T0) for k, v in sets.items()}

    # ---- systematics on tau (All combined): spread of alternative reasonable choices ----
    t = sets["All"]
    base = fit["All"]["tau"]
    syst = {
        "fit start (300--1000 ns)": max(abs(sf.binned(t, sf.BIN_NS, t0=s)["tau"] - base) for s in (300, 1000)),
        "bin width (200--1000 ns)": max(abs(sf.binned(t, w, t0=T0)["tau"] - base) for w in (200, 1000)),
        "fit end (15--20 $\\mu$s)": abs(sf.binned(t, sf.BIN_NS, t0=T0, t1=15000)["tau"] - base),
        "floor-3 vs floor-10 spread": abs(fit["Floor3"]["tau"] - fit["Floor10"]["tau"]) / 2,
    }
    stat = fit["All"]["dtau"]
    sys_tot = float(np.sqrt(sum(v**2 for v in syst.values())))
    tot = float(np.hypot(stat, sys_tot))
    G, dG_stat = sf.gf(base, stat)
    dG_sys = G * sys_tot / (2 * base)

    # ---- charge ratio ----
    rho = rho_from_tau(base)
    rho_lo, rho_hi = rho_from_tau(base - tot), rho_from_tau(base + tot)
    tau_rho12 = tau_from_rho(1.2)

    # ---- stopping rates (background-subtracted, early excess removed) ----
    rate = {}
    for k in ("Floor3", "Floor10"):
        S, dS = signal_count(sets[k], fit[k])
        rate[k] = (S / hours[k], dS / hours[k])
    R = rate["Floor10"][0] / rate["Floor3"][0]
    dR = R * np.hypot(rate["Floor10"][1] / rate["Floor10"][0], rate["Floor3"][1] / rate["Floor3"][0])
    raw3 = len(sets["Floor3"]) / hours["Floor3"]
    raw10 = len(sets["Floor10"]) / hours["Floor10"]

    print({k: (round(v["tau"]), round(v["dtau"])) for k, v in fit.items()})
    print("syst", {k: round(v, 1) for k, v in syst.items()}, "stat", round(stat, 1), "sys", round(sys_tot, 1))
    print(f"G_F = {G*1e5:.4f} ± {dG_stat*1e5:.4f} (stat) ± {dG_sys*1e5:.4f} (sys)")
    print(f"rho = {rho:.2f} (+{rho_hi-rho:.2f} / -{rho-rho_lo:.2f}); tau expected for rho=1.2: {tau_rho12:.0f} ns")
    print(f"stop rates: F3 {rate['Floor3'][0]:.2f}±{rate['Floor3'][1]:.2f}/hr, F10 {rate['Floor10'][0]:.2f}±{rate['Floor10'][1]:.2f}/hr, R={R:.3f}±{dR:.3f}; raw R={raw10/raw3:.3f}")

    us = lambda x: x / 1000
    macros = {
        "tauThree": f"{us(fit['Floor3']['tau']):.3f} \\pm {us(fit['Floor3']['dtau']):.3f}",
        "tauTen": f"{us(fit['Floor10']['tau']):.3f} \\pm {us(fit['Floor10']['dtau']):.3f}",
        "tauAll": f"{us(base):.3f} \\pm {us(stat):.3f}\\,(\\mathrm{{stat}}) \\pm {us(sys_tot):.3f}\\,(\\mathrm{{sys}})",
        "tauAllTot": f"{us(base):.3f} \\pm {us(tot):.3f}",
        "GFall": f"({G*1e5:.3f} \\pm {dG_stat*1e5:.3f}\\,(\\mathrm{{stat}}) \\pm {dG_sys*1e5:.3f}\\,(\\mathrm{{sys}}))\\times10^{{-5}}",
        "GFdiff": f"{100*(G*1e5/GF_PDG-1):.1f}",
        "rhoVal": f"{rho:.2f}^{{+{rho_hi-rho:.2f}}}_{{-{rho-rho_lo:.2f}}}",
        "tauRhoOneTwo": f"{us(tau_rho12):.3f}",
        "tauRhoSigma": f"{(tau_rho12-base)/tot:.1f}",
        "rateThree": f"{rate['Floor3'][0]:.1f} \\pm {rate['Floor3'][1]:.1f}",
        "rateTen": f"{rate['Floor10'][0]:.1f} \\pm {rate['Floor10'][1]:.1f}",
        "Rcorr": f"{R:.3f} \\pm {dR:.3f}",
        "Rraw": f"{raw10/raw3:.3f}",
        "statTau": f"{us(stat):.3f}",
        "sysTau": f"{us(sys_tot):.3f}",
        "totTau": f"{us(tot):.3f}",
        "nAll": f"{len(sets['All'])}",
        "hoursAll": f"{hours['Floor3'] + hours['Floor10']:.0f}",
    }
    (HERE / "poster_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    rows = [f"statistical (fit, $\\sqrt{{N}}$) & {us(stat):.3f} & {100*stat/base:.1f} \\\\"]
    rows += [f"{k} & {us(v):.3f} & {100*v/base:.1f} \\\\" for k, v in syst.items()]
    rows += [r"\midrule", f"total systematic & {us(sys_tot):.3f} & {100*sys_tot/base:.1f} \\\\",
             f"total & {us(tot):.3f} & {100*tot/base:.1f} \\\\"]
    (HERE / "poster_syst.tex").write_text("\n".join(rows) + "\n")

    # ---- figure: primary data (all data, per-tick, no bins) ----
    ts = sets["All"][sets["All"] < T_END]
    vals, counts = np.unique(ts, return_counts=True)
    r = fit["All"]
    tt = np.linspace(0, T_END, 1000)
    FS = 18  # poster-scale fonts
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(tt / 1000, (r["A0"] * np.exp(-tt / r["tau"]) + r["B"]) * 20 / sf.BIN_NS, color="tab:blue", lw=3, zorder=1,
            label=(f"Fit $N(t)=A e^{{-t/\\tau}}+C$\n"
                   f"$\\tau$ = {us(r['tau']):.3f} $\\pm$ {us(r['dtau']):.3f} $\\mu$s,  "
                   f"$\\chi^2/\\nu$ = {r['chi2']/r['dof']:.2f}"))
    ax.scatter(vals / 1000, counts, s=16, color="0.1", lw=0, zorder=3, rasterized=True,
               label=f"All {ts.size} recorded decays (no binning)")
    ax.axvspan(0, 0.5, color="tab:red", alpha=0.15, zorder=0, label="Excluded: < 500 ns")
    ax.set_xlim(0, 10)  # zoom: beyond 10 us only the flat background C remains
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Time between two clicks, decay time $t$ ($\mu$s)", fontsize=FS)
    ax.set_ylabel("Decays recorded per 20 ns", fontsize=FS)
    ax.set_title(f"All runs, floors 3 + 10 ({hours['Floor3'] + hours['Floor10']:.0f} h)", fontsize=FS)
    ax.tick_params(labelsize=FS - 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2, markerscale=2, framealpha=0.95)
    # inset: the 10-20 us tail cut from the main view, so every recorded decay is shown
    ins = ax.inset_axes([0.42, 0.2, 0.55, 0.38])
    tail = vals >= 10000
    ins.plot(tt / 1000, (r["A0"] * np.exp(-tt / r["tau"]) + r["B"]) * 20 / sf.BIN_NS, color="tab:blue", lw=2.5, zorder=1)
    ins.scatter(vals[tail] / 1000, counts[tail], s=12, color="0.1", lw=0, zorder=3, rasterized=True)
    ins.set_xlim(10, 20)
    ins.set_ylim(0, counts[tail].max() + 1)
    ins.set_title(r"Tail, 10–20 $\mu$s", fontsize=FS - 3)
    ins.tick_params(labelsize=FS - 5)
    ins.grid(alpha=0.3)
    # show where the inset's y range sits on the main axis: a box at the right edge of the main plot
    # covering the inset's 0..ymax, with lines from it to the inset's top-left and bottom-left corners
    from matplotlib.patches import ConnectionPatch, Rectangle
    ytop = ins.get_ylim()[1]
    ax.add_patch(Rectangle((9.55, 0), 0.45, ytop, fill=False, ec="tab:red", lw=2, zorder=5, clip_on=False))
    for xa, xb in ((9.55, 10), (10, 20)):  # box top corners -> inset bottom corners
        ax.add_artist(ConnectionPatch(xyA=(xa, ytop), coordsA=ax.transData, xyB=(xb, 0), coordsB=ins.transData,
                                      color="tab:red", lw=1.5, ls="--", zorder=5))
    ax.annotate(f"0–{ytop:.0f}", xy=(9.55, ytop), xytext=(8.6, 45), fontsize=FS - 4, color="tab:red",
                arrowprops=dict(arrowstyle="-", color="tab:red", lw=1))
    ins.spines[:].set_edgecolor("tab:red")
    ins.spines[:].set_linewidth(1.5)
    fig.tight_layout()
    fig.savefig(HERE / "fig_poster_primary.pdf", dpi=200)
    plt.close(fig)

    # ---- figure: tau vs fit start, every run ----
    starts = [80, 160, 300, 500, 750, 1000, 1500, 2000]
    fig, ax = plt.subplots(figsize=(9, 6))
    style = {"Floor3_run1": ("tab:green", "o"), "Floor3_run2": ("tab:olive", "s"),
             "Floor10_run1": ("tab:purple", "^"), "Floor10_run2": ("tab:red", "v")}
    for k, (n, tdat) in enumerate(runs.items()):
        res = [sf.binned(tdat, sf.BIN_NS, t0=s) for s in starts]
        x = np.array(starts) / 1000 + (k - 1.5) * 0.02
        ax.errorbar(x, [us(q["tau"]) for q in res], yerr=[us(q["dtau"]) for q in res], fmt=style[n][1] + "-",
                    color=style[n][0], capsize=3, ms=6, lw=1.2, label=n)
    ax.axhline(us(TAU_FREE), color="k", ls=":", label=r"free $\mu^+$: 2.197 $\mu$s")
    ax.axhline(us(TAU_C), color="0.4", ls="--", label=r"$\mu^-$ in carbon: 2.043 $\mu$s")
    ax.axvline(0.5, color="tab:blue", alpha=0.4, lw=6, label="chosen fit start (500 ns)")
    ax.set_xlabel(r"fit start $t_0$ ($\mu$s)", fontsize=13)
    ax.set_ylabel(r"fitted $\tau$ ($\mu$s)", fontsize=13)
    ax.set_title(r"Fitted lifetime vs fit start ($\sqrt{N}$ errors, 500 ns bins)", fontsize=13)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9.5, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_poster_t0scan.pdf")
    plt.close(fig)

    # ---- figure: per-day early (<200 ns) decays and decays/hr ----
    fig, ax = plt.subplots(figsize=(9, 5))
    for n in sf.RUNS:
        col1, ep = sf.load(sf.RUNS[n][0])
        d = col1 < sf.TIMEOUT
        tv, ev = col1[d], ep[d]
        nday = max(int(round((ep.max() - ep.min()) / 86400)), 2)
        edges = np.linspace(ep.min(), ep.max() + 1, nday + 1)
        early = [np.sum((ev >= edges[i]) & (ev < edges[i + 1]) & (tv < 200)) /
                 ((edges[i + 1] - edges[i]) / 86400) for i in range(nday)]
        mids = [sf.local(int(0.5 * (edges[i] + edges[i + 1]))).replace(tzinfo=None) for i in range(nday)]
        ax.plot(mids, early, style[n][1] + "-", color=style[n][0], ms=7, label=n)
    ax.set_ylabel("decays with $t < 200$ ns per day", fontsize=12)
    ax.set_xlabel("date (EST)", fontsize=12)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.set_title("Early-time (afterpulse-like) events per day", fontsize=13)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig_poster_early.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
