"""Scratch: unbinned, linear-scale pictures of every decay event, per run (one large figure each).

fig_decay_<run>.pdf : decay curve with no bins.  Every decay event k (sorted by decay time t_k) is one
                      scatter point at (t_k, N(>=t_k)), N(>=t) = number of events with decay time in [t, 20 us).
                      Overlaid: the same quantity predicted by the sqrt(N) least-squares fits
                      N(t) = A exp(-t/tau) + C  (A, C in counts per 500 ns bin):
                          N_model(>=t) = (1/w) [ A tau (e^{-t/tau} - e^{-T/tau}) + C (T - t) ],  w = 500 ns, T = 20 us
                      for fit starts of 80 ns and 500 ns; the legend lists tau, A, C and chi^2/nu.
fig_dates_<run>.pdf : every decay event as a dot, decay time vs date/time recorded (epoch -> EST).
All axes linear.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import scratch_fits as sf
from scratch_sensitivity import times

HERE = Path(__file__).resolve().parent
T_END = 20000.0
STARTS = (80, 500)
COLORS = {80: "tab:orange", 500: "tab:blue"}
FIGSIZE = (8.5, 10.5)


def survival_model(t, r, w=sf.BIN_NS, T=T_END):
    tau = r["tau"]
    return (r["A0"] * tau * (np.exp(-t / tau) - np.exp(-T / tau)) + r["B"] * (T - t)) / w


def main():
    for n in sf.RUNS:
        t, ep = times(n)
        m = t < T_END
        t, ep = t[m], ep[m]
        fits = {t0: sf.binned(t, sf.BIN_NS, t0=t0) for t0 in STARTS}

        # ---- decay curve, every event a point, linear ----
        ts = np.sort(t)
        n_above = ts.size - np.arange(ts.size)
        fig, (axd, ax) = plt.subplots(2, 1, figsize=FIGSIZE, gridspec_kw=dict(height_ratios=[1.1, 1]))

        # top: NO binning. The counter records decay times in 20 ns ticks, so the raw data are the number of
        # decays recorded at each exact tick value. Every recorded decay is in one of these points (a point at
        # height k holds k decays). Fit curves are rescaled from per-500-ns-bin to per-20-ns-tick (x 20/500).
        TICK = 20.0
        vals, counts = np.unique(ts, return_counts=True)
        tt = np.linspace(0, T_END, 1000)
        for t0 in STARTS:
            r = fits[t0]
            axd.plot(tt / 1000, (r["A0"] * np.exp(-tt / r["tau"]) + r["B"]) * TICK / sf.BIN_NS,
                     color=COLORS[t0], lw=1.6, zorder=1, ls="-" if t0 == 500 else "--",
                     label=(f"fit from {t0} ns:  $\\tau$ = {r['tau']/1000:.3f} $\\pm$ {r['dtau']/1000:.3f} $\\mu$s, "
                            f"A = {r['A0']:.0f} $\\pm$ {r['dA0']:.0f}, C = {r['B']:.1f} $\\pm$ {r['dB']:.1f}"))
        r5 = fits[500]
        expect = (r5["A0"] * np.exp(-vals / r5["tau"]) + r5["B"]) * TICK / sf.BIN_NS
        p_hi = stats.poisson.sf(counts - 1, expect)  # P(>= observed) under the 500 ns fit
        out = p_hi < 1e-4
        axd.scatter(vals[~out] / 1000, counts[~out], s=7, color="0.1", lw=0, zorder=3, rasterized=True,
                    label=f"data: decays at each recorded time value ({ts.size} decays, {vals.size} values, no bins)")
        if out.any():
            axd.scatter(vals[out] / 1000, counts[out], s=22, color="red", zorder=4,
                        label=f"outliers vs fit from 500 ns (P < $10^{{-4}}$): {int(counts[out].sum())} decays at "
                              + ", ".join(f"{v:.0f}" for v in vals[out][:6]) + (" ..." if out.sum() > 6 else "") + " ns")
        axd.set_xlim(0, 20)
        axd.set_ylim(0, None)
        axd.set_ylabel("decays recorded at that time value (per 20 ns tick)", fontsize=11)
        axd.set_title(f"{n}: fitted decay $N(t) = A\\,e^{{-t/\\tau}} + C$ with data on top", fontsize=12)
        axd.grid(alpha=0.3)
        axd.legend(fontsize=8.5, loc="upper right")
        axd.tick_params(labelsize=10)

        # bottom: unbinned decay curve, every event a point drawn ON TOP of the fits
        for t0 in STARTS:
            r = fits[t0]
            tt = np.linspace(t0, T_END, 500)
            ax.plot(tt / 1000, survival_model(tt, r), color=COLORS[t0], lw=1.4, ls="-" if t0 == 500 else "--",
                    zorder=1,
                    label=(f"fit from {t0} ns:  $\\tau$ = {r['tau']/1000:.3f} $\\pm$ {r['dtau']/1000:.3f} $\\mu$s\n"
                           f"     A = {r['A0']:.0f} $\\pm$ {r['dA0']:.0f},  C = {r['B']:.1f} $\\pm$ {r['dB']:.1f}"
                           f"   ($\\chi^2/\\nu$ = {r['chi2']:.0f}/{r['dof']})"))
        ax.scatter(ts / 1000, n_above, s=7, color="0.1", lw=0, rasterized=True, zorder=3,
                   label=f"data: every decay event ({ts.size} events, no bins)")
        ax.set_xlim(0, 20)
        ax.set_ylim(0, None)
        ax.set_xlabel(r"decay time $t$ ($\mu$s)", fontsize=13)
        ax.set_ylabel(r"number of decay events with decay time $\geq t$", fontsize=13)
        ax.set_title(f"{n}: unbinned decay curve\nfit $N(t) = A\\,e^{{-t/\\tau}} + C$ "
                     f"(A, C in counts per 500 ns bin)", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper right", markerscale=3)
        fig.tight_layout()
        fig.savefig(HERE / f"fig_decay_{n}.pdf", dpi=200)
        plt.close(fig)

        # ---- every event vs date recorded, linear ----
        dates = [sf.local(int(e)).replace(tzinfo=None) for e in ep]
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.scatter(dates, t / 1000, s=3, alpha=0.5, color="0.15", lw=0, rasterized=True)
        ax.set_ylim(0, 20)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.set_xlabel("date recorded (EST)", fontsize=13)
        ax.set_ylabel(r"decay time ($\mu$s)", fontsize=13)
        ax.set_title(f"{n}: every decay event vs time recorded ({t.size} events)", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(HERE / f"fig_dates_{n}.pdf", dpi=200)
        plt.close(fig)
        print(n, {t0: (round(fits[t0]['tau']), round(fits[t0]['A0']), round(fits[t0]['B'], 2)) for t0 in STARTS})


if __name__ == "__main__":
    main()
