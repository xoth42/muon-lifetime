"""Scratch: is the floor-3 tau disagreement / Floor10_run2 chi^2 a fit artifact or in the data?

Checks (all on the existing .data files):
  1. bin-width scan            (decay times are quantised to 20 ns ticks -> widths are multiples of 20)
  2. fit-start scan            (afterpulse / early-time contamination)
  3. fit-end scan              (background modelling)
  5. two-sample KS test between runs (model-independent shape comparison)
  6. time-stability: tau in ~24 h chunks of each run, chi^2 against a constant
  7. residual inspection for the worst chi^2 run (where does the excess chi^2 live?)
Writes sens_*.tex snippets for muon_scratch.tex and prints everything.
"""
from pathlib import Path

import numpy as np
from scipy import stats

import scratch_fits as sf

HERE = Path(__file__).resolve().parent
T_MAX = 20000  # ns


def times(name):
    col1, ep = sf.load(sf.RUNS[name][0])
    m = col1 < sf.TIMEOUT
    return col1[m].astype(float), ep[m]


def binned_fit(t, bin_ns=20, t0=80, t1=T_MAX):
    """Same sqrt(N)-weighted least-squares fit as the main table (scratch_fits.binned)."""
    return sf.binned(t, bin_ns, t0=t0, t1=t1)


def tex_pm(v, e, d=3):
    return f"${v/1000:.{d}f} \\pm {e/1000:.{d}f}$"


def main():
    T = {n: times(n) for n in sf.RUNS}
    T["Floor3 combined"] = tuple(np.concatenate([T[n][i] for n in ("Floor3_run1", "Floor3_run2")]) for i in (0, 1))
    T["Floor10 combined"] = tuple(np.concatenate([T[n][i] for n in ("Floor10_run1", "Floor10_run2")]) for i in (0, 1))
    T["All combined"] = tuple(np.concatenate([T[n][i] for n in sf.RUNS]) for i in (0, 1))
    names = list(sf.RUNS) + ["Floor3 combined", "Floor10 combined", "All combined"]
    esc = lambda s: s.replace("_", r"\_")

    # 1. bin width
    widths = [20, 100, 200, 300, 500, 1000]
    print("\n== bin width scan (t0=80 ns) tau [us] (chi2/dof, min count)")
    rows = []
    for n in names:
        res = [binned_fit(T[n][0], w, t0=80) for w in widths]
        print(f"{n:17s} " + "  ".join(f"{r['tau']/1000:.3f}±{r['dtau']/1000:.3f}({r['chi2']/r['dof']:.2f},{int(r['y'].min())})" for r in res))
        rows.append(esc(n) + " & " + " & ".join(tex_pm(r["tau"], r["dtau"]) + f"\\,({int(r['y'].min())})" for r in res) + r" \\")
    (HERE / "sens_bin.tex").write_text("\n".join(rows) + "\n")

    # 2. fit start
    starts = [80, 160, 300, 500, 1000, 2000]
    print("\n== fit start scan (500 ns bins)")
    rows = []
    for n in names:
        res = [binned_fit(T[n][0], sf.BIN_NS, t0=s) for s in starts]
        print(f"{n:17s} " + "  ".join(f"{r['tau']/1000:.3f}±{r['dtau']/1000:.3f}" for r in res))
        rows.append(esc(n) + " & " + " & ".join(tex_pm(r["tau"], r["dtau"]) for r in res) + r" \\")
    (HERE / "sens_start.tex").write_text("\n".join(rows) + "\n")

    # 3. fit end
    ends = [10000, 15000, 20000]
    print("\n== fit end scan")
    rows = []
    for n in names:
        res = [binned_fit(T[n][0], sf.BIN_NS, t0=80, t1=e) for e in ends]
        print(f"{n:17s} " + "  ".join(f"{r['tau']/1000:.3f}±{r['dtau']/1000:.3f}" for r in res))
        rows.append(esc(n) + " & " + " & ".join(tex_pm(r["tau"], r["dtau"]) for r in res) + r" \\")
    (HERE / "sens_end.tex").write_text("\n".join(rows) + "\n")

    # 5. KS tests on 80 ns - 20 us
    print("\n== two-sample KS (80 ns <= t < 20 us)")
    sel = lambda n: T[n][0][(T[n][0] >= 80) & (T[n][0] < T_MAX)]
    pairs = [("Floor3_run1", "Floor3_run2"), ("Floor10_run1", "Floor10_run2"),
             ("Floor3_run1", "Floor10_run1"), ("Floor3_run2", "Floor10_run2"),
             ("Floor3 combined", "Floor10 combined")]
    rows = []
    for a, b in pairs:
        k = stats.ks_2samp(sel(a), sel(b))
        # also restricted to t<6us where signal dominates
        sa, sb = sel(a), sel(b)
        k6 = stats.ks_2samp(sa[sa < 6000], sb[sb < 6000])
        a5, b5 = sa[sa >= 500], sb[sb >= 500]
        k5 = stats.ks_2samp(a5, b5)
        k56 = stats.ks_2samp(a5[a5 < 6000], b5[b5 < 6000])
        print(f"{a} vs {b}: D={k.statistic:.4f} p={k.pvalue:.3g} | t<6us p={k6.pvalue:.3g} | t>=500 p={k5.pvalue:.3g} | 0.5-6us p={k56.pvalue:.3g}")
        rows.append(f"{esc(a)} vs {esc(b)} & {k.pvalue:.2g} & {k6.pvalue:.2g} & {k5.pvalue:.2g} & {k56.pvalue:.2g} \\\\")
    (HERE / "sens_ks.tex").write_text("\n".join(rows) + "\n")

    # 6. time stability: ~24h chunks
    DAY_BIN = sf.BIN_NS  # 0.5 us bins, as in the SOP
    print("\n== time stability (~24 h chunks, sqrt(N) fit, 0.5 us bins, t0=80)")
    rows = []
    for n in sf.RUNS:
        t, ep = T[n]
        nchunk = max(int(round((ep.max() - ep.min()) / 86400)), 2)
        edges = np.linspace(ep.min(), ep.max() + 1, nchunk + 1)
        taus, errs = [], []
        for i in range(nchunk):
            m = (ep >= edges[i]) & (ep < edges[i + 1])
            u = binned_fit(t[m], DAY_BIN, t0=80)
            taus.append(u["tau"]); errs.append(u["dtau"])
        taus, errs = np.array(taus), np.array(errs)
        w = 1 / errs**2
        mean = np.sum(w * taus) / np.sum(w)
        chi2 = np.sum((taus - mean) ** 2 * w)
        p = stats.chi2.sf(chi2, nchunk - 1)
        print(f"{n:14s} chunks: " + " ".join(f"{x/1000:.2f}" for x in taus) + f"  chi2={chi2:.1f}/{nchunk-1} p={p:.2f}")
        rows.append(f"{esc(n)} & {nchunk} & " + ", ".join(f"{x/1000:.2f}" for x in taus)
                    + f" & {chi2:.1f}/{nchunk-1} & {p:.2f} \\\\")
    (HERE / "sens_time.tex").write_text("\n".join(rows) + "\n")

    # 6b. per-day diagnostics: is something changing in the hardware?
    print("\n== per-day diagnostics")
    rows = []
    for n in sf.RUNS:
        col1, ep = sf.load(sf.RUNS[n][0])
        t, ept = T[n]
        nchunk = max(int(round((ep.max() - ep.min()) / 86400)), 2)
        edges = np.linspace(ep.min(), ep.max() + 1, nchunk + 1)
        for i in range(nchunk):
            m = (ep >= edges[i]) & (ep < edges[i + 1])
            c = col1[m]
            d = c[c < sf.TIMEOUT]
            hrs = (edges[i + 1] - edges[i]) / 3600
            inc = d.size + np.sum(c[c >= sf.TIMEOUT] - sf.TIMEOUT)
            u = binned_fit(t[(ept >= edges[i]) & (ept < edges[i + 1])], DAY_BIN, t0=80)
            line = (f"{sf.local(edges[i]):%m/%d %H:%M}", d.size / hrs, inc / hrs / 3600,
                    int(np.sum(d < 200)), np.sum(d > 10000) / hrs, u["tau"], u["dtau"])
            print(f"  {n:13s} {line[0]} dec/hr={line[1]:5.1f} singles={line[2]:.2f} Hz early<200ns={line[3]:3d} "
                  f"late>10us/hr={line[4]:.2f} tau={line[5]/1000:.2f}")
            rows.append(f"{esc(n) if i == 0 else ''} & {line[0]} & {line[1]:.1f} & {line[2]:.2f} & {line[3]} & "
                        f"{line[4]:.2f} & {tex_pm(line[5], line[6], 2)} \\\\")
        rows.append(r"\midrule")
    (HERE / "sens_daily.tex").write_text("\n".join(rows[:-1]) + "\n")

    # 7. residuals for the worst run, 500 ns bins, sqrt(N) errors
    print("\n== residuals, Floor10_run2 (500 ns bins, t0=80)")
    rows = []
    r = binned_fit(T["Floor10_run2"][0], sf.BIN_NS, t0=80)
    pull = (r["y"] - r["mu"]) / np.sqrt(np.maximum(r["y"], 1))
    for i in range(6):
        print(f"  bin {r['x'][i]-240:5.0f}-{r['x'][i]+260:5.0f} ns: N={r['y'][i]:.0f} fit={r['mu'][i]:.1f} pull={pull[i]:+.1f}")
        rows.append(f"{(r['x'][i]-240)/1000:.2f}--{(r['x'][i]+260)/1000:.2f} & {r['y'][i]:.0f} & {r['mu'][i]:.1f} & {pull[i]:+.1f} \\\\")
    (HERE / "sens_resid.tex").write_text("\n".join(rows) + "\n")
    r5 = binned_fit(T["Floor10_run2"][0], sf.BIN_NS, t0=580)  # drop just the first bin
    print(f"  chi2 all bins {r['chi2']:.0f}/{r['dof']};  first bin dropped: {r5['chi2']:.0f}/{r5['dof']} p={r5['p']:.2f}")
    (HERE / "sens_resid_extra.tex").write_text(
        f"\\newcommand{{\\chiall}}{{{r['chi2']:.0f}/{r['dof']}}}\n"
        f"\\newcommand{{\\chidrop}}{{{r5['chi2']:.0f}/{r5['dof']}}}\n\\newcommand{{\\pdrop}}{{{r5['p']:.2f}}}\n")

if __name__ == "__main__":
    main()
