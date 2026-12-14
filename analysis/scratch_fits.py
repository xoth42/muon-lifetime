"""Scratch: fit every run + combined sets, derive run times from epoch stamps.

Data format (TeachSpin Muon Physics manual, "Data file format", p. 22-23):
  col 1: integer < 40000  -> time between successive flashes in ns (a decay candidate)
         integer >= 40000 -> 40000 + (number of timeouts in that second)
  col 2: PC Unix epoch seconds (UTC)
Each decay line = one incident muon that stopped; each timeout = one muon with no
second flash in the 40 us window.  Incident muons = decays + sum(timeouts).

Fit: weighted least squares, N(t) = A exp(-t/tau) + B, with plain Poisson
sqrt(N) error bars on each 500 ns bin (sigma=1 for empty bins); parameter
uncertainties from the covariance of that fit.  Fit window 80 ns - 20 us.  Writes scratch/table_rows.tex and scratch/results.json.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2 as chi2_dist

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LOCAL = ZoneInfo("America/New_York")

RUNS = {
    "Floor3_run1": ("Floor3_run1(11-4).data", 3, "-768 $\\pm$ 2", "178 $\\pm$ 2"),
    "Floor3_run2": ("Floor3_run2(11-23).data", 3, "-770 $\\pm$ 2", "180 $\\pm$ 1"),
    "Floor10_run1": ("Floor10_run1(11-9).data", 10, "-770 $\\pm$ 2", "180 $\\pm$ 1"),
    "Floor10_run2": ("Floor10_run2(11-17).data", 10, "-770 $\\pm$ 2", "180 $\\pm$ 1"),
}
COMBOS = {
    "Floor3 combined": ["Floor3_run1", "Floor3_run2"],
    "Floor10 combined": ["Floor10_run1", "Floor10_run2"],
    "All combined": list(RUNS),
}

BIN_NS = 500  # SOP: 0.5 us bins; keeps every bin >~5 counts so sqrt(N) errors are valid
RANGE_NS = (0, 20000)
EXCLUDE_NS = (0, 75)
TIMEOUT = 40000

# physical constants for G_F
HBAR = 1.054571817e-34
C = 299792458.0
M_MU = 1.883531627e-28
J_PER_GEV = 1.602176634e-10


def load(fname):
    raw = np.loadtxt(DATA / fname, dtype=np.int64)
    return raw[:, 0], raw[:, 1]


def summarize(col1, epoch):
    decays = col1[col1 < TIMEOUT]
    timeouts = int(np.sum(col1[col1 >= TIMEOUT] - TIMEOUT))
    t0, t1 = int(epoch.min()), int(epoch.max())
    return dict(
        decay_times=decays,
        n_decays=int(decays.size),
        n_timeouts=timeouts,
        n_incident=int(decays.size) + timeouts,
        start_epoch=t0,
        end_epoch=t1,
        live_s=t1 - t0,  # elapsed wall time covered by the file
        n_lines=int(col1.size),
    )


def sqrtn_fit(x, y):
    """Weighted least-squares fit of N(t) = A exp(-t/tau) + B with plain Poisson error bars
    sigma_i = sqrt(N_i) (sigma = 1 for empty bins so they are not given infinite weight).
    Parameter uncertainties = sqrt(diag) of the curve_fit covariance with absolute_sigma=True,
    i.e. they follow directly from the sqrt(N) error bars (no rescaling by chi^2).
    x: bin positions in ns, y: counts.  Returns tau/dtau in ns, A0 = amplitude at t = 0."""
    sig = np.sqrt(np.maximum(y, 1.0))
    u = (x - x[0]) / 1000.0  # us since first fitted bin, keeps parameters O(1)

    def model(u, A, tau, B):
        return A * np.exp(-u / tau) + B

    tail = max(y[-len(y) // 4:].mean(), 0.0)
    p0 = [max(y[:3].mean() - tail, 1.0), 2.0, tail]
    popt, pcov = curve_fit(model, u, y, p0=p0, sigma=sig, absolute_sigma=True, maxfev=20000)
    A, tau_us, B = popt
    mu = model(u, *popt)
    # amplitude extrapolated back to t = 0
    k = np.exp(x[0] / 1000.0 / tau_us)
    A0 = A * k
    g = np.array([k, -A0 * x[0] / 1000.0 / tau_us**2, 0.0])
    chi2 = float(np.sum(((y - mu) / sig) ** 2))
    dof = int(y.size - 3)
    return dict(tau=tau_us * 1000, dtau=np.sqrt(pcov[1, 1]) * 1000, A0=A0, dA0=float(np.sqrt(g @ pcov @ g)),
                B=B, dB=np.sqrt(pcov[2, 2]), chi2=chi2, dof=dof, p=float(chi2_dist.sf(chi2, dof)),
                n_fit=int(y.sum()), x=x, y=y, mu=mu)


def binned(t, bin_ns=BIN_NS, t0=80, t1=RANGE_NS[1]):
    """Histogram decay times in bins starting at t0 (edges t0, t0+w, ...; only whole bins below t1)
    and fit with sqrt(N) errors.  Ticks are multiples of 20 ns, so bin position = mean tick value."""
    edges = np.arange(t0, t1 + 1, bin_ns)
    y, edges = np.histogram(t, bins=edges)
    x = edges[:-1] + (bin_ns - 20) / 2
    return sqrtn_fit(x, y.astype(float))


def fit(decay_times):
    r = binned(decay_times, BIN_NS, t0=80)
    return dict(A=r["A0"], dA=r["dA0"], tau_ns=r["tau"], dtau_ns=r["dtau"], B=r["B"], dB=r["dB"],
                chi2=r["chi2"], dof=r["dof"], n_fit_events=r["n_fit"])


def gf(tau_ns, dtau_ns):
    t = tau_ns * 1e-9
    g_si = 8 * HBAR**3 / (M_MU**2 * C**2) * np.sqrt(3 * np.pi**3 * HBAR / (t * M_MU))
    g = g_si / ((HBAR * C) ** 3 / J_PER_GEV**2)
    return g, g * dtau_ns / (2 * tau_ns)


def hms(sec):
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def local(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(LOCAL)


def main():
    stats = {}
    for name, (fname, floor, hv, thr) in RUNS.items():
        col1, ep = load(fname)
        st = summarize(col1, ep)
        st.update(file=fname, floor=floor, hv=hv, thr=thr)
        stats[name] = st

    results = {}
    for name, st in stats.items():
        results[name] = {**{k: v for k, v in st.items() if k != "decay_times"}, **fit(st["decay_times"])}
        results[name]["fit500"] = binned(st["decay_times"], BIN_NS, t0=500)  # Table 1: decays < 500 ns discarded
    for name, members in COMBOS.items():
        dt = np.concatenate([stats[m]["decay_times"] for m in members])
        agg = dict(
            n_decays=sum(stats[m]["n_decays"] for m in members),
            n_incident=sum(stats[m]["n_incident"] for m in members),
            live_s=sum(stats[m]["live_s"] for m in members),
            members=members,
        )
        results[name] = {**agg, **fit(dt)}
        results[name]["fit500"] = binned(dt, BIN_NS, t0=500)

    for name, r in results.items():
        r["G_F"], r["dG_F"] = gf(r["tau_ns"], r["dtau_ns"])
        r["stop_rate_per_hr"] = r["n_decays"] / (r["live_s"] / 3600)
        r["stop_rate_err"] = np.sqrt(r["n_decays"]) / (r["live_s"] / 3600)
        r["singles_rate_hz"] = r["n_incident"] / r["live_s"]
        r["stop_fraction"] = r["n_decays"] / r["n_incident"]

    # ratio R = R10 / R3 (stop rate)
    r3, r10 = results["Floor3 combined"], results["Floor10 combined"]
    R = r10["stop_rate_per_hr"] / r3["stop_rate_per_hr"]
    dR = R * np.hypot(1 / np.sqrt(r10["n_decays"]), 1 / np.sqrt(r3["n_decays"]))
    Rf = r10["stop_fraction"] / r3["stop_fraction"]
    dRf = Rf * np.hypot(1 / np.sqrt(r10["n_decays"]), 1 / np.sqrt(r3["n_decays"]))

    # ---- print ----
    for name, r in results.items():
        line = f"{name:18s} tau={r['tau_ns']/1000:.4f}±{r['dtau_ns']/1000:.4f} us  " \
               f"B={r['B']:.3f}±{r['dB']:.3f}  chi2/dof={r['chi2']:.1f}/{r['dof']}  " \
               f"N_dec={r['n_decays']}  N_inc={r['n_incident']}  T={hms(r['live_s'])}  " \
               f"stop={r['stop_rate_per_hr']:.2f}±{r['stop_rate_err']:.2f}/hr  " \
               f"singles={r['singles_rate_hz']:.3f} Hz  G_F={r['G_F']*1e5:.4f}±{r['dG_F']*1e5:.4f}e-5"
        if "start_epoch" in r:
            line += f"  [{local(r['start_epoch']):%Y-%m-%d %H:%M:%S %Z} -> {local(r['end_epoch']):%Y-%m-%d %H:%M:%S %Z}]"
        print(line)
    print(f"R = R10/R3 (stops/hr)        = {R:.4f} ± {dR:.4f}")
    print(f"R' (stop fraction ratio)     = {Rf:.4f} ± {dRf:.4f}")

    # ---- LaTeX rows ----
    rows = []
    for name in RUNS:
        r = results[name]
        rows.append(
            f"{name.replace('_', r'\_')} & {r['floor']} & {local(r['start_epoch']):%m/%d %H:%M} & "
            f"{hms(r['live_s'])} & ${r['fit500']['tau']/1000:.3f} \\pm {r['fit500']['dtau']/1000:.3f}$ & "
            f"{r['n_decays']} & {r['n_incident']} \\\\")
    rows.append(r"\midrule")
    for name in COMBOS:
        r = results[name]
        rows.append(
            f"{name} & -- & -- & {hms(r['live_s'])} & "
            f"${r['fit500']['tau']/1000:.3f} \\pm {r['fit500']['dtau']/1000:.3f}$ & "
            f"{r['n_decays']} & {r['n_incident']} \\\\")
    (HERE / "table_rows.tex").write_text("\n".join(rows) + "\n")

    # derived-quantity rows
    drows = []
    for name, r in results.items():
        drows.append(
            f"{name.replace('_', r'\_')} & ${r['B']:.2f} \\pm {r['dB']:.2f}$ & "
            f"{r['chi2']:.0f}/{r['dof']} & ${r['stop_rate_per_hr']:.1f} \\pm {r['stop_rate_err']:.1f}$ & "
            f"{r['singles_rate_hz']:.3f} & {100*r['stop_fraction']:.3f} \\\\")
    (HERE / "derived_rows.tex").write_text("\n".join(drows) + "\n")
    (HERE / "ratio.tex").write_text(
        f"\\newcommand{{\\Rstop}}{{{R:.3f} \\pm {dR:.3f}}}\n"
        f"\\newcommand{{\\Rfrac}}{{{Rf:.3f} \\pm {dRf:.3f}}}\n")

    for v in results.values():
        f5 = v.pop("fit500")
        v["tau500_ns"], v["dtau500_ns"] = float(f5["tau"]), float(f5["dtau"])
    out = {k: {kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv)
               for kk, vv in v.items()} for k, v in results.items()}
    out["R_stop"] = [R, dR]
    out["R_fraction"] = [Rf, dRf]
    (HERE / "results.json").write_text(json.dumps(out, indent=2, default=int))


if __name__ == "__main__":
    main()
