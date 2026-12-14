"""Scratch: full fitted-parameter table for every dataset.

Datasets: the four runs, Floor3 combined, Floor10 combined, All combined.
(26-11-04-13-55.data is byte-identical to Floor3_run1(11-4).data, so it is not repeated.)
Model: N(t) = A0 exp(-t/tau) + B per 500 ns bin, least squares with sqrt(N) errors (scratch_fits.binned),
fit window [t0, 20 us) with t0 = 80 ns (baseline) and t0 = 500 ns (recommended, see sensitivity section).
Writes allfits_rows.tex.
"""
from pathlib import Path

import numpy as np

import scratch_fits as sf
from scratch_sensitivity import binned_fit, times

HERE = Path(__file__).resolve().parent
STARTS = (80, 500)


def datasets():
    T = {n: times(n)[0] for n in sf.RUNS}
    T["Floor3 combined"] = np.concatenate([T["Floor3_run1"], T["Floor3_run2"]])
    T["Floor10 combined"] = np.concatenate([T["Floor10_run1"], T["Floor10_run2"]])
    T["All combined"] = np.concatenate([T[n] for n in sf.RUNS])
    return T


def main():
    T = datasets()
    esc = lambda s: s.replace("_", r"\_")
    rows, grows, fits = [], [], {}
    for n, t in T.items():
        fits[n] = {t0: binned_fit(t, sf.BIN_NS, t0=t0) for t0 in STARTS}
        for k, t0 in enumerate(STARTS):
            r = fits[n][t0]
            G, dG = sf.gf(r["tau"], r["dtau"])
            label = esc(n) if k == 0 else ""
            rows.append(
                f"{label} & {t0} & {r['n_fit']} & ${r['A0']:.1f} \\pm {r['dA0']:.1f}$ & "
                f"${r['tau']/1000:.3f} \\pm {r['dtau']/1000:.3f}$ & ${r['B']:.3f} \\pm {r['dB']:.3f}$ & "
                f"{r['chi2']:.0f}/{r['dof']} & {r['chi2']/r['dof']:.2f} & {r['p']:.2g} & "
                f"${G*1e5:.3f} \\pm {dG*1e5:.3f}$ \\\\")
            print(f"{n:17s} t0={t0:3d}  N={r['n_fit']:5d}  A0={r['A0']:.1f}±{r['dA0']:.1f}  "
                  f"tau={r['tau']/1000:.4f}±{r['dtau']/1000:.4f}  B={r['B']:.3f}±{r['dB']:.3f}  "
                  f"chi2={r['chi2']:.0f}/{r['dof']} p={r['p']:.2g}  G_F={G*1e5:.4f}±{dG*1e5:.4f}")
        rows.append(r"\addlinespace")
    (HERE / "allfits_rows.tex").write_text("\n".join(rows[:-1]) + "\n")


if __name__ == "__main__":
    main()
