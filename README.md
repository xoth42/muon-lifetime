# Muon lifetime from cosmic-ray stops

Measurement of the muon lifetime with a TeachSpin Muon Physics apparatus (plastic
scintillator + PMT), from four multi-day runs on two floors of a university tower
building (floors 3 and 10), about 600 h in total.

**Result (all data, fit from 500 ns):** τ = 2.064 ± 0.017 (stat) ± 0.044 (sys) µs.

## Data (`data/`)

| File | Floor | Start (US Eastern) | Duration | Decays | Incident clicks |
|---|---|---|---|---|---|
| `Floor3_run1(11-4).data` | 3 | 11/04 13:55 | 120:18:36 | 6268 | 2437374 |
| `Floor3_run2(11-23).data` | 3 | 11/23 16:43 | 142:54:55 | 7671 | 3977933 |
| `Floor10_run1(11-9).data` | 10 | 11/09 14:49 | 190:12:58 | 13503 | 5999653 |
| `Floor10_run2(11-17).data` | 10 | 11/17 13:46 | 146:29:53 | 10311 | 4441886 |

Format (TeachSpin software output), two whitespace-separated columns per line:

- **column 1:** if < 40000, a decay: time in ns between the two clicks (20 ns FPGA
  resolution, 20 µs window). If ≥ 40000, it is 40000 + the number of timeouts
  (single clicks with no second click within 20 µs) since the last line.
- **column 2:** Unix time stamp, seconds.

Incident muons = decays + total timeouts. Run time = last − first time stamp.

## Analysis (`analysis/`)

- `scratch_fits.py`: loads the data and does the core fit. N(t) = A e^(−t/τ) + C, weighted
  least squares on 0.5 µs bins (as in the lab procedure) with √N errors; fit start
  500 ns. Writes the run tables and `results.json`.
- `scratch_allfits.py`: every dataset, fit starts 80 ns and 500 ns.
- `scratch_sensitivity.py`: dependence on bin width, fit start, and fit end; KS tests;
  per-day stability; residuals.
- `scratch_events.py`: per-run unbinned decay plots (every 20 ns value is one point).
- `scratch_poster.py`, `scratch_poster_variants.py`: summary numbers, uncertainty
  budget, and poster figures.
- `muon_scratch.tex`: working notes that collect all of the above.

## Rebuild

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=../.venv/bin/python analysis/build.sh
```

`PY` is resolved from inside `analysis/`. Building the PDF also needs a LaTeX
install with `latexmk` (siunitx, booktabs, amssymb).
