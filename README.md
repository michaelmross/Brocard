# Brocard Primes: Variance and Correlations

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25097410-blue.svg)](https://doi.org/10.5281/zenodo.25097410)

Data, code and analysis record for [*Brocard Primes: Variance and Correlations*](https://doi.org/10.5281/zenodo.25097094) (Ross, M. M., 2026).

For consecutive primes p_k < p_{k+1}, the note compares the number of primes between p_k^2 and p_{k+1}^2 with Cramér's model and with the Hardy–Littlewood (Montgomery–Soundararajan) variance, for every cell with p_k ≥ 1000 and p_{k+1} ≤ 10,000,019. Sweep A was analyzed first. Sweeps B, C and D were held out: predictions for each were recorded from its cell boundaries before any of its deviations was computed.

## Contents

| Path | What it is |
|---|---|
| `code/brocard_cell_distribution.py` | Regenerates the note's tables, figures and statistics from the sweep files |
| `data/4x10e12_sweep_ratio.csv` | Sweep A: 148,934 cells, p_{k+1} ≤ 2,000,029 (squares up to 4×10^12) |
| `data/1.6x10e13_sweep_ratio.csv` | Sweep B: 134,213 rows. The first repeats the last row of sweep A, and the other 134,212 continue to p_{k+1} = 4,000,037 (squares up to 1.6×10^13) |
| `data/3.6x10e13_sweep_ratio.csv` | Sweep C: 129,704 rows. The first repeats the last row of sweep B, and the other 129,703 continue to p_{k+1} = 6,000,011 (squares up to 3.6×10^13) |
| `data/1x10e14_sweep_ratio.csv` | Sweep D: 251,730 cells, from (6,000,011, 6,000,023) to (9,999,991, 10,000,019) (squares just above 10^14) |
| `output/band_statistics.csv` | Table 1 |
| `output/heldout_single.csv` | Table 2 |
| `output/block_sums.csv`, `output/lag_correlations.csv` | Tables 3 and 4 and Figure 2, by data set: `A+B`, `C`, `D`, and `all` (all four sweeps, as in Figure 2) |
| `output/joint_tests.csv` | Table 4 |
| `output/lag_scan_pooled.csv` | Lags 1 to 30, deviations from the prediction pooled over the three data sets (the lag-8 observation) |
| `output/brocard_cell_deviations.png` | Figure 1 |
| `output/brocard_joint_structure.png` | Figure 2 |
| `output/run_log.txt` | Console output of the script when it wrote the files in `output/` (a later run from a fresh unpacking of this bundle printed the same) |
| `record/prime_counts_analysis_record.ipynb` | The analysis record (see below) |
| `record/sweepC_predictions.json`, `record/sweepD_predictions.json` | The predictions for sweeps C and D, as saved by the runs that recorded them |

## Data format

One row per pair of consecutive primes p1 < p2. Sweep A starts at (2, 3).

| Column | Meaning |
|---|---|
| `p1`, `p2` | Consecutive primes |
| `Gap` | p2 − p1 |
| `Initial` | p2² − p1² − 1, the number of integers strictly between p1² and p2² |
| `Removed` | Integers strictly between p1² and p2² removed as composite |
| `Survivors` | Primes strictly between p1² and p2² |
| `Ratio` | Survivors / Initial, rounded to 4 decimals |

All four files are UTF-8 with Windows (CRLF) line endings. The script uses only the first six columns.

The files of sweeps C and D were exported again in this format after the analysis. The files that the analysis read held the same cells with the same counts, in the same order, laid out differently. Sweep C was in two UTF-16 files without the `Ratio` column, which met at p_{k+1} = 5,000,011. The file of sweep D had 12 further columns written by the sweep program, and one further cell, (10,000,019, 10,000,079), beyond the range for which predictions were recorded, which the analysis left out. The record (section 21) compares the two versions cell by cell.

SHA-256 checksums:

```
ec4ceec5a48d1577e7c02184c4869741d729eb06c9c087e9c4de7528f8820c27  data/4x10e12_sweep_ratio.csv
60bd2d56437a403c0c9189dd5e64e49b883106ca8576a780508a5ebd50ed85b7  data/1.6x10e13_sweep_ratio.csv
3e2703a743d98726f78b835b48bd4bc8d669026e39ef71c1db88940f115d2540  data/3.6x10e13_sweep_ratio.csv
84698052da9366184036fec08e5277f3f517316cca9e481fe7c480a304656372  data/1x10e14_sweep_ratio.csv
```

## Reproducing the results

Requires Python 3 with numpy, pandas, scipy and matplotlib. The outputs here were made with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and matplotlib 3.11.2.

From this folder:

```
python code/brocard_cell_distribution.py
```

The script reads the four files in `data/`, checks the row identities (consecutive pairs, `Gap`, `Initial`, `Survivors + Removed`) and that each row repeated at a file boundary is identical, would leave out any cell beyond p_{k+1} = 10,000,019 (there is none), writes the tables and figures to `output/` (replacing those there) and prints the statistics quoted in the note. It takes about ten seconds. Use `--data` and `--out` to point it elsewhere.

The script recomputes the held-out predictions from the cell boundaries alone, with the same random seed (20261214) for the simulated range of the fewest primes in a cell, and they agree with the predictions recorded before the data were read.

Standard errors printed for correlations (1/√n) and standard deviations (1/√(2n)) are nominal: they treat the observations as independent.

## The analysis record

`record/prime_counts_analysis_record.ipynb` holds, in the order run, every run that computed from the sweep data, recorded predictions for it, drew a figure of it or ran the script, from the first look at sweep A to the final run of the script. Each cell has the run's code and recorded output, and its metadata (`metadata.run.times`) gives the start and end times in UTC. Runs that only looked up references, worked on the text of the note or inspected the record are left out, as are two runs that redrew the figures only to check their layout. None of the omitted runs computed a new result from the sweep data, and no run before the first in the record read a sweep file.

The notebook was assembled from the compute log, not re-executed. It documents what was run and is not meant to be run again: its paths are those of the analysis machine, and some cells load helpers that exist only there. Use the script to reproduce the results.

Each set of predictions was recorded before the statistics it predicts were computed:

| Predictions | Recorded (UTC) | Data first read (UTC) | Tested (UTC) |
|---|---|---|---|
| Sweep B: (P1)–(P5) | 11 Dec 2026, 04:23:05 | 11 Dec, 04:22:38, for the integrity checks only | 11 Dec, 04:23:34 |
| Sweeps A and B: (Q1), (Q2) | 11 Dec, 12:47:46 | Examined earlier for the single-cell statistics only | 11 Dec, 12:48:08 |
| Sweep C: (P1)–(P7), (Q1), (Q2′), (Q3) | 14 Dec, 18:56:57 | 14 Dec, 18:58:47 | 14 Dec, 18:59:46 |
| Sweep D: (P1)–(P7), (Q1), (Q2′), (Q3) | 14 Dec, 19:04:30 | 16 Dec, 01:39:57 | 16 Dec, 01:40:52 |

These times come from the compute log. They are not an external timestamp. The record labels the predictions for sweeps C and D as C1–C9 and D1–D9. In the note's names, C1–C4 are (P1)–(P4), C5 is (P5) with (P6), C6 is (Q1), C7 is (Q2′), C8 is (Q3) and C9 is (P7), and likewise for D.

The sieve recounts and the checks that the rows are exactly the consecutive pairs of primes are in the record: for sweeps A and B in sections 1 and 2, for sweep C in sections 15 and 16, and for sweep D in section 18. For sweeps C and D these ran on the files that the analysis read, and section 21 shows that the files here agree with them cell by cell. The script does not repeat them.
