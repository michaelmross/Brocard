# Brocard Primes: Variance and Correlations

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25097410-blue.svg)](https://doi.org/10.5281/zenodo.25097410)

Data, code and analysis record for [*Brocard Primes: Variance and Correlations*](https://doi.org/10.5281/zenodo.25097094) (Ross, M. M., 2026).

For consecutive primes p_k < p_{k+1}, the note compares the number of primes between p_k^2 and p_{k+1}^2 with Cramér's model and with the Hardy–Littlewood (Montgomery–Soundararajan) variance, for every cell with p_k ≥ 1000 and p_{k+1} ≤ 4,000,037.

## Contents

| Path | What it is |
|---|---|
| `code/brocard_cell_distribution.py` | Regenerates the note's tables, figures and statistics from the two sweep files |
| `data/4x10e12_sweep_ratio.csv` | Sweep A: 148,934 cells, p_{k+1} ≤ 2,000,029 (squares up to 4×10^12) |
| `data/1.6x10e13_sweep_ratio.csv` | Sweep B: 134,213 rows. The first repeats the last row of sweep A, and the other 134,212 continue to p_{k+1} = 4,000,037 (squares up to 1.6×10^13) |
| `output/band_statistics.csv` | Table 1 |
| `output/block_sum_statistics.csv`, `output/lag_correlations.csv` | Table 2 |
| `output/brocard_cell_deviations.png` | Figure 1 |
| `output/brocard_joint_structure.png` | Figure 2 |
| `output/run_log.txt` | Console output of the final run of the script |
| `record/prime_counts_analysis_record.ipynb` | The analysis record (see below) |

## Data format

One row per pair of consecutive primes p1 < p2, starting at (2, 3).

| Column | Meaning |
|---|---|
| `p1`, `p2` | Consecutive primes |
| `Gap` | p2 − p1 |
| `Initial` | p2² − p1² − 1, the number of integers strictly between p1² and p2² |
| `Removed` | Integers strictly between p1² and p2² removed as composite |
| `Survivors` | Primes strictly between p1² and p2² |
| `Ratio` | Survivors / Initial, rounded to 4 decimals |

SHA-256 checksums:

```
ec4ceec5a48d1577e7c02184c4869741d729eb06c9c087e9c4de7528f8820c27  data/4x10e12_sweep_ratio.csv
60bd2d56437a403c0c9189dd5e64e49b883106ca8576a780508a5ebd50ed85b7  data/1.6x10e13_sweep_ratio.csv
```

## Reproducing the results

Requires Python 3 with numpy, pandas, scipy and matplotlib. The outputs here were made with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and matplotlib 3.11.2.

From this folder:

```
python code/brocard_cell_distribution.py
```

The script reads the two files in `data/`, checks the row identities (consecutive pairs, `Initial`, `Survivors + Removed`), writes the tables and figures to `output/` (replacing those there) and prints the statistics quoted in the note. It takes a few seconds. Use `--sweep-a`, `--sweep-b` and `--out` to point it elsewhere.

Standard errors printed for correlations (1/√n) and standard deviations (1/√(2n)) are nominal: they treat the observations as independent.

## The analysis record

`record/prime_counts_analysis_record.ipynb` holds, in the order run, every run that computed from the sweep data, drew a figure of it or ran the script, from the first look at sweep A to the final run of the script. Each cell has the run's code and recorded output, and its metadata (`metadata.run.times`) gives the start and end times in UTC. Runs that only looked up references, worked on the text of the note or inspected the record are left out, as is one run that redrew the figures only to check their layout. None of the omitted runs computed a new result from the sweep data, and no earlier run read either sweep file.

The notebook was assembled from the compute log, not re-executed. It documents what was run and is not meant to be run again: its paths are those of the analysis machine, and some cells load helpers that exist only there. Use the script to reproduce the results.

The predictions tested in the note were recorded before the statistics they predict were computed:

| Step | Recorded (UTC, 11 Dec 2026) | Tested |
|---|---|---|
| Held-out test on sweep B, (P1)–(P5) | 04:23:05 | 04:23:34 |
| Sums of cells and lags 2–10, (Q1)–(Q2) | 12:47:46 | 12:48:08 |

These times come from the compute log. They are not an external timestamp.

The sieve recounts of seven cells (three in sweep A, four in sweep B) and the check that the rows are exactly the consecutive pairs of primes up to 4,000,037 are in sections 1 and 2 of the record. The script does not repeat them.

## License

Code: MIT. Note and data: CC-BY 4.0.
