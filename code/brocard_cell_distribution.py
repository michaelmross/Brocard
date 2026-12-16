#!/usr/bin/env python3
"""Prime counts in Brocard cells (p_k^2, p_{k+1}^2): variance and correlations.

Regenerates the tables, figures and statistics of the note
"Brocard Primes: Variance and Correlations" from the sweep files:

  A  4x10e12_sweep_ratio.csv     cells with p_{k+1} <= 2,000,029
  B  1.6x10e13_sweep_ratio.csv   through p_{k+1} = 4,000,037; its first row repeats A's last
  C  3.6x10e13_sweep_ratio.csv   through p_{k+1} = 6,000,011; its first row repeats B's last
  D  1x10e14_sweep_ratio.csv     through p_{k+1} = 10,000,019

Only the columns p1, p2, Gap, Initial, Removed and Survivors are read. Repeated boundary
rows are checked to be identical and kept once, and any cell beyond p_{k+1} = 10,000,019,
the end of the range for which predictions were recorded, is left out. The analysis uses
the cells with p1 >= 1000.

Outputs (in ../output by default):
  band_statistics.csv          Table 1
  heldout_single.csv           Table 2: held-out single-cell tests of sweeps B, C and D
  joint_tests.csv              Table 3: joint tests of A+B (Q1-Q2), C and D
  block_sums.csv               sums of m cells by data set (A+B, C, D, all); Figure 2a uses "all"
  lag_correlations.csv         lags 1-30 by data set; Figure 2b uses "all", lags 1-10
  lag_scan_pooled.csv          lags 1-30, deviations pooled over A+B, C and D (the lag-8 observation)
  brocard_cell_deviations.png  Figure 1
  brocard_joint_structure.png  Figure 2

The predictions of the held-out tests are recomputed here from the cell boundaries alone, as
they were recorded before each sweep was read (the analysis record holds those runs). The
direct sieve recounts and the check that the rows are exactly the consecutive prime pairs are
in the analysis record, not here. Standard errors are nominal: 1/sqrt(n) for correlations and
1/sqrt(2n) for standard deviations, as for independent observations.

Usage:
    python brocard_cell_distribution.py [--data DIR] [--out DIR]

Requires numpy, pandas, scipy and matplotlib.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import (LogLocator, LogFormatterMathtext, NullFormatter,
                               FixedLocator, FixedFormatter)
from scipy.special import expi
from scipy.stats import norm, skew, kurtosis

HERE = Path(__file__).resolve().parent
B_MS = 1 - np.euler_gamma - math.log(2 * math.pi)   # Montgomery-Soundararajan constant B
CUTOFF = 1_000                                      # analysis uses cells with p1 >= CUTOFF
P_END = 10_000_019                                  # last upper root analyzed
SWEEPS = [("A", ["4x10e12_sweep_ratio.csv"]),
          ("B", ["1.6x10e13_sweep_ratio.csv"]),
          ("C", ["3.6x10e13_sweep_ratio.csv"]),
          ("D", ["1x10e14_sweep_ratio.csv"])]
COLS = ["p1", "p2", "Gap", "Initial", "Removed", "Survivors"]
SEED = 20261214                                     # seed used when the fewest-primes ranges were recorded


def read_sweep(path):
    with open(path, "rb") as fh:
        head = fh.read(2)
    enc = "utf-16" if head in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return pd.read_csv(path, encoding=enc, usecols=COLS)


def load(data_dir):
    parts = [read_sweep(data_dir / f).assign(sweep=lab) for lab, files in SWEEPS for f in files]
    d = pd.concat(parts, ignore_index=True)
    dup = d.duplicated(["p1", "p2"], keep=False)
    if dup.any():
        same = d[dup].groupby(["p1", "p2"])[["Initial", "Removed", "Survivors"]].nunique()
        assert (same == 1).all().all(), "repeated boundary rows differ"
    d = d.drop_duplicates(["p1", "p2"], keep="first")
    beyond = d[d.p2 > P_END]
    d = d[d.p2 <= P_END].reset_index(drop=True)
    p1 = d.p1.to_numpy(np.int64)
    p2 = d.p2.to_numpy(np.int64)
    assert (p2[:-1] == p1[1:]).all(), "cells are not consecutive"
    assert (d.Gap.to_numpy() == p2 - p1).all(), "Gap != p2 - p1"
    assert (d.Initial.to_numpy() == p2 * p2 - p1 * p1 - 1).all(), "Initial != p2^2 - p1^2 - 1"
    assert (d.Survivors + d.Removed == d.Initial).all(), "Survivors + Removed != Initial"
    x1, x2 = p1.astype(float) ** 2, p2.astype(float) ** 2
    with np.errstate(invalid="ignore"):
        d["E"] = expi(np.log(x2)) - expi(np.log(x1))               # li(p2^2) - li(p1^2)
        d["kappa"] = (np.log(x1 / (x2 - x1)) + B_MS) / np.log(x1)   # Hardy-Littlewood variance factor
        d["kappa_cramer"] = 1 - 1 / np.log(x1)                      # Cramer variance factor
        d["r"] = d.Survivors / d.E - 1
        d["zP"] = (d.Survivors - d.E) / np.sqrt(d.E)
        d["z"] = d.zP / np.sqrt(d.kappa)
    counts = ", ".join(f"{lab} {int((d.sweep == lab).sum())}" for lab, _ in SWEEPS)
    print(f"cells: {len(d)} ({counts}); repeated boundary rows dropped: {int(dup.sum()) // 2}; "
          f"largest p2 {int(p2[-1])}; left out beyond p2 = {P_END}: "
          f"{[(int(a), int(b)) for a, b in zip(beyond.p1, beyond.p2)]}")
    return d[d.p1 >= CUTOFF].reset_index(drop=True)


def bands(d):
    a = d.sweep == "A"
    return [("A", a & (d.p1 < 1e4)), ("A", a & (d.p1 >= 1e4) & (d.p1 < 1e5)),
            ("A", a & (d.p1 >= 1e5) & (d.p1 < 1e6)), ("A", a & (d.p1 >= 1e6)),
            ("B", d.sweep == "B"), ("C", d.sweep == "C"), ("D", d.sweep == "D"), ("all", d.sweep.notna())]


def band_table(d):
    rows = []
    for lab, m in bands(d):
        g = d[m]
        n = len(g)
        rows.append(dict(
            sweep=lab, p1_min=int(g.p1.min()), p1_max=int(g.p1.max()), cells=n, median_E=g.E.median(),
            sd_r_obs=g.r.std(), sd_r_pred=math.sqrt((g.kappa / g.E).mean()),
            sd_zP_obs=g.zP.std(), sd_zP_pred_MS=math.sqrt(g.kappa.mean()),
            sd_zP_pred_Cramer=math.sqrt(g.kappa_cramer.mean()),
            mean_z=g.z.mean(), sd_z=g.z.std(), min_z=g.z.min(), max_z=g.z.max(),
            n_gt3=int((g.z.abs() > 3).sum()), exp_gt3=2 * n * norm.sf(3),
            n_gt4=int((g.z.abs() > 4).sum()), exp_gt4=2 * n * norm.sf(4)))
    return pd.DataFrame(rows)


def null_max(n, prob):
    """Quantile of max |Z| over n independent standard normals."""
    return float(norm.isf((1 - prob ** (1 / n)) / 2))


def fewest_primes_range(t):
    """Central 95% range of the fewest primes in any cell, simulating independent Gaussian cells."""
    E = t.E.to_numpy()
    sd = np.sqrt(t.kappa.to_numpy() * E)
    cand = np.nonzero(E - 7 * sd < E.min() + 2 * sd[np.argmin(E)])[0]
    rng = np.random.default_rng(SEED)
    sims = E[cand][None, :] + sd[cand][None, :] * rng.standard_normal((20000, len(cand)))
    lo, hi = np.percentile(np.floor(sims.min(1) + 0.5), [2.5, 97.5])
    return float(lo), float(hi)


def single_tests(t, lab):
    """Held-out single-cell tests: (P1)-(P5) for sweep B, tests 1-5 and 9 for sweeps C and D."""
    n = len(t)
    z = t.z.to_numpy()
    r = t.r.to_numpy()
    tw = (t.Gap == 2).to_numpy()
    rows = []

    def add(test, predicted, observed, passed):
        rows.append(dict(sweep=lab, test=test, predicted=predicted, observed=observed, passed=bool(passed)))

    add("mean z", "within 0.01 of 0", f"{z.mean():+.4f}", abs(z.mean()) < 0.01)
    sdz = t.z.std()
    add("sd z", "0.99 to 1.01", f"{sdz:.4f}", 0.99 <= sdz <= 1.01)
    for thr in (3, 4):
        e = 2 * n * norm.sf(thr)
        k = int((np.abs(z) > thr).sum())
        add(f"cells with |z|>{thr}", f"{e:.1f} +/- {2 * math.sqrt(e):.1f}", k, abs(k - e) <= 2 * math.sqrt(e))
    mz = float(np.abs(z).max())
    lo, hi = null_max(n, 0.025), null_max(n, 0.975)
    add("largest |z|", f"{lo:.2f} to {hi:.2f}", f"{mz:.2f}", lo <= mz <= hi)
    rt = r[tw]
    add("twin-root cells: every |S/E-1| < 0.5%", f"{int(tw.sum())} cells",
        f"{100 * rt.min():+.3f}% to {100 * rt.max():+.3f}%", np.abs(rt).max() < 0.005)
    if lab != "B":
        nt = int(tw.sum())
        mzt = float(np.abs(z[tw]).max())
        lo, hi = null_max(nt, 0.025), null_max(nt, 0.975)
        add("twin-root cells: largest |z|", f"{lo:.2f} to {hi:.2f}", f"{mzt:.2f}", lo <= mzt <= hi)
        S = t.Survivors.to_numpy()
        i = int(np.argmin(S))
        lo, hi = fewest_primes_range(t)
        add("fewest primes in a cell", f"{lo:,.0f} to {hi:,.0f}",
            f"{int(S[i]):,} in ({int(t.p1.iloc[i]):,}, {int(t.p2.iloc[i]):,})", lo <= S[i] <= hi)
    return rows


def block_stats(t, max_m, min_blocks=0):
    """Spread of sums of m consecutive cells, blocks aligned from the first cell of t."""
    p1 = t.p1.to_numpy(float)
    p2 = t.p2.to_numpy(float)
    x1 = p1 ** 2
    H = p2 ** 2 - x1
    E = t.E.to_numpy()
    kap = t.kappa.to_numpy()
    S = t.Survivors.to_numpy(float)
    rows = []
    m = 1
    while m <= max_m:
        nb = len(t) // m
        idx = np.arange(nb * m).reshape(nb, m)
        xb, Hb = x1[idx[:, 0]], H[idx].sum(1)
        keep = Hb <= 0.02 * xb                       # blocks short relative to x
        if keep.sum() >= max(min_blocks, 2):
            idx, xb, Hb = idx[keep], xb[keep], Hb[keep]
            Eb, Tb = E[idx].sum(1), S[idx].sum(1)
            kb = (np.log(xb / Hb) + B_MS) / np.log(xb)  # Hardy-Littlewood factor for the whole block
            Z = (Tb - Eb) / np.sqrt(kb * Eb)
            n = Z.size
            se = 1 / math.sqrt(2 * n)
            sd = float(Z.std(ddof=1))
            rows.append(dict(m=m, blocks=n, sd=sd, se=se, tol=2 * se + 0.03,
                             sd_ind=math.sqrt(np.mean((kap[idx] * E[idx]).sum(1) / (kb * Eb))),
                             sd_cramer=math.sqrt(np.mean((1 - 1 / np.log(xb)) / kb)),
                             passed=abs(sd - 1) <= 2 * se + 0.03))
        m *= 2
    return pd.DataFrame(rows)


def lag_stats(t, J):
    """Lag-j correlations of z against the mean over the same pairs of the correlation from (2)."""
    p1 = t.p1.to_numpy(float)
    p2 = t.p2.to_numpy(float)
    H = p2 ** 2 - p1 ** 2
    z = t.z.to_numpy()
    F = lambda h: np.where(h > 0, h * np.log(np.maximum(h, 1.0)), 0.0)
    cumH = np.concatenate([[0.0], np.cumsum(H)])
    rows = []
    for j in range(1, J + 1):
        k = np.arange(len(t) - j)
        H1, H2 = H[k], H[k + j]
        G = cumH[k + j] - cumH[k + 1]                # length of the cells strictly between
        xr = p2[k] ** 2
        L = np.log(xr)
        cov = -(F(H1 + G + H2) - F(H1 + G) - F(G + H2) + F(G)) / (2 * L ** 2)
        v1 = H1 * (np.log(xr / H1) + B_MS) / L ** 2
        v2 = H2 * (np.log(xr / H2) + B_MS) / L ** 2
        pred = float((cov / np.sqrt(v1 * v2)).mean())
        obs = float(np.corrcoef(z[:-j], z[j:])[0, 1])
        se = 1 / math.sqrt(len(z) - j)
        rows.append(dict(lag=j, observed=obs, predicted=pred, se=se, dev_se=(obs - pred) / se))
    return pd.DataFrame(rows)


def report_cells(d):
    print("\nAll cells with p1 >= 1000")
    n = len(d)
    print(f"  n {n}, mean z {d.z.mean():+.4f}, sd z {d.z.std():.4f}, |z|>3 {int((d.z.abs() > 3).sum())}"
          f" ({2 * n * norm.sf(3):.1f}), |z|>4 {int((d.z.abs() > 4).sum())} ({2 * n * norm.sf(4):.1f})")
    print(f"  smallest expected count {d.E.min():.1f} (p1={int(d.loc[d.E.idxmin(), 'p1'])})")
    gp = d.Gap / d.p1
    i = gp.idxmax()
    print(f"  largest gap ratio g/p1 {gp.max():.5f} (p1={int(d.p1[i])}, g={int(d.Gap[i])}), so every gap is at most"
          f" p1/{math.floor(1 / gp.max())}; smallest kappa {d.kappa.min():.4f}")
    for lab, g in [("all", d)] + [(s, d[d.sweep == s]) for s, _ in SWEEPS]:
        m = g.z.abs().max()
        k = g.z.abs().idxmax()
        pct = (1 - 2 * norm.sf(m)) ** len(g)
        print(f"  {lab}: max|z| {m:.3f} at the {100 * pct:.1f}th percentile of the null maximum"
              f" (cell {int(d.p1[k])}, {int(d.p2[k])}, z {d.z[k]:+.2f});"
              f" skewness {skew(g.z):+.4f}, excess kurtosis {kurtosis(g.z):+.4f}"
              f" (two standard errors {2 * math.sqrt(6 / len(g)):.4f} and {2 * math.sqrt(24 / len(g)):.4f})")
    t = d[d.Gap == 2]
    w = t.r.idxmin()
    print(f"\nTwin-root cells: n {len(t)}, sd z {t.z.std():.4f}, max|z| {t.z.abs().max():.2f};"
          f" worst deficit {100 * d.r[w]:.2f}% at p1={int(d.p1[w])} ({int(d.Survivors[w])} vs {d.E[w]:.1f});"
          f" max |r| above 1e6 {100 * t[t.p1 >= 1e6].r.abs().max():.3f}%")
    for s in ("B", "C", "D"):
        ts = t[t.sweep == s]
        print(f"  sweep {s}: {len(ts)} twin-root cells, fewest primes {int(ts.Survivors.min())},"
              f" |r| at most {100 * ts.r.abs().max():.3f}%")
    print("\nBy gap (sd of z):")
    for lab, m in (("2", d.Gap == 2), ("4", d.Gap == 4), ("6", d.Gap == 6), ("8-12", d.Gap.between(8, 12)),
                   ("14-30", d.Gap.between(14, 30)), (">=32", d.Gap >= 32)):
        print(f"  g={lab:6s} n={int(m.sum()):6d}  sd z {d.z[m].std():.4f}")


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def figure1(d, path):
    style()
    ca, ca_txt, cb, ck = "#a3a3a3", "#6f6f6f", "#1f5fa8", "#222222"
    is_a = (d.sweep == "A").to_numpy()
    is_b = ~is_a
    fig, axs = plt.subplots(1, 3, figsize=(7.37, 2.85),
                            gridspec_kw=dict(width_ratios=[1.2, 1.0, 1.0], wspace=0.55))
    ax = axs[0]
    ax.scatter(d.p1[is_a], d.z[is_a], s=0.25, c=ca, alpha=0.25, lw=0, rasterized=True)
    ax.scatter(d.p1[is_b], d.z[is_b], s=0.25, c=cb, alpha=0.18, lw=0, rasterized=True)
    for y in (-3, 3):
        ax.axhline(y, color=ck, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(8e2, 1.3e7)
    ax.set_ylim(-5.8, 6.2)
    ax.xaxis.set_major_locator(LogLocator(10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.text(1.1e3, 5.3, "sweep A", color=ca_txt, fontsize=7, va="center")
    ax.text(1.2e7, -5.15, "sweeps B–D (held out)", color=cb, fontsize=7, va="center", ha="right")
    ax.text(1.1e3, -3.6, "$z=\\pm 3$", color=ck, fontsize=7, va="center")
    ax.set_xlabel("Lower prime root $p_k$")
    ax.set_ylabel("Scaled deviation $z$")
    ax.set_title("Scaled deviations\nin all four sweeps")
    letter(ax, "a")

    ax = axs[1]
    edges = np.logspace(3, math.log10(1.00002e7), 28)
    cen, sd_obs, se, pred_ms, pred_cr, in_b, counts = [], [], [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = d[(d.p1 >= lo) & (d.p1 < hi)]
        if len(g) < 30:
            continue
        counts.append(len(g))
        cen.append(math.sqrt(lo * hi))
        sd_obs.append(g.zP.std())
        se.append(g.zP.std() / math.sqrt(2 * len(g)))
        pred_ms.append(math.sqrt(g.kappa.mean()))
        pred_cr.append(math.sqrt(g.kappa_cramer.mean()))
        in_b.append((g.sweep != "A").mean() > 0.5)
    cen, sd_obs, se, in_b = map(np.array, (cen, sd_obs, se, in_b))
    print(f"\nFigure 1b: {len(cen)} bins, {min(counts)} to {max(counts)} cells per bin")
    ax.plot(cen, pred_cr, color=ck, lw=0.9, ls="--", zorder=1)
    ax.plot(cen, pred_ms, color=ck, lw=1.0, zorder=1)
    for m, col in ((~in_b, ca), (in_b, cb)):
        ax.errorbar(cen[m], sd_obs[m], yerr=2 * se[m], fmt="o", ms=3.0, color=col, mec=col,
                    elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(8e2, 1.3e7)
    ax.set_ylim(min(sd_obs - 2 * se) - 0.03, 1.07)
    ax.xaxis.set_major_locator(LogLocator(10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.text(1.1e3, pred_cr[0] - 0.035, "Cramér model", fontsize=7, color=ck, va="top")
    ax.text(1.1e3, 0.645, "Hardy–Littlewood", fontsize=7, color=ck, va="center")
    ax.set_xlabel("Lower prime root $p_k$")
    ax.set_ylabel("SD of $(S-E)/\\sqrt{E}$")
    ax.set_title("Spread follows\nHardy–Littlewood")
    letter(ax, "b")

    ax = axs[2]
    t = np.linspace(0, 4.8, 200)
    ax.plot(t, 2 * norm.sf(t), color=ck, lw=1.0, zorder=1)
    tt = np.arange(0, 4.51, 0.25)
    for m, col, kw in ((is_a, ca, dict(ms=4.6, mfc="none", mew=0.9)), (is_b, cb, dict(ms=2.6))):
        zz = np.abs(d.z[m].to_numpy())
        frac = np.array([(zz > v).mean() for v in tt])
        ok = frac > 0
        ax.plot(tt[ok], frac[ok], "o", color=col, mec=col, zorder=3, **kw)
    ax.set_yscale("log")
    ax.set_xlim(-0.15, 4.85)
    ax.set_ylim(1e-6, 2)
    ax.yaxis.set_major_locator(LogLocator(10, numticks=8))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(2.95, 1.5e-2, "Gaussian", fontsize=7, color=ck)
    ax.text(2.0, 0.35, f"A: {round(int(is_a.sum()) / 1000)}k cells", fontsize=7, color=ca_txt)
    ax.text(2.0, 0.09, f"B–D: {round(int(is_b.sum()) / 1000)}k cells", fontsize=7, color=cb)
    ax.set_xlabel("Threshold $t$")
    ax.set_ylabel("Fraction with $|z|>t$")
    ax.set_title("Tails match\na Gaussian")
    letter(ax, "c")
    fig.savefig(path)
    plt.close(fig)


def figure2(blk, lag, path):
    style()
    ck, cg = "#222222", "#8a8a8a"
    fig, axs = plt.subplots(1, 2, figsize=(7.45, 2.8), gridspec_kw=dict(wspace=0.4))
    ax = axs[0]
    m = blk.m.to_numpy()
    ax.plot(m, blk.sd_cramer, color=cg, lw=1.0, ls=":", zorder=1)
    ax.plot(m, blk.sd_ind, color=cg, lw=1.0, ls="--", zorder=1)
    ax.plot(m, np.ones(len(m)), color=ck, lw=1.0, zorder=1)
    ax.errorbar(m, blk.sd, yerr=2 * blk.se, fmt="o", ms=3.2, color=ck, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.75, 1.35 * m.max())
    ax.set_ylim(0.6, blk.sd_cramer.max() + 0.15)
    major = [v for v in (1, 8, 64, 512, 4096) if v <= m.max()]
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in major]))
    ax.xaxis.set_minor_locator(FixedLocator([v for v in m if v not in major]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(1.0, 2.35, "Cramér model (dotted)", fontsize=7, color=cg, va="bottom")
    ax.text(2.0, 1.45, "independent\ncells (dashed)", fontsize=7, color=cg, va="center")
    ax.text(1.0, 0.91, "Hardy–Littlewood (solid)", fontsize=7, color=ck, va="top")
    ax.set_xlabel("Cells per block $m$")
    ax.set_ylabel("SD of scaled block deviation")
    ax.set_title("Block sums keep the\npredicted spread")
    letter(ax, "a")
    ax = axs[1]
    lag = lag[lag.lag <= 10]
    j = lag.lag.to_numpy()
    ax.axhline(0, color=cg, lw=0.9, ls=":", zorder=1)
    ax.plot(j, lag.predicted, "-", color=ck, lw=1.0, zorder=1)
    ax.errorbar(j, lag.observed, yerr=2 * lag.se, fmt="o", ms=3.2, color=ck, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(min((lag.observed - 2 * lag.se).min(), lag.predicted.min()) - 0.006, 0.008)
    ax.xaxis.set_major_locator(FixedLocator(range(1, 11)))
    ax.text(10.4, 0.0025, "Cramér model", fontsize=7, color=cg, ha="right", va="bottom")
    ax.text(2.4, 0.6 * lag.predicted.min(), "Hardy–Littlewood\n(line)", fontsize=7, color=ck, va="center")
    ax.set_xlabel("Lag $j$ (cells)")
    ax.set_ylabel("Correlation of $z_k$ and $z_{k+j}$")
    ax.set_title("Correlations decay\nas predicted")
    letter(ax, "b")
    fig.savefig(path)
    plt.close(fig)


def main():
    default_data = HERE.parent / "data" if (HERE.parent / "data").exists() else HERE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--out", type=Path, default=HERE.parent / "output")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load(args.data)

    table = band_table(d)
    table.to_csv(args.out / "band_statistics.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))
    report_cells(d)

    print("\nHeld-out single-cell tests (predictions from the cell boundaries alone)")
    single = pd.DataFrame([row for s in ("B", "C", "D") for row in single_tests(d[d.sweep == s], s)])
    single.to_csv(args.out / "heldout_single.csv", index=False)
    for r in single.itertuples():
        print(f"  {r.sweep}  {r.test:40s} predicted {r.predicted:24s} observed {str(r.observed):34s}"
              f" {'pass' if r.passed else 'FAIL'}")

    sets = {"A+B": (d[d.sweep.isin(["A", "B"])].reset_index(drop=True), 512, 0),
            "C": (d[d.sweep == "C"].reset_index(drop=True), 1024, 0),
            "D": (d[d.sweep == "D"].reset_index(drop=True), 4096, 40),
            "all": (d, 4096, 40)}
    blocks, lags, summary = [], [], []
    for name, (t, max_m, min_blocks) in sets.items():
        b = block_stats(t, max_m, min_blocks).assign(dataset=name)
        lg = lag_stats(t, 30).assign(dataset=name)
        blocks.append(b)
        lags.append(lg)
        if name == "all":
            continue
        l10 = lg[lg.lag <= 10]
        tested = l10[l10.lag >= 2] if name == "A+B" else l10
        misses = int((tested.dev_se.abs() > 2).sum())
        big = b.iloc[-1]
        at512 = b[b.m == 512].iloc[0]
        s_tol = 2 * math.sqrt(10) / math.sqrt(len(t))
        summary.append(dict(
            dataset=name, cells=len(t), m_max=int(big.m), blocks_at_m_max=int(big.blocks), sd_at_m_max=big.sd,
            tol_at_m_max=big.tol, sd_ind_at_m_max=big.sd_ind, sd_cramer_at_m_max=big.sd_cramer,
            blocks_at_512=int(at512.blocks), sd_at_512=at512.sd, sd_ind_at_512=at512.sd_ind,
            sd_cramer_at_512=at512.sd_cramer, all_block_sizes_pass=bool(b.passed.all()),
            lags_tested="2-10, each within 2 SE" if name == "A+B" else "1-10, at most 2 misses",
            lag_misses=misses, lags_pass=(misses == 0) if name == "A+B" else (misses <= 2),
            lag_sum_observed=l10.observed.sum(), lag_sum_predicted=l10.predicted.sum(),
            lag_sum_tol=s_tol if name != "A+B" else float("nan"),
            lag8_observed=float(l10.observed.iloc[7]), lag8_predicted=float(l10.predicted.iloc[7]),
            lag8_dev_se=float(l10.dev_se.iloc[7])))
    blocks = pd.concat(blocks, ignore_index=True)
    lags = pd.concat(lags, ignore_index=True)
    summary = pd.DataFrame(summary)
    blocks.to_csv(args.out / "block_sums.csv", index=False)
    lags.to_csv(args.out / "lag_correlations.csv", index=False)
    summary.to_csv(args.out / "joint_tests.csv", index=False)

    for name in sets:
        print(f"\nSums of m consecutive cells, {name} (SD of scaled block deviation; HL predicts 1):")
        for r in blocks[blocks.dataset == name].itertuples():
            print(f"  m={r.m:5d} blocks={r.blocks:7d}  SD {r.sd:.4f} (1 +/- {r.tol:.3f}, nominal)"
                  f"  independent cells {r.sd_ind:.3f}  Cramer {r.sd_cramer:.3f}  {'pass' if r.passed else 'FAIL'}")
        print(f"Lag-j correlations of z, {name} (observed vs Hardy-Littlewood):")
        lg = lags[(lags.dataset == name) & (lags.lag <= 10)]
        for r in lg.itertuples():
            print(f"  j={r.lag:2d}  {r.observed:+.4f} vs {r.predicted:+.4f}  ({r.dev_se:+.2f} nominal SE)")
        print(f"  sum over j=1..10: {lg.observed.sum():+.4f} vs {lg.predicted.sum():+.4f}")
    print("\nJoint tests by data set")
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(summary.round(4).to_string(index=False))

    # lags 1-30, deviations pooled over the three data sets with inverse-variance weights
    rows = []
    for j in range(1, 31):
        part = lags[(lags.dataset != "all") & (lags.lag == j)]
        w = 1 / part.se ** 2
        dev = float(((part.observed - part.predicted) * w).sum() / w.sum())
        se = 1 / math.sqrt(w.sum())
        rows.append(dict(lag=j, pooled_dev=dev, pooled_se=se, pooled_z=dev / se,
                         **{f"dev_se_{s}": float(part[part.dataset == s].dev_se.iloc[0]) for s in ("A+B", "C", "D")}))
    scan = pd.DataFrame(rows)
    scan.to_csv(args.out / "lag_scan_pooled.csv", index=False)
    k = int(scan.pooled_z.abs().idxmax())
    print(f"\nLag scan 1-30 pooled over A+B, C and D: largest |z| {abs(scan.pooled_z[k]):.2f} at lag {int(scan.lag[k])}"
          f" (deviation {scan.pooled_dev[k]:+.5f}); central 95% range of the largest of 30 independent |Z|:"
          f" {null_max(30, 0.025):.2f} to {null_max(30, 0.975):.2f}")
    p_one = 2 * norm.sf(abs(scan.pooled_z[k]))
    print(f"  chance that the largest of 30 independent |Z| is at least {abs(scan.pooled_z[k]):.2f}: {1 - (1 - p_one) ** 30:.3f}")
    print("  lag 8 by data set (nominal SE):",
          ", ".join(f"{s} {scan.loc[7, 'dev_se_' + s]:+.2f}" for s in ("A+B", "C", "D")))
    part = lags[lags.dataset.isin(["C", "D"]) & (lags.lag == 8)]
    w = 1 / part.se ** 2
    dev = float(((part.observed - part.predicted) * w).sum() / w.sum())
    se = 1 / math.sqrt(w.sum())
    print(f"  lag 8, sweeps C and D pooled (read after the lag-8 miss in A+B): deviation {dev:+.5f},"
          f" {dev / se:+.2f} nominal SE, one-sided chance {norm.cdf(dev / se):.4f}")
    pm = 2 * norm.sf(2)
    print(f"  chance, if the formula is exact, of at least one of 9 lags beyond 2 SE: {1 - (1 - pm) ** 9:.3f};"
          f" of three or more of 10: {1 - sum(math.comb(10, i) * pm ** i * (1 - pm) ** (10 - i) for i in range(3)):.4f}")

    figure1(d, args.out / "brocard_cell_deviations.png")
    figure2(blocks[blocks.dataset == "all"], lags[lags.dataset == "all"], args.out / "brocard_joint_structure.png")
    print(f"\nwrote band_statistics.csv, heldout_single.csv, joint_tests.csv, block_sums.csv, lag_correlations.csv,"
          f" lag_scan_pooled.csv, brocard_cell_deviations.png and brocard_joint_structure.png in {args.out}")


if __name__ == "__main__":
    main()
