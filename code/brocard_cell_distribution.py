#!/usr/bin/env python3
"""Prime counts in Brocard cells (p_k^2, p_{k+1}^2): variance and correlations.

Regenerates the tables, figures and statistics of the note
"Prime Counts Between Consecutive Prime Squares: Variance and Correlations":
Table 1 (band_statistics.csv), Table 2 (block_sum_statistics.csv,
lag_correlations.csv), Figure 1 (brocard_cell_deviations.png) and
Figure 2 (brocard_joint_structure.png), plus the held-out, gap and twin-cell
statistics printed to the console. The direct sieve recounts and the check
that the rows are exactly the consecutive prime pairs are in the analysis
record, not here.

Inputs are the two sweep files, with columns p1,p2,Gap,Initial,Removed,Survivors,Ratio.
The first row of sweep B repeats the last row of sweep A and is dropped.

Usage:
    python brocard_cell_distribution.py [--sweep-a FILE] [--sweep-b FILE] [--out DIR]

By default the sweep files are read from ../data (or from this script's folder)
and the outputs are written to ../output. Standard errors printed for
correlations (1/sqrt(n)) and standard deviations (1/sqrt(2n)) are nominal:
they assume independent observations.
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
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter, NullLocator
from scipy.special import expi
from scipy.stats import norm, skew, kurtosis

HERE = Path(__file__).resolve().parent
B_MS = 1 - np.euler_gamma - math.log(2 * math.pi)   # Montgomery-Soundararajan constant B
P_STAR = 2_000_029                                  # first lower root of sweep B
CUTOFF = 1_000                                      # analysis uses cells with p1 >= CUTOFF


def load(path_a, path_b):
    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)
    if a.iloc[-1][["p1", "p2", "Survivors"]].tolist() == b.iloc[0][["p1", "p2", "Survivors"]].tolist():
        b = b.iloc[1:]
    a = a.assign(sweep="A")
    b = b.assign(sweep="B")
    d = pd.concat([a, b], ignore_index=True)
    p1 = d.p1.to_numpy(np.int64)
    p2 = d.p2.to_numpy(np.int64)
    assert (p2[:-1] == p1[1:]).all(), "cells are not consecutive"
    assert (d.Initial == p2 * p2 - p1 * p1 - 1).all(), "Initial != p2^2 - p1^2 - 1"
    assert (d.Survivors + d.Removed == d.Initial).all(), "Survivors + Removed != Initial"
    x1, x2 = p1.astype(float) ** 2, p2.astype(float) ** 2
    with np.errstate(invalid="ignore"):
        d["E"] = expi(np.log(x2)) - expi(np.log(x1))               # li(p2^2) - li(p1^2)
        d["kappa"] = (np.log(x1 / (x2 - x1)) + B_MS) / np.log(x1)   # Hardy-Littlewood variance factor
        d["kappa_cramer"] = 1 - 1 / np.log(x1)                      # Cramer variance factor
        d["r"] = d.Survivors / d.E - 1
        d["zP"] = (d.Survivors - d.E) / np.sqrt(d.E)
        d["z"] = d.zP / np.sqrt(d.kappa)
    print(f"cells: {len(d)} (A {int((d.sweep == 'A').sum())}, B {int((d.sweep == 'B').sum())}); "
          f"largest p2 {int(p2[-1])}")
    return d[d.p1 >= CUTOFF].reset_index(drop=True)


def band_table(d):
    bands = [("A", 1e3, 1e4), ("A", 1e4, 1e5), ("A", 1e5, 1e6), ("A", 1e6, P_STAR), ("B", P_STAR, 4_000_038)]
    rows = []
    for sweep, lo, hi in bands:
        g = d[(d.p1 >= lo) & (d.p1 < hi)]
        n = len(g)
        rows.append(dict(
            sweep=sweep, p1_from=int(lo), p1_to=int(hi), cells=n, median_E=g.E.median(),
            sd_r_obs=g.r.std(), sd_r_pred=math.sqrt((g.kappa / g.E).mean()),
            sd_zP_obs=g.zP.std(), sd_zP_pred_MS=math.sqrt(g.kappa.mean()),
            sd_zP_pred_Cramer=math.sqrt(g.kappa_cramer.mean()),
            mean_z=g.z.mean(), sd_z=g.z.std(), min_z=g.z.min(), max_z=g.z.max(),
            n_gt3=int((g.z.abs() > 3).sum()), exp_gt3=2 * n * norm.sf(3),
            n_gt4=int((g.z.abs() > 4).sum()), exp_gt4=2 * n * norm.sf(4)))
    return pd.DataFrame(rows)


def null_max_range(n, lo=0.025, hi=0.975):
    """Central range of max |Z| over n independent standard normals."""
    q = lambda p: float(norm.isf((1 - p ** (1 / n)) / 2))
    return q(lo), q(hi)


def report(d):
    b = d[d.sweep == "B"]
    n = len(b)
    lo, hi = null_max_range(n)
    tw = b[b.Gap == 2]
    print("\nHeld-out test on sweep B (predictions fixed before sweep B was analyzed)")
    print(f"  P1 mean z {b.z.mean():+.4f}   (|mean| < 0.01)")
    print(f"  P2 sd z {b.z.std():.4f}   (0.99 to 1.01)")
    e3, e4 = 2 * n * norm.sf(3), 2 * n * norm.sf(4)
    print(f"  P3 |z|>3: {int((b.z.abs() > 3).sum())} ({e3:.1f} +/- {2 * math.sqrt(e3):.1f});"
          f" |z|>4: {int((b.z.abs() > 4).sum())} ({e4:.1f} +/- {2 * math.sqrt(e4):.1f})")
    print(f"  P4 max|z| {b.z.abs().max():.2f}   ({lo:.2f} to {hi:.2f})")
    print(f"  P5 twin cells n={len(tw)}: r from {100 * tw.r.min():+.3f}% to {100 * tw.r.max():+.3f}%"
          f" (within +/-0.5%); fewest primes {int(tw.Survivors.min())}")

    print("\nAll cells with p1 >= 1000")
    n = len(d)
    print(f"  n {n}, mean z {d.z.mean():+.4f}, sd z {d.z.std():.4f}, |z|>3 {int((d.z.abs() > 3).sum())}"
          f" ({2 * n * norm.sf(3):.1f}), |z|>4 {int((d.z.abs() > 4).sum())} ({2 * n * norm.sf(4):.1f})")
    print(f"  smallest expected count {d.E.min():.1f} (p1={int(d.loc[d.E.idxmin(), 'p1'])})")
    gp = d.Gap / d.p1
    i = gp.idxmax()
    print(f"  largest gap ratio g/p1 {gp.max():.5f} (p1={int(d.p1[i])}, g={int(d.Gap[i])}), so every gap is at most"
          f" p1/{math.floor(1 / gp.max())}; smallest kappa {d.kappa.min():.4f}")
    for lab, g in (("all", d), ("A", d[d.sweep == "A"]), ("B", d[d.sweep == "B"])):
        m = g.z.abs().max()
        pct = (1 - 2 * norm.sf(m)) ** len(g)
        print(f"  {lab}: max|z| {m:.3f} at the {100 * pct:.1f}th percentile of the null maximum;"
              f" skewness {skew(g.z):+.4f}, excess kurtosis {kurtosis(g.z):+.4f}")

    t = d[d.Gap == 2]
    w = t.r.idxmin()
    print(f"\nTwin-root cells: n {len(t)}, sd z {t.z.std():.4f}, max|z| {t.z.abs().max():.2f};"
          f" worst deficit {100 * d.r[w]:.2f}% at p1={int(d.p1[w])} ({int(d.Survivors[w])} vs {d.E[w]:.1f});"
          f" max |r| above 1e6 {100 * t[t.p1 >= 1e6].r.abs().max():.3f}%")

    print("\nBy gap (sd of z):")
    for lab, m in (("2", d.Gap == 2), ("4", d.Gap == 4), ("6", d.Gap == 6), ("8-12", d.Gap.between(8, 12)),
                   ("14-30", d.Gap.between(14, 30)), (">=32", d.Gap >= 32)):
        print(f"  g={lab:6s} n={int(m.sum()):6d}  sd z {d.z[m].std():.4f}")

    # lag-one correlation of adjacent cells against the Hardy-Littlewood covariance
    p1 = d.p1.to_numpy(float)
    p2 = d.p2.to_numpy(float)
    H = p2 ** 2 - p1 ** 2
    H1, H2 = H[:-1], H[1:]
    x = p2[:-1] ** 2
    L = np.log(x)
    cov = -(H1 * np.log((H1 + H2) / H1) + H2 * np.log((H1 + H2) / H2)) / (2 * L ** 2)
    v1 = H1 * (np.log(x / H1) + B_MS) / L ** 2
    v2 = H2 * (np.log(x / H2) + B_MS) / L ** 2
    rho = cov / np.sqrt(v1 * v2)
    z = d.z.to_numpy()
    sw = d.sweep.to_numpy()
    adj = d.p2.to_numpy()[:-1] == d.p1.to_numpy()[1:]
    print("\nLag-one correlation of z (observed vs predicted):")
    for lab, m in (("all", adj), ("A", adj & (sw[:-1] == "A") & (sw[1:] == "A")),
                   ("B", adj & (sw[:-1] == "B") & (sw[1:] == "B"))):
        print(f"  {lab}: {np.corrcoef(z[:-1][m], z[1:][m])[0, 1]:+.4f} vs {rho[m].mean():+.4f}"
              f" (null sd {1 / math.sqrt(m.sum()):.4f})")


def joint_stats(d):
    """Spread of sums of m consecutive cells (Q1) and lag-j correlations of z (Q2)."""
    p1 = d.p1.to_numpy(float)
    p2 = d.p2.to_numpy(float)
    x1 = p1 ** 2
    H = p2 ** 2 - x1
    E = d.E.to_numpy()
    kap = d.kappa.to_numpy()
    S = d.Survivors.to_numpy(float)
    z = d.z.to_numpy()
    rows = []
    for m in [2 ** i for i in range(10)]:
        nb = len(d) // m
        idx = np.arange(nb * m).reshape(nb, m)
        xb, Hb = x1[idx[:, 0]], H[idx].sum(1)
        keep = Hb <= 0.02 * xb                       # blocks short relative to x
        idx, xb, Hb = idx[keep], xb[keep], Hb[keep]
        Eb, Tb = E[idx].sum(1), S[idx].sum(1)
        kb = (np.log(xb / Hb) + B_MS) / np.log(xb)  # Hardy-Littlewood factor for the whole block
        Z = (Tb - Eb) / np.sqrt(kb * Eb)
        sd_ind = math.sqrt(np.mean((kap[idx] * E[idx]).sum(1) / (kb * Eb)))
        sd_cr = math.sqrt(np.mean((1 - 1 / np.log(xb)) / kb))
        n = Z.size
        se = 1 / math.sqrt(2 * n)
        sd = Z.std(ddof=1)
        rows.append(dict(m=m, blocks=n, sd=sd, se=se, sd_ind=sd_ind, sd_cramer=sd_cr,
                         passed=abs(sd - 1) <= 2 * se + 0.03))
    blk = pd.DataFrame(rows)

    F = lambda h: np.where(h > 0, h * np.log(np.maximum(h, 1.0)), 0.0)
    cumH = np.concatenate([[0.0], np.cumsum(H)])
    lrows = []
    for j in range(1, 11):
        k = np.arange(len(d) - j)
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
        lrows.append(dict(lag=j, observed=obs, predicted=pred, se=se, passed=abs(obs - pred) <= 2 * se))
    lag = pd.DataFrame(lrows)

    print("\nSums of m consecutive cells (SD of scaled block deviation; HL predicts 1):")
    for r in blk.itertuples():
        print(f"  m={r.m:3d} blocks={r.blocks:6d}  SD {r.sd:.4f} (tolerance +/-{2 * r.se + 0.03:.4f}, nominal)"
              f"  independent cells {r.sd_ind:.3f}  Cramer {r.sd_cramer:.3f}  {'pass' if r.passed else 'FAIL'}")
    print("Lag-j correlations of z (observed vs Hardy-Littlewood):")
    for r in lag.itertuples():
        print(f"  j={r.lag:2d}  {r.observed:+.4f} vs {r.predicted:+.4f}"
              f"  ({(r.observed - r.predicted) / r.se:+.2f} nominal SE)  {'pass' if r.passed else 'FAIL'}")
    print(f"  sum over j=1..10: {lag.observed.sum():+.4f} vs {lag.predicted.sum():+.4f}")
    return blk, lag


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def figure2(blk, lag, path):
    from matplotlib.ticker import FixedLocator, FixedFormatter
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
    ax.set_xlim(0.75, 700)
    ax.set_ylim(0.7, 3.0)
    ax.xaxis.set_major_locator(FixedLocator([1, 8, 64, 512]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1", "8", "64", "512"]))
    ax.xaxis.set_minor_locator(FixedLocator([2, 4, 16, 32, 128, 256]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(1.0, 2.25, "Cramér model (dotted)", fontsize=7, color=cg, va="bottom")
    ax.text(2.0, 1.36, "independent\ncells (dashed)", fontsize=7, color=cg, va="center")
    ax.text(1.0, 0.91, "Hardy–Littlewood (solid)", fontsize=7, color=ck, va="top")
    ax.set_xlabel("Cells per block $m$")
    ax.set_ylabel("SD of scaled block deviation")
    ax.set_title("Block sums keep the\npredicted spread")
    letter(ax, "a")
    ax = axs[1]
    j = lag.lag.to_numpy()
    ax.axhline(0, color=cg, lw=0.9, ls=":", zorder=1)
    ax.plot(j, lag.predicted, "-", color=ck, lw=1.0, zorder=1)
    ax.errorbar(j, lag.observed, yerr=2 * lag.se, fmt="o", ms=3.2, color=ck, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(-0.078, 0.008)
    ax.xaxis.set_major_locator(FixedLocator(range(1, 11)))
    ax.text(10.4, 0.0025, "Cramér model", fontsize=7, color=cg, ha="right", va="bottom")
    ax.text(2.4, -0.047, "Hardy–Littlewood\n(line)", fontsize=7, color=ck, va="center")
    ax.set_xlabel("Lag $j$ (cells)")
    ax.set_ylabel("Correlation of $z_k$ and $z_{k+j}$")
    ax.set_title("Correlations decay\nas predicted")
    letter(ax, "b")
    fig.savefig(path)
    plt.close(fig)


def figure(d, path):
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
    ca, ca_txt, cb, ck = "#a3a3a3", "#6f6f6f", "#1f5fa8", "#222222"
    is_a = (d.sweep == "A").to_numpy()
    is_b = ~is_a
    fig, axs = plt.subplots(1, 3, figsize=(7.37, 2.85),
                            gridspec_kw=dict(width_ratios=[1.2, 1.0, 1.0], wspace=0.55))

    def letter(ax, s):
        ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    ax = axs[0]
    ax.scatter(d.p1[is_a], d.z[is_a], s=0.25, c=ca, alpha=0.25, lw=0, rasterized=True)
    ax.scatter(d.p1[is_b], d.z[is_b], s=0.25, c=cb, alpha=0.25, lw=0, rasterized=True)
    for y in (-3, 3):
        ax.axhline(y, color=ck, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(8e2, 5e6)
    ax.set_ylim(-5.8, 6.2)
    ax.xaxis.set_major_locator(LogLocator(10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.text(1.1e3, 5.3, "sweep A", color=ca_txt, fontsize=7, va="center")
    ax.text(4.6e6, -5.15, "sweep B (held out)", color=cb, fontsize=7, va="center", ha="right")
    ax.text(1.1e3, -3.6, "$z=\\pm 3$", color=ck, fontsize=7, va="center")
    ax.set_xlabel("Lower prime root $p_k$")
    ax.set_ylabel("Scaled deviation $z$")
    ax.set_title("Scaled deviations\nin both sweeps")
    letter(ax, "a")

    ax = axs[1]
    edges = np.logspace(3, math.log10(4.0001e6), 25)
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
        in_b.append((g.sweep == "B").mean() > 0.5)
    cen, sd_obs, se, in_b = map(np.array, (cen, sd_obs, se, in_b))
    print(f"\nFigure 1b: {len(cen)} bins, {min(counts)} to {max(counts)} cells per bin")
    ax.plot(cen, pred_cr, color=ck, lw=0.9, ls="--", zorder=1)
    ax.plot(cen, pred_ms, color=ck, lw=1.0, zorder=1)
    for m, col in ((~in_b, ca), (in_b, cb)):
        ax.errorbar(cen[m], sd_obs[m], yerr=2 * se[m], fmt="o", ms=3.0, color=col, mec=col,
                    elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(8e2, 5e6)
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
    t = np.linspace(0, 4.6, 200)
    ax.plot(t, 2 * norm.sf(t), color=ck, lw=1.0, zorder=1)
    tt = np.arange(0, 4.51, 0.25)
    for m, col, kw in ((is_a, ca, dict(ms=4.6, mfc="none", mew=0.9)), (is_b, cb, dict(ms=2.6))):
        zz = np.abs(d.z[m].to_numpy())
        frac = np.array([(zz > v).mean() for v in tt])
        ok = frac > 0
        ax.plot(tt[ok], frac[ok], "o", color=col, mec=col, zorder=3, **kw)
    ax.set_yscale("log")
    ax.set_xlim(-0.15, 4.75)
    ax.set_ylim(3e-6, 2)
    ax.yaxis.set_major_locator(LogLocator(10, numticks=7))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(2.95, 1.5e-2, "Gaussian", fontsize=7, color=ck)
    ax.text(2.0, 0.35, f"A: {round(int(is_a.sum()) / 1000)}k cells", fontsize=7, color=ca_txt)
    ax.text(2.0, 0.09, f"B: {round(int(is_b.sum()) / 1000)}k cells", fontsize=7, color=cb)
    ax.set_xlabel("Threshold $t$")
    ax.set_ylabel("Fraction with $|z|>t$")
    ax.set_title("Tails match\na Gaussian")
    letter(ax, "c")

    fig.savefig(path)
    plt.close(fig)


def main():
    def default_input(name):
        local = HERE / name
        return local if local.exists() else HERE.parent / "data" / name

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep-a", type=Path, default=default_input("4x10e12_sweep_ratio.csv"))
    ap.add_argument("--sweep-b", type=Path, default=default_input("1.6x10e13_sweep_ratio.csv"))
    ap.add_argument("--out", type=Path, default=HERE.parent / "output")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load(args.sweep_a, args.sweep_b)
    table = band_table(d)
    table.to_csv(args.out / "band_statistics.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))
    report(d)
    figure(d, args.out / "brocard_cell_deviations.png")
    blk, lag = joint_stats(d)
    blk.to_csv(args.out / "block_sum_statistics.csv", index=False)
    lag.to_csv(args.out / "lag_correlations.csv", index=False)
    figure2(blk, lag, args.out / "brocard_joint_structure.png")
    print(f"\nwrote band_statistics.csv, block_sum_statistics.csv, lag_correlations.csv,"
          f" brocard_cell_deviations.png and brocard_joint_structure.png in {args.out}")


if __name__ == "__main__":
    main()
