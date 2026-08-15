#!/usr/bin/env python3
import argparse
import os

import numpy as np

COLLISION_RATE_HZ = 2760 * 11245.6
HLT_BUDGET_HZ = 7.5e3

GRID = {
    "pt": (">", np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])),
    "normChi2": ("<", np.array([15.0, 10.0, 6.0, 4.0, 2.0])),
    "mass": None,  # handled as a window below
    "massLo": (">", np.array([1.5, 2.0, 2.5, 3.0])),
    "massHi": ("<", np.array([5.6, 5.0, 4.5, 4.0])),
    "tauNormChi2Max": ("<", np.array([10.0, 6.0, 4.0, 2.0])),
    "tauDz": ("<", np.array([0.5, 0.3, 0.15, 0.05])),
    "tauDeltaR": ("<", np.array([0.5, 0.35, 0.2, 0.1])),
    "pionPtMin": (">", np.array([0.5, 0.8, 1.2, 1.6, 2.0])),
    "tauPtMin": (">", np.array([2.0, 4.0, 7.0, 10.0])),
    "lxy": (">", np.array([0.0, 0.02, 0.05, 0.1, 0.15, 0.2])),
    "tauLxyMin": (">", np.array([0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.25])),
    "cosPoint": (">", np.array([-2.0, 0.9, 0.99, 0.999, 0.9999])),
    "tauVtxDxy": ("<", np.array([99.0, 0.2, 0.1, 0.05, 0.02])),
    "tauMassLo": (">", np.array([0.6, 0.8, 1.0])),
    "tauMassHi": ("<", np.array([1.85, 1.6, 1.4])),
}
GRID = {k: v for k, v in GRID.items() if v is not None}


class Sample:
    def __init__(self, path, n_events):
        data = np.load(path, allow_pickle=True)
        cols = list(data["cand_cols"])
        cands = data["cands"]
        if cands.size == 0:
            cands = np.zeros((0, len(cols)))
        self.n_events = n_events
        self.event = cands[:, cols.index("event")].astype(np.int64)
        self.v = {c: cands[:, cols.index(c)] for c in cols}
        both = np.stack([self.v["tau1Mass"], self.v["tau2Mass"]])
        self.v["tauMassLo"] = both.min(axis=0)
        self.v["tauMassHi"] = both.max(axis=0)
        self.v["massLo"] = self.v["mass"]
        self.v["massHi"] = self.v["mass"]
        self.true = self.v["nMatched"] >= 6

    def counts(self, cuts):
        mask = np.ones(len(self.event), dtype=bool)
        for key, value in cuts.items():
            direction, _ = GRID[key]
            col = self.v[key]
            mask &= (col >= value) if direction == ">" else (col <= value)
        n_any = len(np.unique(self.event[mask]))
        n_true = len(np.unique(self.event[mask & self.true]))
        return n_any, n_true


def evaluate(cuts, sig, mb):
    n_any, n_true = sig.counts(cuts)
    n_mb, _ = mb.counts(cuts)
    eff = n_any / sig.n_events
    eff_true = n_true / sig.n_events
    rate = n_mb / mb.n_events * COLLISION_RATE_HZ
    prescale = max(rate / HLT_BUDGET_HZ, 1.0)
    return {
        "eff": eff, "eff_true": eff_true, "rate": rate, "prescale": prescale,
        "yield": eff_true / prescale, "n_mb": n_mb, "n_true": n_true,
        "purity": eff_true / eff if eff > 0 else 0.0, "cuts": dict(cuts),
    }


def plot_yield_vs_rate(results, base, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    plt.style.use(hep.style.CMS)

    BLUE, ORANGE, RED, GREY = "#5790fc", "#f89c20", "#e42536", "#9c9ca1"

    rate = np.array([r["rate"] for r in results])
    rel = np.array([r["yield"] / base["yield"] for r in results])
    ok = rate > 0
    rate, rel = rate[ok], rel[ok]

    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    below = rate <= HLT_BUDGET_HZ
    ax.scatter(rate[below] / 1e3, rel[below], s=12, color=BLUE, alpha=0.55,
               label="fits the budget (prescale 1)")
    ax.scatter(rate[~below] / 1e3, rel[~below], s=12, color=GREY, alpha=0.35,
               label="needs a prescale")

    edges = np.logspace(np.log10(max(rate.min(), 1e2)), np.log10(rate.max()), 40)
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rate >= lo) & (rate < hi)
        if m.sum():
            cx.append(np.sqrt(lo * hi) / 1e3)
            cy.append(rel[m].max())
    ax.plot(cx, cy, "-", color=ORANGE, linewidth=2.5, label="best at that rate")

    best = rel.argmax()
    ax.plot(rate[best] / 1e3, rel[best], "*", color=RED, markersize=22,
            markeredgecolor="black", markeredgewidth=0.8, label="optimum", zorder=5)
    ax.axvline(HLT_BUDGET_HZ / 1e3, color=RED, linestyle=":", linewidth=2)
    ax.annotate("HLT budget 7.5 kHz", (HLT_BUDGET_HZ / 1e3, rel.max()),
                textcoords="offset points", xytext=(8, -14), fontsize=11, color=RED)

    ax.set_xscale("log")
    ax.set_xlabel("MinBias rate of the selection [kHz]")
    ax.set_ylabel("Recorded true Bs at a fixed budget\n(relative to baseline)",
                  fontsize=15)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=11)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"selection_yield_vs_rate.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote selection_yield_vs_rate.pdf/.png")
    print(f"    optimum at {rate[best] / 1e3:.1f} kHz, {rel[best]:.1f}x baseline")
    hi = rate > HLT_BUDGET_HZ
    if hi.sum():
        print(f"    best point that needs a prescale: {rel[hi].max():.1f}x "
              f"at {rate[hi][rel[hi].argmax()] / 1e3:.1f} kHz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntuples", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    parser.add_argument("--n-signal", type=int, default=206469)
    parser.add_argument("--n-minbias", type=int, default=190880)
    parser.add_argument("--trials", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260806)
    args = parser.parse_args()

    sig = Sample(os.path.join(args.ntuples, "cands_signal.npz"), args.n_signal)
    mb = Sample(os.path.join(args.ntuples, "cands_minbias.npz"), args.n_minbias)
    print(f"signal {len(sig.event)} candidates, minbias {len(mb.event)} candidates")

    keys = [k for k in GRID if k in sig.v and k in mb.v]
    baseline = {k: GRID[k][1][0] for k in keys}
    base = evaluate(baseline, sig, mb)
    print(f"baseline: eps(true)={base['eff_true']:.5f} rate={base['rate']/1e3:.1f} kHz "
          f"prescale={base['prescale']:.1f} yield=1.00x purity={base['purity']:.1%}")

    rng = np.random.default_rng(args.seed)
    results = [base]
    for _ in range(args.trials):
        cuts = {k: GRID[k][1][rng.integers(len(GRID[k][1]))] for k in keys}
        results.append(evaluate(cuts, sig, mb))

    best = max(results, key=lambda r: r["yield"])
    for _ in range(3):
        for k in keys:
            for value in GRID[k][1]:
                trial = dict(best["cuts"])
                trial[k] = value
                got = evaluate(trial, sig, mb)
                results.append(got)
                if got["yield"] > best["yield"]:
                    best = got

    ranked = sorted(results, key=lambda r: r["yield"], reverse=True)
    print(f"\n=== best by recorded true Bs at a {HLT_BUDGET_HZ/1e3:g} kHz budget ===")
    print(f"{'yield':>7s} {'eps(true)':>10s} {'purity':>8s} {'rate kHz':>9s} "
          f"{'prescale':>9s} {'N_mb':>6s}")
    for r in ranked[:5]:
        print(f"{r['yield']/base['yield']:6.1f}x {r['eff_true']:10.5f} "
              f"{r['purity']:7.1%} {r['rate']/1e3:9.1f} {r['prescale']:9.1f} {r['n_mb']:6d}")

    print("\nbest working point:")
    for k in sorted(best["cuts"]):
        if best["cuts"][k] != baseline[k]:
            print(f"  {k:16s} {GRID[k][0]} {best['cuts'][k]:g}   (nominal {baseline[k]:g})")

    unpres = [r for r in results if r["rate"] <= HLT_BUDGET_HZ and r["n_mb"] >= 5]
    if unpres:
        pure = max(unpres, key=lambda r: r["eff_true"])
        print(f"\nbest unprescaled point (rate <= budget, >=5 MinBias events):")
        print(f"  eps(true)={pure['eff_true']:.5f}  purity={pure['purity']:.1%}  "
              f"rate={pure['rate']/1e3:.2f} kHz  N_mb={pure['n_mb']}")
        for k in sorted(pure["cuts"]):
            if pure["cuts"][k] != baseline[k]:
                print(f"    {k:16s} {GRID[k][0]} {pure['cuts'][k]:g}")

    plot_yield_vs_rate(results, base, args.outdir)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "selection_scan.csv"), "w") as handle:
        handle.write("yield_rel,eff_accept,eff_true,purity,rate_Hz,prescale,n_minbias,"
                     + ",".join(keys) + "\n")
        for r in ranked[:200]:
            handle.write(f"{r['yield']/base['yield']:.3f},{r['eff']:.6f},"
                         f"{r['eff_true']:.6f},{r['purity']:.4f},{r['rate']:.1f},"
                         f"{r['prescale']:.2f},{r['n_mb']},"
                         + ",".join(f"{r['cuts'][k]:g}" for k in keys) + "\n")
    print(f"\n  wrote selection_scan.csv (top 200 of {len(results)} points)")


if __name__ == "__main__":
    main()
