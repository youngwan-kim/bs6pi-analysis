#!/usr/bin/env python3
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

plt.style.use(hep.style.CMS)

BLUE, ORANGE, RED, PURPLE, GREY, VIOLET = (
    "#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd",
)

COLLISION_RATE_HZ = 2760 * 11245.6
HLT_BUDGET_HZ = 7.5e3

NOMINAL = {
    "massLo": 1.5, "massHi": 5.6, "pt": 5.0, "normChi2": 15.0,
    "tauNormChi2Max": 10.0, "tauDz": 0.5, "tauDeltaR": 0.5,
    "pionPtMin": 0.5, "tauPtMin": 2.0, "lxy": 0.0, "tauLxyMin": 0.0,
    "tauMassLo": 0.6, "tauMassHi": 1.85,
    "cosPoint": -2.0, "tauVtxDxy": 99.0,
}

SCANS = [
    ("pt", "pt", ">", r"Bs $p_{T}$ [GeV]", np.arange(5.0, 45.1, 2.5)),
    ("normChi2", "normChi2", "<", r"Bs vertex $\chi^{2}/\mathrm{ndof}$", np.arange(15.0, 0.9, -1.0)),
    ("massLo", "mass", ">", r"Bs mass, lower edge [GeV]", np.arange(1.5, 4.51, 0.25)),
    ("massHi", "mass", "<", r"Bs mass, upper edge [GeV]", np.arange(5.6, 2.49, -0.25)),
    ("tauNormChi2Max", "tauNormChi2Max", "<", r"$\tau$ vertex $\chi^{2}/\mathrm{ndof}$ (max)", np.arange(10.0, 0.4, -0.75)),
    ("tauDz", "tauDz", "<", r"$|\Delta z(\tau_{1},\tau_{2})|$ [cm]", np.arange(0.5, 0.019, -0.04)),
    ("tauDeltaR", "tauDeltaR", "<", r"$\Delta R(\tau_{1},\tau_{2})$", np.arange(0.5, 0.029, -0.04)),
    ("pionPtMin", "pionPtMin", ">", r"min pion $p_{T}$ [GeV]", np.arange(0.5, 3.01, 0.2)),
    ("tauPtMin", "tauPtMin", ">", r"min $\tau$ $p_{T}$ [GeV]", np.arange(2.0, 20.1, 1.0)),
    ("lxy", "lxy", ">", r"Bs $L_{xy}$ [cm]", np.arange(0.0, 0.301, 0.02)),
    ("tauLxyMin", "tauLxyMin", ">", r"min $\tau$ $L_{xy}$ [cm]", np.arange(0.0, 0.301, 0.02)),
    ("tauMassLo", "tau1Mass", ">", r"$\tau$ mass, lower edge [GeV]", np.arange(0.6, 1.31, 0.05)),
    ("tauMassHi", "tau1Mass", "<", r"$\tau$ mass, upper edge [GeV]", np.arange(1.85, 1.09, -0.05)),
    ("cosPoint", "cosPoint", ">", r"$\cos\theta_{\mathrm{point}}$ (Bs)",
     np.array([-2.0, 0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999])),
    ("tauVtxDxy", "tauVtxDxy", "<", r"$|\Delta_{xy}(\tau_{1},\tau_{2})|$ [cm]",
     np.array([99.0, 1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01])),
]


def wilson(passed, total, z=1.0):
    if total == 0:
        return 0.0, 0.0, 0.0
    p = passed / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return p, max(centre - half, 0.0), min(centre + half, 1.0)


class Sample:
    def __init__(self, path, n_events):
        data = np.load(path, allow_pickle=True)
        self.cols = list(data["cand_cols"])
        self.cands = data["cands"]
        self.n_events = n_events
        if self.cands.size == 0:
            self.cands = np.zeros((0, len(self.cols)))

    def col(self, name):
        return self.cands[:, self.cols.index(name)]

    def base_mask(self, overrides=None):
        """Nominal selection with any number of cuts overridden."""
        cuts = dict(NOMINAL)
        cuts.update(overrides or {})
        mask = np.ones(len(self.cands), dtype=bool)
        mask &= self.col("mass") >= cuts["massLo"]
        mask &= self.col("mass") <= cuts["massHi"]
        mask &= self.col("pt") >= cuts["pt"]
        mask &= self.col("normChi2") <= cuts["normChi2"]
        mask &= self.col("tauNormChi2Max") <= cuts["tauNormChi2Max"]
        mask &= self.col("tauDz") <= cuts["tauDz"]
        mask &= self.col("tauDeltaR") <= cuts["tauDeltaR"]
        mask &= self.col("pionPtMin") >= cuts["pionPtMin"]
        mask &= self.col("tauPtMin") >= cuts["tauPtMin"]
        mask &= self.col("lxy") >= cuts["lxy"]
        mask &= self.col("tauLxyMin") >= cuts["tauLxyMin"]
        tau_masses = np.stack([self.col("tau1Mass"), self.col("tau2Mass")])
        mask &= tau_masses.min(axis=0) >= cuts["tauMassLo"]
        mask &= tau_masses.max(axis=0) <= cuts["tauMassHi"]
        if "cosPoint" in self.cols:
            mask &= self.col("cosPoint") >= cuts["cosPoint"]
            mask &= self.col("tauVtxDxy") <= cuts["tauVtxDxy"]
        return mask

    def n_events_passing(self, overrides=None, require_true=False):
        mask = self.base_mask(overrides)
        if require_true:
            mask &= self.col("nMatched") >= 6
        return len(np.unique(self.col("event")[mask]))


def scan_one(sig, mb, key, column, direction, grid):
    rows = []
    for value in grid:
        over = {key: float(value)}
        n_sig = sig.n_events_passing(over)
        n_true = sig.n_events_passing(over, require_true=True)
        n_mb = mb.n_events_passing(over)
        eff = n_sig / sig.n_events
        eff_true = n_true / sig.n_events
        rate = n_mb / mb.n_events * COLLISION_RATE_HZ
        rows.append((float(value), n_sig, eff, n_true, eff_true, n_mb, rate))
    return rows


def scan_legend_handles():
    return [
        plt.Line2D([], [], color=BLUE, marker="o", label=r"$\epsilon$(accept)"),
        plt.Line2D([], [], color=VIOLET, marker="s", linestyle="--", label=r"$\epsilon$(true Bs)"),
        plt.Line2D([], [], color=ORANGE, marker="^", label="MinBias rate"),
        plt.Line2D([], [], color=RED, linestyle=":", label="HLT budget (7.5 kHz)"),
        plt.Line2D([], [], color=GREY, linestyle="-.", label="nominal cut"),
    ]


def draw_scan_panel(ax, rows, key, label, standalone=False):
    """One cut scan. Shared by the summary grid and the standalone figure."""
    values = [r[0] for r in rows]
    effs = [r[2] for r in rows]
    effs_true = [r[4] for r in rows]
    rates = [r[6] for r in rows]

    marker = 6 if standalone else 4
    ax.plot(values, effs, "o-", color=BLUE, markersize=marker, label=r"$\epsilon$(accept)")
    ax.plot(values, effs_true, "s--", color=VIOLET, markersize=marker,
            label=r"$\epsilon$(true Bs)")
    ax.set_xlabel(label)
    ax.set_ylabel("Signal efficiency", color=BLUE)
    ax.set_yscale("log")
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.grid(alpha=0.3, which="both")

    twin = ax.twinx()
    twin.plot(values, rates, "^-", color=ORANGE, markersize=marker, label="MinBias rate")
    twin.axhline(HLT_BUDGET_HZ, color=RED, linestyle=":", linewidth=1.5)
    twin.set_ylabel("Rate [Hz]", color=ORANGE)
    twin.set_yscale("log")
    twin.tick_params(axis="y", labelcolor=ORANGE)
    twin.set_ylim(3e3, 1e6)

    ax.axvline(NOMINAL[key], color=GREY, linestyle="-.", linewidth=1.2)
    if standalone:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=11, loc=0)
    else:
        ax.set_title(f"{key}  (nominal {NOMINAL[key]:g})", fontsize=13)
    return twin


def plot_scan(sig, mb, outdir, panel_dir=None):
    ncols = 3
    nrows = int(np.ceil(len(SCANS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 4.8 * nrows),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()

    table = []
    all_rows = {}
    for ax, (key, column, direction, label, grid) in zip(axes, SCANS):
        rows = scan_one(sig, mb, key, column, direction, grid)
        all_rows[key] = (rows, label)
        table.extend([(key,) + r for r in rows])
        draw_scan_panel(ax, rows, key, label)

    for ax in axes[len(SCANS):]:
        ax.set_visible(False)

    fig.legend(handles=scan_legend_handles(), loc="outside lower center", ncol=5,
               frameon=False, fontsize=15)
    fig.suptitle("Single-cut scans around the baseline working point "
                 "(all other cuts at nominal)", fontsize=17)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"cut_scan.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "cut_scan.csv"), "w") as handle:
        handle.write("cut,value,n_signal,eff_accept,n_true,eff_true,n_minbias,rate_Hz\n")
        for row in table:
            handle.write("%s,%g,%d,%.6f,%d,%.6f,%d,%.1f\n" % row)
    print("  wrote cut_scan.pdf/.png + .csv")

    if panel_dir:
        for key, (rows, label) in all_rows.items():
            fig, ax = plt.subplots(figsize=(8.0, 5.6), layout="constrained")
            draw_scan_panel(ax, rows, key, label, standalone=True)
            fig.legend(handles=scan_legend_handles(), loc="outside lower center",
                       ncol=3, frameon=False, fontsize=12)
            fig.suptitle(f"{key}  (nominal {NOMINAL[key]:g})", fontsize=15)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(panel_dir, f"cut_scan_{key}.{ext}"),
                            bbox_inches="tight")
            plt.close(fig)
        print(f"  wrote {len(all_rows)} standalone scan panels to {panel_dir}")


def plot_roc(sig, mb, outdir):
    """Rate vs efficiency, one trajectory per cut. The useful cut is the one
    whose curve drops fastest in rate for the least motion in efficiency."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colours = itertools.cycle([BLUE, ORANGE, RED, PURPLE, VIOLET, "#717581", "#92dadd",
                               "#a96b59", "#3f90da", "#bd1f01", "#94a4a2"])

    for (key, column, direction, label, grid), colour in zip(SCANS, colours):
        rows = scan_one(sig, mb, key, column, direction, grid)
        effs = [r[2] for r in rows]
        rates = [r[6] for r in rows]
        ax.plot(effs, rates, "-", color=colour, linewidth=1.8, label=key)
        ax.plot(effs[0], rates[0], "o", color=colour, markersize=7)

    ax.axhline(HLT_BUDGET_HZ, color=RED, linestyle=":", linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.annotate("HLT budget, all paths (7.5 kHz)", (ax.get_xlim()[0], HLT_BUDGET_HZ),
                textcoords="offset points", xytext=(8, 8), fontsize=11, color=RED)
    ax.set_xlabel(r"Signal efficiency $\epsilon$(accept)")
    ax.set_ylabel("MinBias rate [Hz]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.02, 0.5),
              title="scanned cut\n(dot = nominal)", title_fontsize=11, frameon=False)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"cut_scan_roc.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote cut_scan_roc.pdf/.png")


def plot_yield_at_budget(sig, mb, outdir):
    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    colours = itertools.cycle([BLUE, ORANGE, RED, PURPLE, VIOLET, "#717581", "#92dadd",
                               "#a96b59", "#3f90da", "#bd1f01", "#94a4a2"])

    summary = []
    for (key, column, direction, label, grid), colour in zip(SCANS, colours):
        rows = scan_one(sig, mb, key, column, direction, grid)
        values = np.array([r[0] for r in rows])
        eff_true = np.array([r[4] for r in rows])
        rates = np.array([r[6] for r in rows])
        prescale = np.maximum(rates / HLT_BUDGET_HZ, 1.0)
        yields = eff_true / prescale
        if yields[0] <= 0:
            continue
        rel = yields / yields[0]
        ax.plot(np.arange(len(rel)), rel, "-o", color=colour, markersize=4,
                linewidth=1.8, label=key)
        best = int(np.argmax(rel))
        summary.append((rel[best], key, values[best], rates[best], prescale[best]))

    ax.axhline(1.0, color=GREY, linestyle="-.", linewidth=1.5)
    ax.annotate("baseline working point", (0, 1.0), textcoords="offset points",
                xytext=(8, 8), fontsize=11, color=GREY)
    ax.set_yscale("log")
    ax.set_xlabel("scan step (loose $\\rightarrow$ tight)")
    ax.set_ylabel("Recorded signal at fixed HLT budget\n(relative to baseline)",
                  fontsize=15)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.02, 0.5),
              title="scanned cut", title_fontsize=11, frameon=False)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"cut_scan_yield.{ext}"), bbox_inches="tight")
    plt.close(fig)

    print("\n=== best recorded signal at a fixed 7.5 kHz budget ===")
    print(f"{'cut':16s} {'at value':>10s} {'rate':>10s} {'prescale':>9s} {'gain':>7s}")
    for rel, key, value, rate, ps in sorted(summary, reverse=True):
        print(f"{key:16s} {value:10.3g} {rate/1e3:7.1f} kHz {ps:9.1f} {rel:6.1f}x")
    print("  wrote cut_scan_yield.pdf/.png")


def combined_working_points(sig, mb, outdir):
    points = {
        "baseline": {},
        "tight vertex": {"normChi2": 5.0, "tauNormChi2Max": 3.0},
        "tight vertex + dz": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1},
        "+ collimated": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1,
                         "tauDeltaR": 0.2},
        "+ pion pT": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1,
                      "tauDeltaR": 0.2, "pionPtMin": 1.0},
        "+ Bs pT 20": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1,
                       "tauDeltaR": 0.2, "pionPtMin": 1.0, "pt": 20.0},
        "+ mass < 4.5": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1,
                         "tauDeltaR": 0.2, "pionPtMin": 1.0, "pt": 20.0,
                         "massHi": 4.5},
        "+ Lxy > 0.02": {"normChi2": 5.0, "tauNormChi2Max": 3.0, "tauDz": 0.1,
                         "tauDeltaR": 0.2, "pionPtMin": 1.0, "pt": 20.0,
                         "massHi": 4.5, "lxy": 0.02},
        "displaced": {"tauLxyMin": 0.16},
        "displaced + pointing": {"tauLxyMin": 0.16, "cosPoint": 0.999},
        "displaced + pointing\n+ Bs pT 20": {"tauLxyMin": 0.16, "cosPoint": 0.999,
                                             "pt": 20.0},
        "optimised\n(unprescaled)": {"lxy": 0.1, "massLo": 2.5, "pt": 20.0,
                                     "tauDz": 0.15, "tauLxyMin": 0.08,
                                     "tauNormChi2Max": 4.0, "tauPtMin": 4.0},
    }

    rows = []
    for name, over in points.items():
        n_sig = sig.n_events_passing(over)
        n_true = sig.n_events_passing(over, require_true=True)
        n_mb = mb.n_events_passing(over)
        eff, elo, ehi = wilson(n_sig, sig.n_events)
        eff_true, _, _ = wilson(n_true, sig.n_events)
        frac, flo, fhi = wilson(n_mb, mb.n_events)
        rate = frac * COLLISION_RATE_HZ
        rows.append((name, n_sig, eff, elo, ehi, n_true, eff_true, n_mb, rate,
                     flo * COLLISION_RATE_HZ, fhi * COLLISION_RATE_HZ))

    quantum = COLLISION_RATE_HZ / mb.n_events
    print("\n=== combined working points ===")
    print(f"1 MinBias event = {quantum / 1e3:.2f} kHz; the 7.5 kHz budget is "
          f"{HLT_BUDGET_HZ / quantum:.1f} events in this sample")
    print(f"{'point':22s} {'eps(acc)':>10s} {'eps(true)':>10s} {'rate':>12s} "
          f"{'x budget':>9s} {'N_mb':>6s}")
    for name, n_sig, eff, _, _, n_true, eff_true, n_mb, rate, _, _ in rows:
        print(f"{name:22s} {eff:10.5f} {eff_true:10.5f} {rate/1e3:9.1f} kHz "
              f"{rate/HLT_BUDGET_HZ:8.1f}x {n_mb:6d}")

    names = [r[0] for r in rows]
    effs = np.array([r[2] for r in rows])
    effs_true = np.array([r[6] for r in rows])
    rates = np.array([r[8] for r in rows])
    rlo = np.array([r[9] for r in rows])
    rhi = np.array([r[10] for r in rows])

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08})
    x = np.arange(len(names))

    ax.plot(x, effs, "o-", color=BLUE, markersize=8, linewidth=2, label=r"$\epsilon$(accept)")
    ax.plot(x, effs_true, "s--", color=VIOLET, markersize=8, linewidth=2,
            label=r"$\epsilon$(true Bs, 6/6 gen-matched)")
    ax.set_ylabel("Signal efficiency")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=12)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    axr.errorbar(x, rates, yerr=[rates - rlo, rhi - rates], fmt="^-", color=ORANGE,
                 markersize=8, linewidth=2, capsize=4, label="MinBias rate")
    axr.axhline(HLT_BUDGET_HZ, color=RED, linestyle=":", linewidth=2)
    axr.annotate("HLT budget, all paths (7.5 kHz)", (0, HLT_BUDGET_HZ),
                 textcoords="offset points", xytext=(6, 6), fontsize=11, color=RED)
    for xi, r in zip(x, rates):
        axr.annotate(f"{r / HLT_BUDGET_HZ:.0f}x", (xi, r), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=10, color=ORANGE)
    quantum = COLLISION_RATE_HZ / mb.n_events
    axr.axhline(quantum, color=GREY, linestyle="--", linewidth=1.5)
    axr.annotate(f"1 MinBias event = {quantum / 1e3:.1f} kHz "
                 f"(budget = {HLT_BUDGET_HZ / quantum:.1f} events)",
                 (0, quantum), textcoords="offset points", xytext=(6, 6),
                 fontsize=10, color=GREY)

    axr.set_ylabel("MinBias rate [Hz]")
    axr.set_yscale("log")
    axr.set_ylim(2e3, 8e5)
    axr.grid(alpha=0.3, which="both")
    axr.set_xticks(x)
    axr.set_xticklabels(names, rotation=25, ha="right", fontsize=11)
    axr.legend(loc="upper right", fontsize=12)

    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"cut_scan_working_points.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "cut_scan_working_points.csv"), "w") as handle:
        handle.write("point,n_signal,eff_accept,eff_lo,eff_hi,n_true,eff_true,"
                     "n_minbias,rate_Hz,rate_lo,rate_hi\n")
        for row in rows:
            row = (row[0].replace("\n", " "),) + tuple(row[1:])
            handle.write("%s,%d,%.6f,%.6f,%.6f,%d,%.6f,%d,%.1f,%.1f,%.1f\n" % row)
    print("  wrote cut_scan_working_points.pdf/.png + .csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntuples", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    parser.add_argument("--n-signal", type=int, default=206469)
    parser.add_argument("--n-minbias", type=int, default=190880)
    parser.add_argument("--panel-subdir", default="panels",
                        help="subdirectory for the standalone one-per-panel "
                             "versions of the multi-panel figures ('' to skip)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    panel_dir = os.path.join(args.outdir, args.panel_subdir) if args.panel_subdir else None
    if panel_dir:
        os.makedirs(panel_dir, exist_ok=True)
    sig = Sample(os.path.join(args.ntuples, "cands_signal.npz"), args.n_signal)
    mb = Sample(os.path.join(args.ntuples, "cands_minbias.npz"), args.n_minbias)
    print(f"signal: {len(sig.cands)} candidates in {args.n_signal} events")
    print(f"minbias: {len(mb.cands)} candidates in {args.n_minbias} events")

    global SCANS
    missing = sorted({s[1] for s in SCANS} - set(sig.cols))
    if missing:
        print(f"  note: no column for {missing}; skipping those scans")
    SCANS = [s for s in SCANS if s[1] in sig.cols]

    plot_scan(sig, mb, args.outdir, panel_dir)
    plot_roc(sig, mb, args.outdir)
    plot_yield_at_budget(sig, mb, args.outdir)
    combined_working_points(sig, mb, args.outdir)


if __name__ == "__main__":
    main()
