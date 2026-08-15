#!/usr/bin/env python3
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402

plt.style.use(hep.style.CMS)

BLUE, ORANGE, RED, PURPLE, GREY, VIOLET = (
    "#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd",
)

TAU_CUTS = ["tauCharge", "tauDeltaR", "tauCone", "tauMass", "tauPt", "tauFitCap",
            "tauVertexInvalid", "tauVertexChi2", "tauFlightSig", "tauAccepted"]
BS_CUTS = ["bsCharge", "bsOverlap", "bsDeltaZ", "bsMass", "bsPt", "bsFitCap",
           "bsVertexInvalid", "bsVertexChi2", "bsAccepted"]
PRETTY = {
    "tauCharge": r"$|\Sigma q| \neq 1$",
    "tauDeltaR": r"$\Delta R$ > ceiling",
    "tauCone": r"outside $p_{T}$-dep. cone",
    "tauMass": "mass window", "tauPt": r"$p_{T}$ too low",
    "tauFitCap": "fit budget", "tauVertexInvalid": "vertex fit failed",
    "tauVertexChi2": r"vertex $\chi^{2}$", "tauFlightSig": "flight significance",
    "tauAccepted": "ACCEPTED",
    "bsCharge": "charge does not cancel", "bsOverlap": "taus share a track",
    "bsDeltaZ": r"$|\Delta z(\tau_{1},\tau_{2})|$", "bsMass": "mass window",
    "bsPt": r"$p_{T}$ too low", "bsFitCap": "fit budget",
    "bsVertexInvalid": "vertex fit failed", "bsVertexChi2": r"vertex $\chi^{2}$",
    "bsAccepted": "ACCEPTED",
}


def summarise(events, ecols, mask, cuts, total_key, label):
    tot = events[mask, ecols.index(f"cf_{total_key}")].sum()
    rows = []
    for cut in cuts:
        if f"cf_{cut}" not in ecols:
            continue
        n = events[mask, ecols.index(f"cf_{cut}")].sum()
        rows.append((cut, n, n / tot if tot else 0.0))
    print(f"\n--- {label}: {int(tot)} {total_key} in {int(mask.sum())} events ---")
    for cut, n, frac in rows:
        flag = "  <-- inactive" if n == 0 else ""
        print(f"   {PRETTY.get(cut, cut):28s} {int(n):10d}  {frac:7.2%}{flag}")
    return tot, rows


def bar_panel(ax, rows, total, title, colour):
    names = [PRETTY.get(c, c) for c, _, _ in rows]
    fracs = [f for _, _, f in rows]
    colours = [ORANGE if c.endswith("Accepted") else colour for c, _, _ in rows]
    y = np.arange(len(names))[::-1]
    ax.barh(y, fracs, color=colours, edgecolor="black", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("fraction of combinations")
    ax.set_xlim(0, max(max(fracs) * 1.35, 0.05))
    ax.grid(alpha=0.3, axis="x")
    for yi, (_, n, f) in zip(y, rows):
        text = "0  (inactive)" if n == 0 else f"{f:.1%}"
        ax.annotate(text, (f, yi), textcoords="offset points", xytext=(5, 0),
                    va="center", fontsize=10,
                    color=RED if n == 0 else "black")
    ax.set_title(f"{title}\n({int(total)} tried)", fontsize=13)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntuples", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--sample", default="sigcut")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    args = parser.parse_args()

    data = np.load(os.path.join(args.ntuples, f"cands_{args.sample}.npz"), allow_pickle=True)
    events, ecols = data["events"], list(data["event_cols"])
    if "cf_tauTriplets" not in ecols:
        raise SystemExit("no cutflow counters in this ntuple")

    ran = events[:, ecols.index("cf_tauTriplets")] >= 0
    print(f"producer ran in {int(ran.sum())} / {len(events)} events "
          f"({ran.mean():.1%}); the rest failed the L1 seed")

    tau_tot, tau_rows = summarise(events, ecols, ran, TAU_CUTS, "tauTriplets",
                                  "tau stage, all seeded events")
    bs_tot, bs_rows = summarise(events, ecols, ran, BS_CUTS, "bsPairs",
                                "Bs stage, all seeded events")

    ideal = ran & (events[:, ecols.index("clusterGenMatchBest")] >= 6)
    lost = ideal & (events[:, ecols.index("nBs")] == 0) & (events[:, ecols.index("nTaus")] >= 2)
    print(f"\n=== {int(lost.sum())} events where L1 clustered all 6 pions, "
          f">=2 taus were built, and no Bs came out ===")
    if lost.sum():
        summarise(events, ecols, lost, BS_CUTS, "bsPairs", "Bs stage, signal lost here")
        summarise(events, ecols, lost, TAU_CUTS, "tauTriplets", "tau stage in those events")

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2), layout="constrained")
    bar_panel(axes[0], tau_rows, tau_tot, r"$\tau$ stage: 3-track combinations", BLUE)
    bar_panel(axes[1], bs_rows, bs_tot, r"Bs stage: $\tau$ pairs", VIOLET)
    for ax in axes:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.suptitle("Which cut rejects the candidates (signal sample, seeded events)",
                 fontsize=17)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"hlt_candidate_cutflow.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("\n  wrote hlt_candidate_cutflow.pdf/.png")

    with open(os.path.join(args.outdir, "hlt_candidate_cutflow.csv"), "w") as handle:
        handle.write("stage,cut,count,fraction\n")
        for stage, rows in (("tau", tau_rows), ("bs", bs_rows)):
            for cut, n, frac in rows:
                handle.write(f"{stage},{cut},{int(n)},{frac:.6f}\n")
    print("  wrote hlt_candidate_cutflow.csv")


if __name__ == "__main__":
    main()
