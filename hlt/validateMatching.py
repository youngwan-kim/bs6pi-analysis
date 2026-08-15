#!/usr/bin/env python3
import argparse
import collections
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

WPS = [("", "dR<0.03, 50% pT  (nominal)"), ("05", "dR<0.05, 50% pT"),
       ("10", "dR<0.10, 50% pT"), ("Loose", "dR<0.10, no pT cut")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntuples", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--sample", default="sigsel")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    parser.add_argument("--n-signal", type=int, default=206469)
    args = parser.parse_args()

    data = np.load(os.path.join(args.ntuples, f"cands_{args.sample}.npz"), allow_pickle=True)
    cands, ccols = data["cands"], list(data["cand_cols"])
    gen, gcols = data["gen"], list(data["gen_cols"])
    events, ecols = data["events"], list(data["event_cols"])

    ev_id = events[:, ecols.index("event")].astype(int)
    row_of = {e: i for i, e in enumerate(ev_id)}
    rows = np.array([row_of[e] for e in gen[:, gcols.index("event")].astype(int)])
    seeded = (events[:, ecols.index("nSeedClusters")] > 0)[rows]
    accepted = (events[:, ecols.index("nBs")] > 0)[rows]
    fiducial = gen[:, gcols.index("genPionPtMin")] > 0.5

    print("=" * 72)
    print(" eps(true) dependence on the matching working point?")
    print("=" * 72)
    print(f"{'working point':30s} {'true Bs':>9s} {'eps(true)':>11s} {'rel':>7s}")
    base = None
    for sfx, label in WPS:
        col = f"nMatched{sfx}"
        if col not in ccols:
            continue
        true_events = set(cands[cands[:, ccols.index(col)] >= 6,
                                ccols.index("event")].astype(int))
        eff = len(true_events) / args.n_signal
        base = base or eff
        print(f"{label:30s} {len(true_events):9d} {eff:11.5f} {eff/base:6.2f}x")

    print()
    print("=" * 72)
    print("generated pions in the selected track collection at all?")
    print("=" * 72)
    sel = fiducial & seeded
    print(f"denominator: {int(sel.sum())} generated Bs, fiducial and seeded\n")
    for sfx, label in WPS:
        col = f"nGenPionsFound{sfx}"
        if col not in gcols:
            continue
        found = gen[sel, gcols.index(col)]
        dist = collections.Counter(found.astype(int))
        line = "  ".join(f"{k}:{dist.get(k, 0) / len(found):5.1%}" for k in range(7))
        print(f"{label:30s} mean {found.mean():.2f}   {line}")

    print()
    print("=" * 72)
    print("all six pions present vs the candidate being right")
    print("=" * 72)
    all_found = gen[:, gcols.index("nGenPionsFound")] >= 6
    true_events = set(cands[cands[:, ccols.index("nMatched")] >= 6,
                            ccols.index("event")].astype(int))
    is_true = np.array([e in true_events for e in gen[:, gcols.index("event")].astype(int)])

    n_sel = int(sel.sum())
    n_found = int((sel & all_found).sum())
    n_true = int((sel & is_true).sum())
    n_true_given_found = int((sel & all_found & is_true).sum())
    print(f"  fiducial + seeded                       {n_sel:7d}")
    print(f"  all 6 pions in the selected collection  {n_found:7d}  {n_found/n_sel:7.1%}")
    print(f"  a candidate matches all 6               {n_true:7d}  {n_true/n_sel:7.1%}")
    print(f"  ... given all 6 were available          {n_true_given_found:7d}  "
          f"{n_true_given_found/max(n_found,1):7.1%}")
    print()
    lost = int((sel & all_found & ~is_true).sum())
    print(f"  => {lost} Bs had all six pions selected but no candidate matched them (combinatorial loss).")

    wrong = int((sel & all_found & accepted & ~is_true).sum())
    print(f"  => of those, {wrong} were ACCEPTED on a different (fake) candidate.")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for (sfx, label), colour in zip(WPS, (BLUE, ORANGE, VIOLET, RED)):
        col = f"nGenPionsFound{sfx}"
        if col not in gcols:
            continue
        found = gen[sel, gcols.index(col)]
        frac = [np.mean(found == k) for k in range(7)]
        axes[0].plot(range(7), frac, "o-", color=colour, markersize=7, label=label)
    axes[0].set_ylabel("fraction of generated Bs", fontsize=15)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=10)
    axes[0].set_xlabel("generated Bs pions found\namong the selected tracks", fontsize=15)

    labels, effs = [], []
    for sfx, label in WPS:
        col = f"nMatched{sfx}"
        if col not in ccols:
            continue
        te = set(cands[cands[:, ccols.index(col)] >= 6, ccols.index("event")].astype(int))
        labels.append(label.split("(")[0].strip())
        effs.append(len(te) / args.n_signal)
    axes[1].bar(np.arange(len(labels)), effs, color=BLUE, edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    axes[1].set_ylabel(r"$\epsilon$(true Bs)", fontsize=15)
    axes[1].grid(alpha=0.3, axis="y")
    for i, e in enumerate(effs):
        axes[1].annotate(f"{e:.5f}\n({e/effs[0]:.2f}x)", (i, e), textcoords="offset points",
                         xytext=(0, 5), ha="center", fontsize=10)
    axes[1].set_ylim(0, max(effs) * 1.35)


    for ax in axes:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.suptitle("Validation of the gen-matching definition:  "
                 "left, are the pions available?   right, does the threshold matter?",
                 fontsize=14)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"matching_validation.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("\n  wrote matching_validation.pdf/.png")


if __name__ == "__main__":
    main()
