#!/usr/bin/env python3
import argparse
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
DEN_FILL = "#d9d9dd"

PT_EDGES = np.array([0, 4, 8, 12, 16, 20, 25, 30, 35, 40, 50, 60, 80, 100], dtype=float)
PION_PT_EDGES = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0], dtype=float)
PION_PT_EDGES_L1 = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0], dtype=float)


def wilson(passed, total, z=1.0):
    passed = np.asarray(passed, dtype=float)
    total = np.asarray(total, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, passed / total, 0.0)
        denom = 1.0 + z * z / np.where(total > 0, total, 1.0)
        centre = (p + z * z / (2 * np.where(total > 0, total, 1.0))) / denom
        half = (z * np.sqrt(p * (1 - p) / np.where(total > 0, total, 1.0)
                            + z * z / (4 * np.where(total > 0, total, 1.0) ** 2)) / denom)
    lo = np.clip(centre - half, 0.0, 1.0)
    hi = np.clip(centre + half, 0.0, 1.0)
    err_lo = np.where(total > 0, np.maximum(p - lo, 0.0), 0.0)
    err_hi = np.where(total > 0, np.maximum(hi - p, 0.0), 0.0)
    return p, err_lo, err_hi


def num_den_panel(ax, values, den_mask, num_masks, edges, xlabel, ratio_label,
                  ratio_ylim=None, logy_counts=True):
    centres = 0.5 * (edges[:-1] + edges[1:])
    den, _ = np.histogram(values[den_mask], bins=edges)

    ax.stairs(den, edges, fill=True, color=DEN_FILL, label="denominator", zorder=1)
    for label, mask, colour, _marker in num_masks:
        num, _ = np.histogram(values[den_mask & mask], bins=edges)
        ax.stairs(num, edges, fill=True, color=colour, alpha=0.55,
                  label=f"numerator: {label}", zorder=2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Events")
    if logy_counts:
        ax.set_yscale("log")
        ax.set_ylim(0.5, max(den.max(), 1) * 4)
    ax.grid(alpha=0.25, which="both")

    twin = ax.twinx()
    for label, mask, colour, marker in num_masks:
        num, _ = np.histogram(values[den_mask & mask], bins=edges)
        eff, lo, hi = wilson(num, den)
        show = den > 0
        half = 0.5 * np.diff(edges)
        twin.errorbar(centres[show], eff[show], yerr=[lo[show], hi[show]],
                      xerr=half[show], fmt=marker, color=colour, markersize=6,
                      capsize=0, linewidth=1.5, markeredgecolor="black",
                      markeredgewidth=0.6, label=label, zorder=5)
    twin.set_ylabel(ratio_label)
    twin.set_ylim(*(ratio_ylim or (0.0, 1.05)))
    twin.grid(False)
    return twin


def panel_legend_handles(num_masks, den_label="denominator"):
    handles = [plt.Rectangle((0, 0), 1, 1, color=DEN_FILL, label=den_label)]
    for label, _mask, colour, _marker in num_masks:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=colour, alpha=0.55,
                                     label=f"numerator: {label}"))
    for label, _mask, colour, marker in num_masks:
        handles.append(plt.Line2D([], [], color=colour, marker=marker, linestyle="none",
                                  markeredgecolor="black", markeredgewidth=0.6,
                                  label=f"ratio: {label}"))
    return handles


def standalone_panel(spec, outpath, title=None):
    fig, ax = plt.subplots(figsize=(8.4, 5.8), layout="constrained")
    twin = num_den_panel(ax, spec["values"], spec["den_mask"], spec["num_masks"],
                         spec["edges"], spec["xlabel"], spec["ratio_label"],
                         ratio_ylim=spec.get("ratio_ylim"))
    ax.set_ylabel(spec.get("count_label", "Events"))
    twin.set_ylabel(spec["ratio_label"])
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)
    ncol = 3 if len(spec["num_masks"]) > 1 else 2
    fig.legend(handles=panel_legend_handles(spec["num_masks"]),
               loc="outside lower center", ncol=ncol, frameon=False, fontsize=11)
    if title:
        fig.suptitle(title, fontsize=15)
    for ext in ("pdf", "png"):
        fig.savefig(f"{outpath}.{ext}", bbox_inches="tight")
    plt.close(fig)


def load(path):
    data = np.load(path, allow_pickle=True)
    return {
        "events": data["events"], "event_cols": list(data["event_cols"]),
        "cands": data["cands"], "cand_cols": list(data["cand_cols"]),
        "gen": data["gen"], "gen_cols": list(data["gen_cols"]),
    }


def col(block, which, name):
    return block[which][:, block[f"{which[:-1] if which != 'events' else 'event'}_cols"].index(name)]


def efficiency_figure(sig, outdir, panel_dir=None):
    """Path efficiency vs generator-level and L1-level quantities."""
    events, ecols = sig["events"], sig["event_cols"]
    gen, gcols = sig["gen"], sig["gen_cols"]

    ev_id = events[:, ecols.index("event")]
    n_seed = events[:, ecols.index("nSeedClusters")]
    n_bs = events[:, ecols.index("nBs")]
    lead_pt = events[:, ecols.index("leadClusterPt")]

    seeded = n_seed > 0
    accepted = n_bs > 0

    cands, ccols = sig["cands"], sig["cand_cols"]
    if len(cands):
        true_events = set(cands[cands[:, ccols.index("nMatched")] >= 6,
                                ccols.index("event")].astype(int))
    else:
        true_events = set()
    true_flag = np.array([int(e) in true_events for e in ev_id])

    ev_index = {int(e): i for i, e in enumerate(ev_id)}
    gidx = np.array([ev_index[int(e)] for e in gen[:, gcols.index("event")]])
    gen_seeded = seeded[gidx]
    gen_accepted = accepted[gidx]
    gen_true = true_flag[gidx]

    common = [
        ("L1 cluster seed", gen_seeded, BLUE, "o"),
        ("path accept", gen_accepted, VIOLET, "s"),
        ("path accept, true Bs", gen_true, ORANGE, "^"),
    ]
    all_gen = np.ones(len(gen), bool)

    specs = [
        {"name": "genBsPt", "values": gen[:, gcols.index("genPt")], "den_mask": all_gen,
         "num_masks": common, "edges": PT_EDGES,
         "xlabel": r"generated Bs $p_{T}$ [GeV]", "ratio_label": "Efficiency",
         "ratio_ylim": (0, 0.75), "count_label": "Generated Bs"},
        {"name": "genBsEta", "values": np.abs(gen[:, gcols.index("genEta")]),
         "den_mask": all_gen, "num_masks": common, "edges": np.linspace(0, 3.0, 16),
         "xlabel": r"generated Bs $|\eta|$", "ratio_label": "Efficiency",
         "ratio_ylim": (0, 0.75), "count_label": "Generated Bs"},
        {"name": "genPionPtMin", "values": gen[:, gcols.index("genPionPtMin")],
         "den_mask": all_gen, "num_masks": common, "edges": PION_PT_EDGES,
         "xlabel": r"min generated pion $p_{T}$ [GeV]", "ratio_label": "Efficiency",
         "ratio_ylim": (0, 0.75), "count_label": "Generated Bs"},
    ]

    if "genTauPairPt" in gcols:
        specs.append(
            {"name": "genTauPairPt", "values": gen[:, gcols.index("genTauPairPt")],
             "den_mask": all_gen, "num_masks": common, "edges": PT_EDGES,
             "xlabel": r"generated $p_{T}(\tau\tau)$ [GeV]", "ratio_label": "Efficiency",
             "ratio_ylim": (0, 0.75), "count_label": "Generated Bs"})
        specs.append(
            {"name": "genVisPt", "values": gen[:, gcols.index("genVisPt")],
             "den_mask": all_gen, "num_masks": common, "edges": PT_EDGES,
             "xlabel": r"generated visible $p_{T}(6\pi)$ [GeV]",
             "ratio_label": "Efficiency", "ratio_ylim": (0, 0.75),
             "count_label": "Generated Bs"})

    specs.append({
        "name": "nPions", "values": events[:, ecols.index("nPions")], "den_mask": seeded,
        "num_masks": [("path accept", accepted, VIOLET, "s"),
                      ("path accept, true Bs", true_flag, ORANGE, "^")],
        "edges": np.arange(0, 62, 4), "xlabel": "selected pion tracks in the event",
        "ratio_label": "Efficiency | seeded", "ratio_ylim": (0, 1.05),
        "count_label": "Seeded events",
    })

    ncols = 3
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.0 * nrows),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()

    for ax, spec in zip(axes, specs):
        twin = num_den_panel(ax, spec["values"], spec["den_mask"], spec["num_masks"],
                             spec["edges"], spec["xlabel"], spec["ratio_label"],
                             ratio_ylim=spec["ratio_ylim"])
        ax.set_ylabel(spec["count_label"])
        twin.set_ylabel(spec["ratio_label"])
    for ax in axes[len(specs):]:
        ax.set_visible(False)

    fig.legend(handles=panel_legend_handles(common), loc="outside lower center",
               ncol=4, frameon=False, fontsize=12)
    for ax in axes:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.suptitle(r"HLT_BsToTauTau3Pi3Pi efficiency, Bs $\to \tau(3\pi)\tau(3\pi)$",
                 fontsize=17)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_eff_vs_gen.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote hlt_eff_vs_gen.pdf/.png")

    if panel_dir:
        for spec in specs:
            standalone_panel(spec, os.path.join(panel_dir, f"hlt_eff_vs_{spec['name']}"),
                             title=r"HLT_BsToTauTau3Pi3Pi efficiency")
        print(f"  wrote {len(specs)} standalone efficiency panels to {panel_dir}")


def fake_figure(sig, outdir, panel_dir=None):
    cands, ccols = sig["cands"], sig["cand_cols"]
    events, ecols = sig["events"], sig["event_cols"]

    if not len(cands):
        print("  no candidates, skipping fake-rate figure")
        return

    matched = cands[:, ccols.index("nMatched")]
    is_fake = matched < 6
    all_cands = np.ones(len(cands), bool)

    ev_id = events[:, ecols.index("event")]
    n_pions_by_event = {int(e): p for e, p in zip(ev_id, events[:, ecols.index("nPions")])}
    cand_npions = np.array([n_pions_by_event.get(int(e), 0) for e in cands[:, ccols.index("event")]])

    fake_num = [("fake (not 6/6 gen-matched)", is_fake, RED, "o")]

    n_bs = events[:, ecols.index("nBs")]
    accepted = n_bs > 0
    true_events = set(cands[matched >= 6, ccols.index("event")].astype(int))
    no_true = np.array([int(e) not in true_events for e in ev_id])

    specs = [
        {"name": "candPt", "values": cands[:, ccols.index("pt")], "den_mask": all_cands,
         "num_masks": fake_num, "edges": PT_EDGES,
         "xlabel": r"Bs candidate $p_{T}$ [GeV]", "ratio_label": "Fake rate",
         "ratio_ylim": (0, 1.05), "count_label": "Bs candidates"},
        {"name": "candMass", "values": cands[:, ccols.index("mass")], "den_mask": all_cands,
         "num_masks": fake_num, "edges": np.linspace(1.5, 5.6, 22),
         "xlabel": r"Bs candidate visible mass [GeV]", "ratio_label": "Fake rate",
         "ratio_ylim": (0, 1.05), "count_label": "Bs candidates"},
        {"name": "candNPions", "values": cand_npions, "den_mask": all_cands,
         "num_masks": fake_num, "edges": np.arange(0, 62, 4),
         "xlabel": "selected pion tracks in the event", "ratio_label": "Fake rate",
         "ratio_ylim": (0, 1.05), "count_label": "Bs candidates"},
        {"name": "eventNoTrueBs", "values": events[:, ecols.index("nPions")],
         "den_mask": accepted,
         "num_masks": [("accepted with no true Bs", no_true, RED, "o")],
         "edges": np.arange(0, 62, 4), "xlabel": "selected pion tracks in the event",
         "ratio_label": "Fraction of accepted events", "ratio_ylim": (0, 1.05),
         "count_label": "Accepted events"},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
    axes = axes.ravel()

    for ax, spec in zip(axes, specs):
        twin = num_den_panel(ax, spec["values"], spec["den_mask"], spec["num_masks"],
                             spec["edges"], spec["xlabel"], spec["ratio_label"],
                             ratio_ylim=spec["ratio_ylim"])
        ax.set_ylabel(spec["count_label"])
        twin.set_ylabel(spec["ratio_label"])

    fig.legend(handles=panel_legend_handles(fake_num), loc="outside lower center",
               ncol=3, frameon=False, fontsize=12)

    for ax in axes:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.suptitle(r"Combinatorial fake rate, Bs $\to \tau(3\pi)\tau(3\pi)$ signal sample",
                 fontsize=17)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_fakerate.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote hlt_fakerate.pdf/.png")

    if panel_dir:
        for spec in specs:
            standalone_panel(spec, os.path.join(panel_dir, f"hlt_fakerate_{spec['name']}"),
                             title=r"Combinatorial fake rate, signal sample")
        print(f"  wrote {len(specs)} standalone fake-rate panels to {panel_dir}")

    n_acc = int(accepted.sum())
    n_true_acc = int((accepted & ~no_true).sum())
    print(f"  accepted signal events: {n_acc}; containing a true Bs: {n_true_acc} "
          f"({n_true_acc / max(n_acc, 1):.1%})")
    print(f"  Bs candidates: {len(cands)}; true: {int((~is_fake).sum())} "
          f"({(~is_fake).sum() / len(cands):.1%})")


def cutflow_figure(sig, outdir, pion_pt_threshold=0.5):
    events, ecols = sig["events"], sig["event_cols"]
    gen, gcols = sig["gen"], sig["gen_cols"]
    cands, ccols = sig["cands"], sig["cand_cols"]

    ev_id = events[:, ecols.index("event")].astype(int)
    row_of = {e: i for i, e in enumerate(ev_id)}
    n_pions = events[:, ecols.index("nPions")]
    n_taus = events[:, ecols.index("nTaus")]
    n_bs = events[:, ecols.index("nBs")]
    seeded = events[:, ecols.index("nSeedClusters")] > 0

    gen_ev = gen[:, gcols.index("event")].astype(int)
    pion_pt_min = gen[:, gcols.index("genPionPtMin")]
    rows = np.array([row_of[e] for e in gen_ev])
    true_events = set(cands[cands[:, ccols.index("nMatched")] >= 6,
                            ccols.index("event")].astype(int))
    is_true = np.array([e in true_events for e in gen_ev])

    stages = [
        ("generated Bs", np.ones(len(gen), bool)),
        (f"all 6 pions $p_T$ > {pion_pt_threshold} GeV", pion_pt_min > pion_pt_threshold),
        ("+ L1 cluster seed", seeded[rows]),
        ("+ $\\geq$ 6 selected tracks", n_pions[rows] >= 6),
        ("+ $\\geq$ 1 $\\tau$ candidate", n_taus[rows] >= 1),
        ("+ $\\geq$ 2 $\\tau$ candidates", n_taus[rows] >= 2),
        ("+ $\\geq$ 1 Bs candidate", n_bs[rows] >= 1),
        ("+ Bs is the generated one", is_true),
    ]

    labels, counts = [], []
    running = np.ones(len(gen), bool)
    for label, mask in stages:
        running = running & mask
        labels.append(label)
        counts.append(int(running.sum()))

    total = counts[0]
    effs = [c / total for c in counts]
    steps = [1.0] + [counts[i] / counts[i - 1] if counts[i - 1] else 0.0
                     for i in range(1, len(counts))]

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True,
                                  layout="constrained")
    x = np.arange(len(labels))
    colours = [GREY if i < 3 else BLUE for i in range(len(labels))]
    colours[-1] = ORANGE
    ax.bar(x, counts, color=colours, edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Generated Bs surviving", fontsize=15)
    ax.grid(alpha=0.3, axis="y", which="both")
    for xi, (cnt, step) in enumerate(zip(counts, steps)):
        ax.annotate(f"{cnt}\n" + (f"$\\times${step:.2f}" if xi else ""),
                    (xi, cnt), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=10)
    ax.set_ylim(10, total * 6)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    axr.plot(x, effs, "o-", color=VIOLET, markersize=9, linewidth=2)
    axr.set_yscale("log")
    axr.set_ylabel("Cumulative efficiency", fontsize=15)
    axr.grid(alpha=0.3, which="both")
    for xi, eff in zip(x, effs):
        axr.annotate(f"{eff:.3%}", (xi, eff), textcoords="offset points",
                     xytext=(0, -18), ha="center", fontsize=10, color=VIOLET)
    axr.set_xticks(x)
    axr.set_xticklabels(labels, rotation=22, ha="right", fontsize=11)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="before the path runs"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="path reconstruction"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="correctly reconstructed"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=12)
    fig.suptitle(r"Signal efficiency cutflow, Bs $\to \tau(3\pi)\tau(3\pi)$", fontsize=17)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_cutflow.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "hlt_cutflow.csv"), "w") as handle:
        handle.write("stage,surviving,cumulative_eff,step_factor\n")
        for label, cnt, eff, step in zip(labels, counts, effs, steps):
            handle.write(f"\"{label}\",{cnt},{eff:.6f},{step:.4f}\n")
    print("  wrote hlt_cutflow.pdf/.png + .csv")
    for label, cnt, eff, step in zip(labels, counts, effs, steps):
        print(f"    {label:34s} {cnt:6d}  {eff:8.3%}  x{step:.3f}")


def seed_diagnosis_figure(sig, mb, outdir, clue_trk_pt_min=2.0):
    events, ecols = sig["events"], sig["event_cols"]
    gen, gcols = sig["gen"], sig["gen_cols"]
    mb_events, mb_ecols = mb["events"], mb["event_cols"]

    ev_id = events[:, ecols.index("event")].astype(int)
    row_of = {e: i for i, e in enumerate(ev_id)}
    seeded = events[:, ecols.index("nSeedClusters")] > 0
    rows = np.array([row_of[e] for e in gen[:, gcols.index("event")].astype(int)])
    gen_seeded = seeded[rows]
    bs_pt = gen[:, gcols.index("genPt")]
    pion_pt_min = gen[:, gcols.index("genPionPtMin")]
    capable = pion_pt_min > clue_trk_pt_min

    mb_floor = (mb_events[:, mb_ecols.index("nSeedClusters")] > 0).mean()

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(16, 6.2), layout="constrained")

    edges = np.array([0, 10, 20, 30, 40, 60, 100])
    centres = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(bs_pt, edges) - 1
    eff, lo, hi, frac = [], [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        e, l, h = wilson((gen_seeded & m).sum(), m.sum())
        eff.append(e); lo.append(l); hi.append(h)
        frac.append(capable[m].mean() if m.sum() else 0.0)

    ax.errorbar(centres, eff, yerr=[lo, hi], xerr=np.diff(edges) / 2, fmt="o",
                color=BLUE, markersize=8, capsize=0, linewidth=2,
                label="L1 cluster seed efficiency (signal)")
    ax.plot(centres, frac, "s--", color=VIOLET, markersize=8, linewidth=2,
            label=rf"fraction with all 6 pions $p_T$ > {clue_trk_pt_min:g} GeV")
    ax.axhline(mb_floor, color=ORANGE, linestyle=":", linewidth=2.5)
    ax.annotate(f"MinBias floor ({mb_floor:.1%})\nno Bs in the event",
                (edges[-1], mb_floor), textcoords="offset points", xytext=(-10, 8),
                ha="right", fontsize=11, color=ORANGE)
    ax.set_xlabel(r"generated Bs $p_{T}$ [GeV]")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=11)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    n_ev = len(events)
    n_cluster = (events[:, ecols.index("nClusters")] > 0).sum()
    n_pt20 = (events[:, ecols.index("leadClusterPt")] > 20).sum()
    n_seed = seeded.sum()
    stages = ["all events", r"CLUE made" "\n" r"a cluster",
              r"lead cluster" "\n" r"$p_T$ > 20 GeV", "full seed\n(+|$\\eta$|, $N_{trk}$)"]
    counts = [n_ev, n_cluster, n_pt20, n_seed]
    colours = [GREY, VIOLET, BLUE, BLUE]

    axb.bar(np.arange(4), counts, color=colours, edgecolor="black", linewidth=0.6)
    axb.set_yscale("log")
    axb.set_ylabel("Signal events")
    axb.set_xticks(np.arange(4))
    axb.set_xticklabels(stages, fontsize=11)
    axb.grid(alpha=0.3, axis="y", which="both")
    for i, c in enumerate(counts):
        step = "" if i == 0 else f"\n$\\times${c / counts[i - 1]:.3f}"
        axb.annotate(f"{c}{step}", (i, c), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=11)
    axb.set_ylim(counts[-1] / 3, counts[0] * 5)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=axb, fontsize=11, loc=0)

    fig.suptitle("Where the L1 cluster seed loses the signal", fontsize=17)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_seed_diagnosis.{ext}"), bbox_inches="tight")
    plt.close(fig)

    print("  wrote hlt_seed_diagnosis.pdf/.png")
    print(f"    events with a CLUE cluster : {n_cluster}/{n_ev} = {n_cluster / n_ev:.2%}")
    print(f"    of those, lead pT > 20 GeV : {n_pt20 / n_cluster:.2%}")
    print(f"    |eta| and Ntrk reject      : {n_pt20 - n_seed} events (redundant with CLUE)")
    print(f"    seed eff, CLUE-capable Bs  : {gen_seeded[capable].mean():.2%} "
          f"({capable.sum()} Bs)")
    print(f"    seed eff, the rest         : {gen_seeded[~capable].mean():.2%}")
    print(f"    MinBias floor              : {mb_floor:.2%}")


def hlt_given_l1_figure(sig, outdir, panel_dir=None, n_match_required=6):
    events, ecols = sig["events"], sig["event_cols"]
    gen, gcols = sig["gen"], sig["gen_cols"]
    cands, ccols = sig["cands"], sig["cand_cols"]

    if "clusterGenMatchBest" not in ecols:
        print("  no clusterGenMatchBest column; skipping HLT-given-L1 figure")
        return
    matched_cluster = events[:, ecols.index("clusterGenMatchBest")]
    if (matched_cluster < 0).all():
        print("  clusterGenMatchBest is -1 everywhere (TTTrack collection absent); "
              "skipping HLT-given-L1 figure")
        return

    ev_id = events[:, ecols.index("event")].astype(int)
    row_of = {e: i for i, e in enumerate(ev_id)}
    accepted = events[:, ecols.index("nBs")] > 0
    seeded = events[:, ecols.index("nSeedClusters")] > 0
    true_events = set(cands[cands[:, ccols.index("nMatched")] >= 6,
                            ccols.index("event")].astype(int))
    true_flag = np.array([e in true_events for e in ev_id])

    rows = np.array([row_of[e] for e in gen[:, gcols.index("event")].astype(int)])
    l1_found = matched_cluster[rows] >= n_match_required
    gen_accepted = accepted[rows]
    gen_true = true_flag[rows]
    gen_seeded = seeded[rows]

    n_den = int(l1_found.sum())
    print(f"  L1 clustered all {n_match_required} Bs pions in {n_den} events "
          f"({n_den / len(gen):.3%} of generated Bs)")
    if n_den == 0:
        print("  empty denominator; skipping HLT-given-L1 figure")
        return
    for label, mask in (("also passed the seed filter", gen_seeded),
                        ("also passed the HLT path", gen_accepted),
                        ("HLT reconstructed the true Bs", gen_true)):
        e, lo, hi = wilson((l1_found & mask).sum(), n_den)
        print(f"    {label:32s} {int((l1_found & mask).sum()):6d}  "
              f"{e:.3%} +{hi:.3%} -{lo:.3%}")

    num_masks = [
        ("seed filter (pT>20)", gen_seeded, BLUE, "o"),
        ("HLT path accept", gen_accepted, VIOLET, "s"),
        ("HLT reconstructs the true Bs", gen_true, ORANGE, "^"),
    ]
    specs = [
        {"name": "givenL1_genBsPt", "values": gen[:, gcols.index("genPt")],
         "den_mask": l1_found, "num_masks": num_masks, "edges": PT_EDGES,
         "xlabel": r"generated Bs $p_{T}$ [GeV]",
         "ratio_label": "Efficiency | L1 found the Bs", "ratio_ylim": (0, 1.05),
         "count_label": "Events with the Bs clustered"},
        {"name": "givenL1_genVisPt", "values": gen[:, gcols.index("genVisPt")],
         "den_mask": l1_found, "num_masks": num_masks, "edges": PT_EDGES,
         "xlabel": r"generated visible $p_{T}(6\pi)$ [GeV]",
         "ratio_label": "Efficiency | L1 found the Bs", "ratio_ylim": (0, 1.05),
         "count_label": "Events with the Bs clustered"},
        {"name": "givenL1_genPionPtMin", "values": gen[:, gcols.index("genPionPtMin")],
         "den_mask": l1_found, "num_masks": num_masks, "edges": PION_PT_EDGES_L1,
         "xlabel": r"min generated pion $p_{T}$ [GeV]",
         "ratio_label": "Efficiency | L1 found the Bs", "ratio_ylim": (0, 1.05),
         "count_label": "Events with the Bs clustered"},
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, spec in zip(axes, specs):
        twin = num_den_panel(ax, spec["values"], spec["den_mask"], spec["num_masks"],
                             spec["edges"], spec["xlabel"], spec["ratio_label"],
                             ratio_ylim=spec["ratio_ylim"])
        ax.set_ylabel(spec["count_label"])
        twin.set_ylabel(spec["ratio_label"])
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.legend(handles=panel_legend_handles(num_masks, den_label=(
        f"denominator: L1 cluster with all {n_match_required} Bs pions")),
        loc="outside lower center", ncol=4, frameon=False, fontsize=12)
    fig.suptitle("HLT efficiency given that L1 clustered the Bs", fontsize=17)

    tag = "" if n_match_required == 6 else f"_min{n_match_required}"
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_eff_given_l1{tag}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote hlt_eff_given_l1{tag}.pdf/.png")

    if panel_dir:
        for spec in specs:
            standalone_panel(spec, os.path.join(panel_dir, f"hlt_eff_{spec['name']}{tag}"),
                             title="HLT efficiency given that L1 clustered the Bs")
        print(f"  wrote {len(specs)} standalone panels to {panel_dir}")


def l1_track_diagnosis_figure(sig, outdir):
    events, ecols = sig["events"], sig["event_cols"]
    gen, gcols = sig["gen"], sig["gen_cols"]

    if "nPionsWithL1Track" not in gcols:
        print("  no L1-track columns; skipping L1 track diagnosis")
        return
    n_with = gen[:, gcols.index("nPionsWithL1Track")]
    if (n_with < 0).all():
        print("  L1-track columns are -1 everywhere; skipping L1 track diagnosis")
        return

    fig, axes = plt.subplots(1, 3, figsize=(21, 5.8), layout="constrained")

    valid = n_with >= 0
    counts = [int(((n_with == k) & valid).sum()) for k in range(7)]
    total = sum(counts)
    axes[0].bar(range(7), counts, color=BLUE, edgecolor="black", linewidth=0.6)
    axes[0].set_xlabel("generated Bs pions with an L1 track", fontsize=16)
    axes[0].set_ylabel("Generated Bs")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3, axis="y", which="both")
    for k, c in enumerate(counts):
        axes[0].annotate(f"{c}\n{c / max(total, 1):.1%}", (k, max(c, 1)),
                         textcoords="offset points", xytext=(0, 5), ha="center",
                         fontsize=9)
    axes[0].set_ylim(0.5, max(counts) * 8)
    axes[0].annotate("all six needed for the Bs\nto form its own cluster",
                     (0.97, 0.60), xycoords="axes fraction", ha="right",
                     fontsize=10, color=RED)

    pt_floor = events[:, ecols.index("l1TrackPtMin")]
    pt_floor = pt_floor[pt_floor > 0]
    pion_min = gen[:, gcols.index("genPionPtMin")]
    edges = np.linspace(0, 6, 61)
    axes[1].hist(pion_min, bins=edges, histtype="stepfilled", color=DEN_FILL,
                 label=r"softest of the 6 generated pions")
    axes[1].hist(pt_floor, bins=edges, histtype="step", color=BLUE, linewidth=2.2,
                 label="softest L1 track in the event")
    axes[1].axvline(2.0, color=RED, linestyle=":", linewidth=2.5)
    axes[1].annotate("L1 track finder floor\n(CLUE trk_ptMin = 2 GeV)", (2.0, 1),
                     textcoords="offset points", xytext=(8, 20), fontsize=10, color=RED)
    axes[1].set_xlabel(r"track $p_{T}$ [GeV]", fontsize=16)
    axes[1].set_ylabel("Entries")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(loc="upper right", fontsize=10)

    z0 = gen[:, gcols.index("l1PionZ0Spread")]
    z0 = z0[z0 >= 0]
    if len(z0):
        axes[2].hist(z0, bins=np.linspace(0, 3.0, 61), histtype="stepfilled",
                     color=VIOLET, alpha=0.75)
        axes[2].axvline(1.0, color=RED, linestyle=":", linewidth=2.5)
        axes[2].annotate(r"CLUE $\Delta z_{iso}$ = 1 cm", (1.0, 1),
                         textcoords="offset points", xytext=(8, 30), fontsize=11,
                         color=RED)
        axes[2].annotate(f"median {np.median(z0) * 1e4:.0f} $\\mu$m",
                         (0.98, 0.72), xycoords="axes fraction", ha="right",
                         fontsize=11, color=VIOLET)
    axes[2].set_xlabel(r"$z_{0}$ spread of matched L1 tracks [cm]", fontsize=16)
    axes[2].set_ylabel("Generated Bs")
    axes[2].set_yscale("log")
    axes[2].grid(alpha=0.3, which="both")

    for ax in axes:
        hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                      ax=ax, fontsize=10, loc=0)
    fig.suptitle("The Bs pions in the L1 track collection", fontsize=17)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"l1_track_diagnosis.{ext}"), bbox_inches="tight")
    plt.close(fig)

    print("  wrote l1_track_diagnosis.pdf/.png")
    print(f"    pions with an L1 track: " +
          ", ".join(f"{k}:{c / max(total, 1):.1%}" for k, c in enumerate(counts)))
    if len(pt_floor):
        print(f"    softest L1 track in an event: median {np.median(pt_floor):.3f} GeV, "
              f"min {pt_floor.min():.3f} GeV")
    if len(z0):
        print(f"    z0 spread of matched pion tracks: median {np.median(z0) * 1e4:.0f} um, "
              f"90th pct {np.percentile(z0, 90) * 1e4:.0f} um")
    d0 = gen[:, gcols.index("l1PionAbsD0Max")]
    d0 = d0[d0 >= 0]
    if len(d0) and len(np.unique(d0)) == 1:
        print(f"    NOTE: L1 |d0| is a single value ({d0[0]:.7f} cm) -- the tracklet "
              f"prompt fit does not provide it; no displacement handle at L1")


def mass_figure(sig, mb, outdir):
    scands, sc = sig["cands"], sig["cand_cols"]
    mcands, mc = mb["cands"], mb["cand_cols"]

    edges = np.linspace(1.5, 5.6, 42)
    fig, ax = plt.subplots(figsize=(9, 6))

    matched = scands[:, sc.index("nMatched")]
    mass = scands[:, sc.index("mass")]
    ax.hist(mass[matched < 6], bins=edges, histtype="stepfilled", color=DEN_FILL,
            label=f"signal sample, fake ({int((matched < 6).sum())})")
    ax.hist(mass[matched >= 6], bins=edges, histtype="step", color=VIOLET,
            linewidth=2.2, label=f"signal sample, true Bs ({int((matched >= 6).sum())})")
    if len(mcands):
        ax.hist(mcands[:, mc.index("mass")], bins=edges, histtype="step", color=ORANGE,
                linewidth=2.2, linestyle="--", label=f"MinBias ({len(mcands)})")

    ax.set_xlabel(r"visible 6-pion mass [GeV]")
    ax.set_ylabel("Bs candidates")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=12)
    hep.cms.label("Work in progress", data=False, rlabel="Phase-2 (14 TeV, 200 PU)",
                  ax=ax, fontsize=11, loc=0)

    ax.axvline(5.3669, color=RED, linestyle=":", linewidth=2)
    ax.annotate(r"$m(B_{s}) = 5.367$ GeV", (5.3669, 1.5),
                textcoords="offset points", xytext=(-10, 0), ha="right",
                va="center", fontsize=11, color=RED)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_candidate_mass.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote hlt_candidate_mass.pdf/.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntuples", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    parser.add_argument("--panel-subdir", default="panels",
                        help="subdirectory for the standalone one-per-panel "
                             "versions of the multi-panel figures ('' to skip)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    panel_dir = os.path.join(args.outdir, args.panel_subdir) if args.panel_subdir else None
    if panel_dir:
        os.makedirs(panel_dir, exist_ok=True)
    sig = load(os.path.join(args.ntuples, "cands_signal.npz"))
    mb = load(os.path.join(args.ntuples, "cands_minbias.npz"))
    print(f"signal: {len(sig['events'])} events, {len(sig['cands'])} candidates, "
          f"{len(sig['gen'])} generated Bs")
    print(f"minbias: {len(mb['events'])} events, {len(mb['cands'])} candidates")

    cutflow_figure(sig, args.outdir)
    seed_diagnosis_figure(sig, mb, args.outdir)
    l1_track_diagnosis_figure(sig, args.outdir)
    hlt_given_l1_figure(sig, args.outdir, panel_dir, n_match_required=6)
    hlt_given_l1_figure(sig, args.outdir, None, n_match_required=4)
    efficiency_figure(sig, args.outdir, panel_dir)
    fake_figure(sig, args.outdir, panel_dir)
    mass_figure(sig, mb, args.outdir)


if __name__ == "__main__":
    main()
