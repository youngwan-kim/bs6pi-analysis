#!/usr/bin/env python3
"""HLT campaign analysis, CMS house style (mplhep).

See docs/scripts.md.
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, RED, PURPLE, GREY, VIOLET = (
    "#5790fc",
    "#f89c20",
    "#e42536",
    "#964a8b",
    "#9c9ca1",
    "#7a21dd",
)

SIGNAL_COLOUR = BLUE
MINBIAS_COLOUR = ORANGE
DECK_COLOUR = GREY

COLLISION_RATE_HZ = 2760 * 11245.6
L1_BUDGET_HZ = 750e3
HLT_BUDGET_HZ = 7.5e3

FILTERS = [
    ("hltL1TrackClusterSeed", "L1 cluster seed"),
    ("hltBsTauTauFilter", "Bs candidate"),
]

PATH = "HLT_BsToTauTau3Pi3Pi"


def cms_label(ax, llabel="Work in progress"):
    hep.cms.label(llabel, data=False, rlabel="Phase-2 (14 TeV, 200 PU)", ax=ax, fontsize=11, loc=0)


def parse_trigreport(text):

    paths = {}
    modules = {}

    in_module_summary = False
    for line in text.splitlines():
        if "TrigReport ---------- Module Summary" in line:
            in_module_summary = True
            continue
        if line.startswith("TrigReport") and "Summary" in line and "Module Summary" not in line:
            in_module_summary = False

        m = re.match(
            r"TrigReport\s+\d+\s+\d+\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s*$", line
        )
        if m and not in_module_summary:
            executed, passed, _failed, _error, name = m.groups()
            paths[name] = (int(executed), int(passed))
            continue

        m = re.match(r"TrigReport\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s*$", line)
        if m and in_module_summary:
            visited, _executed, passed, _failed, _error, name = m.groups()
            modules[name] = (int(visited), int(passed))

    return paths, modules


def parse_timereport(text):
    times = {}
    in_summary = False
    for line in text.splitlines():
        if "TimeReport ---------- Module Summary" in line:
            in_summary = True
            continue
        if in_summary:
            m = re.match(
                r"TimeReport\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s*$", line
            )
            if m:
                _per_event, _per_exec, per_visit, name = m.groups()
                times[name] = float(per_visit)
            elif line.startswith("T---Report end"):
                break
    return times


def read_campaign(logdir, tag):
    paths = defaultdict(lambda: [0, 0])
    modules = defaultdict(lambda: [0, 0])
    times = defaultdict(list)
    njobs = 0

    for path in sorted(glob.glob(os.path.join(logdir, f"{tag}.*.err"))):
        with open(path, errors="replace") as handle:
            text = handle.read()
        if "TrigReport ---------- Event  Summary" not in text:
            continue  # job failed or was killed before the summary
        njobs += 1

        p, m = parse_trigreport(text)
        for name, (executed, passed) in p.items():
            paths[name][0] += executed
            paths[name][1] += passed
        for name, (visited, passed) in m.items():
            modules[name][0] += visited
            modules[name][1] += passed
        for name, seconds in parse_timereport(text).items():
            times[name].append(seconds)

    return dict(paths), dict(modules), dict(times), njobs


def wilson(passed, total):
    if total == 0:
        return float("nan"), float("nan"), float("nan")
    z = 1.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def plot_efficiency_chain(sig, outdir):
    paths, modules, _times, _n = sig
    total = paths.get(PATH, (0, 0))[0]
    if total == 0:
        print("  no signal events, skipping efficiency chain")
        return

    labels, values, los, his, counts = [], [], [], [], []
    for name, label in FILTERS:
        passed = modules.get(name, (0, 0))[1]
        e, lo, hi = wilson(passed, total)
        labels.append(label)
        values.append(e)
        los.append(e - lo)
        his.append(hi - e)
        counts.append(passed)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(labels))
    ax.errorbar(
        x, values, yerr=[los, his], fmt="o-", color=SIGNAL_COLOUR, capsize=4,
        markersize=8, linewidth=2, label="Bs $\\to \\tau(3\\pi)\\tau(3\\pi)$",
    )
    for xi, (v, c) in enumerate(zip(values, counts)):
        ax.annotate(f"{v:.3f}\n({c}/{total})", (xi, v), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.45, len(labels) - 1 + 0.45)
    ax.set_ylabel("Cumulative efficiency")
    ax.set_ylim(0, max(values) * 1.45 if max(values) > 0 else 1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="upper right")
    cms_label(ax)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_efficiency_signal.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "hlt_efficiency_signal.csv"), "w") as handle:
        handle.write("stage,passed,total,efficiency,lo68,hi68\n")
        for label, v, lo, hi, c in zip(labels, values, los, his, counts):
            handle.write(f"{label},{c},{total},{v:.5f},{v - lo:.5f},{v + hi:.5f}\n")
    print("  wrote hlt_efficiency_signal.pdf/.png + .csv")


def plot_rate(mb, outdir):
    paths, modules, _times, _n = mb
    total = paths.get(PATH, (0, 0))[0]
    if total == 0:
        print("  no MinBias events, skipping rate")
        return

    labels, rates, los, his = [], [], [], []
    for name, label in FILTERS:
        passed = modules.get(name, (0, 0))[1]
        e, lo, hi = wilson(passed, total)
        labels.append(label)
        rates.append(e * COLLISION_RATE_HZ)
        los.append((e - lo) * COLLISION_RATE_HZ)
        his.append((hi - e) * COLLISION_RATE_HZ)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(labels))
    ax.errorbar(x, rates, yerr=[los, his], fmt="s-", color=MINBIAS_COLOUR,
                capsize=4, markersize=8, linewidth=2, label="MinBias, PU 200")
    ax.axhline(L1_BUDGET_HZ, color=DECK_COLOUR, linestyle="--", linewidth=1.5)
    ax.annotate("L1 budget, all seeds (750 kHz)", (len(labels) - 1, L1_BUDGET_HZ),
                textcoords="offset points", xytext=(-8, 8), ha="right",
                fontsize=10, color=DECK_COLOUR)
    ax.axhline(HLT_BUDGET_HZ, color=RED, linestyle=":", linewidth=1.5)
    ax.annotate("HLT budget, all paths (7.5 kHz)", (len(labels) - 1, HLT_BUDGET_HZ),
                textcoords="offset points", xytext=(-8, 8), ha="right",
                fontsize=10, color=RED)

    for xi, r in zip(x, rates):
        ax.annotate(f"{r / 1e3:.0f} kHz\n({r / HLT_BUDGET_HZ:.0f}x budget)",
                    (xi, r), textcoords="offset points", xytext=(0, -30),
                    ha="center", fontsize=9, color=MINBIAS_COLOUR)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.45, len(labels) - 1 + 0.45)
    ax.set_ylabel("Rate [Hz]")
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend(loc="upper right")
    cms_label(ax)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_rate_minbias.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "hlt_rate_minbias.csv"), "w") as handle:
        handle.write("stage,rate_Hz,lo68,hi68,prescale_for_10kHz,total_events\n")
        for label, r, lo, hi in zip(labels, rates, los, his):
            ps = r / 10e3 if r > 10e3 else 1.0
            handle.write(f"{label},{r:.1f},{r - lo:.1f},{r + hi:.1f},{ps:.1f},{total}\n")
    print("  wrote hlt_rate_minbias.pdf/.png + .csv")


def plot_timing(sig, outdir, top=12):
    _paths, _modules, times, _n = sig
    if not times:
        print("  no timing information, skipping")
        return

    means = {k: float(np.mean(v)) for k, v in times.items() if np.mean(v) > 0}
    for drop in ("TriggerResults", "HLT_BsToTauTau3Pi3Pi", "HLTriggerFinalPath",
                 "HLTAnalyzerEndpath", "endjob_step", "FEVTDEBUGHLToutput_step"):
        means.pop(drop, None)

    ours = ("hltBsTauTau", "hltL1TrackCluster", "l1tTrackClustersCLUE")
    is_ours = lambda n: any(n.startswith(o) for o in ours)  # noqa: E731

    ranked = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
    items = [kv for kv in ranked if not is_ours(kv[0])][:top]
    items += [kv for kv in ranked if is_ours(kv[0])]
    items.sort(key=lambda kv: kv[1], reverse=True)

    names = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    colours = [VIOLET if is_ours(n) else BLUE for n in names]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(np.arange(len(names)), values, color=colours)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Real time per visit [s]")
    ax.grid(alpha=0.3, axis="x", which="both")
    for i, v in enumerate(values):
        text = f"{v * 1e3:.1f} ms" if v >= 1e-3 else f"{v * 1e6:.0f} us"
        ax.annotate(text, (v, i), textcoords="offset points",
                    xytext=(5, 0), va="center", fontsize=9)

    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 6)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Rectangle((0, 0), 1, 1, color=VIOLET),
    ]

    ax.legend(handles, ["Phase-2 reconstruction", "This analysis"], loc="lower right", fontsize=11)
    cms_label(ax)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"hlt_timing.{ext}"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(outdir, "hlt_timing.csv"), "w") as handle:
        handle.write("module,real_s_per_visit\n")
        for name, value in sorted(means.items(), key=lambda kv: kv[1], reverse=True):
            handle.write(f"{name},{value:.6f}\n")
    print("  wrote hlt_timing.pdf/.png + .csv")


def summarise(tag, campaign):
    paths, modules, _times, njobs = campaign
    total = paths.get(PATH, (0, 0))[0]
    print(f"\n=== {tag}: {njobs} jobs, {total} events ===")
    if total == 0:
        return
    for name, label in FILTERS:
        visited, passed = modules.get(name, (0, 0))
        e, lo, hi = wilson(passed, total)
        print(f"  {label:<20} {passed:>7} / {total:<7}  eps = {e:.5f} [{lo:.5f}, {hi:.5f}]")
    accepted = paths.get(PATH, (0, 0))[1]
    e, lo, hi = wilson(accepted, total)
    print(f"  {'PATH ACCEPT':<20} {accepted:>7} / {total:<7}  eps = {e:.5f} [{lo:.5f}, {hi:.5f}]")
    if tag == "minbias":
        print(f"  -> rate = {e * COLLISION_RATE_HZ / 1e3:.2f} kHz "
              f"(prescale for 10 kHz: {max(1.0, e * COLLISION_RATE_HZ / 10e3):.1f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", default="/u/user/youngwan/work/Bs6pi/hlt/condor/logs")
    parser.add_argument("--outdir", default="/u/user/youngwan/work/Bs6pi/hlt/plots")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    hep.style.use("CMS")

    signal = read_campaign(args.logdir, "signal")
    minbias = read_campaign(args.logdir, "minbias")

    summarise("signal", signal)
    summarise("minbias", minbias)

    print("\nplots:")
    plot_efficiency_chain(signal, args.outdir)
    plot_rate(minbias, args.outdir)
    plot_timing(signal, args.outdir)


if __name__ == "__main__":
    main()
