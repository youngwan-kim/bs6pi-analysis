#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np
import uproot

ID_STRIDE = 100_000_000


def load(files, tree_name):
    frames = []
    cols = None
    for ifile, path in enumerate(files):
        with uproot.open(path) as f:
            if tree_name not in f:
                continue
            tree = f[tree_name]
            if cols is None:
                cols = [str(k) for k in tree.keys()]
            arrays = tree.arrays(cols, library="np")
            if len(arrays[cols[0]]) == 0:
                continue
            block = np.stack([arrays[c].astype(np.float64) for c in cols], axis=1)
            block[:, cols.index("event")] += ifile * ID_STRIDE
            frames.append(block)
    if cols is None:
        raise SystemExit(f"no tree '{tree_name}' in any of {len(files)} files")
    if not frames:
        return np.zeros((0, len(cols)), dtype=np.float64), cols
    return np.concatenate(frames, axis=0), cols


def run(indir, sample, outdir):
    files = sorted(glob.glob(os.path.join(indir, "part_*.root")))
    if not files:
        raise SystemExit(f"no part_*.root under {indir}")
    print(f"{sample}: {len(files)} files")

    events, ev_cols = load(files, "hltBsTauTauNtupliser/events")
    cands, cand_cols = load(files, "hltBsTauTauNtupliser/cands")
    gen, gen_cols = load(files, "hltBsTauTauNtupliser/gen")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"cands_{sample}.npz")
    np.savez_compressed(
        path,
        events=events,
        cands=cands,
        gen=gen,
        event_cols=np.array(ev_cols),
        cand_cols=np.array(cand_cols),
        gen_cols=np.array(gen_cols),
    )
    print(f"{sample}: {len(events)} events, {len(cands)} Bs candidates, "
          f"{len(gen)} generated Bs -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--out", default="/u/user/youngwan/work/Bs6pi/production/ntuples")
    args = parser.parse_args()
    run(args.indir, args.sample, args.out)


if __name__ == "__main__":
    main()
