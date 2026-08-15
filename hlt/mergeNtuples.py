#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np


def merge(directory, sample, keep_chunks=False):
    paths = sorted(glob.glob(os.path.join(directory, f"cands_{sample}__chunk*.npz")))
    if not paths:
        raise SystemExit(f"no chunks for sample '{sample}' in {directory}")

    blocks = {"events": [], "cands": [], "gen": []}
    cols = {}
    for path in paths:
        data = np.load(path, allow_pickle=True)
        for key in blocks:
            name = f"{'event' if key == 'events' else key[:-1] if key == 'cands' else key}_cols"
            name = {"events": "event_cols", "cands": "cand_cols", "gen": "gen_cols"}[key]
            these = list(data[name])
            if key in cols and cols[key] != these:
                raise SystemExit(
                    f"column mismatch in {path} for '{key}':\n  {cols[key]}\n  {these}")
            cols[key] = these
            arr = data[key]
            if arr.size:
                blocks[key].append(arr)

    merged = {}
    for key, chunks in blocks.items():
        merged[key] = (np.concatenate(chunks, axis=0) if chunks
                       else np.zeros((0, len(cols[key]))))

    ev = merged["events"][:, cols["events"].index("event")]
    if len(np.unique(ev)) != len(ev):
        raise SystemExit("duplicate event ids after merge -- chunk offsets are broken")

    out = os.path.join(directory, f"cands_{sample}.npz")
    np.savez_compressed(
        out,
        events=merged["events"], cands=merged["cands"], gen=merged["gen"],
        event_cols=np.array(cols["events"]), cand_cols=np.array(cols["cands"]),
        gen_cols=np.array(cols["gen"]),
    )
    print(f"{sample}: merged {len(paths)} chunks -> {len(merged['events'])} events, "
          f"{len(merged['cands'])} candidates, {len(merged['gen'])} generated Bs")
    print(f"  wrote {out}")

    if not keep_chunks:
        for path in paths:
            os.remove(path)
        print(f"  removed {len(paths)} chunk files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--keep-chunks", action="store_true")
    args = parser.parse_args()
    merge(args.dir, args.sample, args.keep_chunks)


if __name__ == "__main__":
    main()
