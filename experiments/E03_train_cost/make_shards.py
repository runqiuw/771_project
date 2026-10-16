"""Create shard hdf5 files whose data/demo_k entries are ExternalLinks into the raw MimicGen file,
so that Adapt3R's unmodified scripts/process_mimicgen.py can process disjoint demo subsets in parallel."""
import argparse, os, h5py, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--n_demos", type=int, required=True)
ap.add_argument("--n_shards", type=int, required=True)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
with h5py.File(a.src, "r") as f:
    demos = sorted(f["data"].keys(), key=lambda s: int(s[5:]))[: a.n_demos]
    lens = [f[f"data/{d}"].attrs["num_samples"] for d in demos]
    print("demos", len(demos), "steps", int(np.sum(lens)), "mean len", float(np.mean(lens)))
    for s in range(a.n_shards):
        sub = demos[s :: a.n_shards]
        p = os.path.join(a.out_dir, f"shard_{s:02d}.hdf5")
        with h5py.File(p, "w") as g:
            dg = g.create_group("data")
            for k, v in f["data"].attrs.items():
                dg.attrs[k] = v
            for d in sub:
                dg[d] = h5py.ExternalLink(os.path.abspath(a.src), f"data/{d}")
        print(p, len(sub))
