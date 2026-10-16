"""Merge processed shard outputs into one hdf5 (deep copy), in demo order."""
import argparse, glob, json, h5py

ap = argparse.ArgumentParser()
ap.add_argument("--in_glob", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
files = sorted(glob.glob(a.in_glob))
with h5py.File(a.out, "w") as g:
    dg = g.create_group("data")
    total = 0
    entries = []
    for p in files:
        f = h5py.File(p, "r")
        for d in f["data"].keys():
            entries.append((int(d[5:]), d, f))
        dg.attrs["env_args"] = f["data"].attrs["env_args"]
    for _, d, f in sorted(entries, key=lambda e: e[0]):
        f.copy(f[f"data/{d}"], dg, name=d)
        total += int(f[f"data/{d}"].attrs["num_samples"])
    dg.attrs["total"] = total
    print("merged", len(entries), "demos,", total, "samples ->", a.out)
