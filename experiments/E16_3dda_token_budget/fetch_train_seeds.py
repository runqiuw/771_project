"""Extract only .pkl metadata (low_dim_obs.pkl, variation_number.pkl, variation_descriptions.pkl)
from Hugging Face hqfang/rlbench-18-tasks train/val zips via HTTP Range requests.

Avoids downloading ~4.5 GB of 128x128 PNGs; fetches only ~20 MB of pickles so local
WSL CoppeliaSim can re-render exact 256x256 RGB+PCD with regions.InsertPeg() ROI boxes.
"""
import argparse
import os
import struct
import urllib.request
import zlib


URLS = {
    "train": "https://huggingface.co/datasets/hqfang/rlbench-18-tasks/resolve/main/data/train/{task}.zip",
    "val": "https://huggingface.co/datasets/hqfang/rlbench-18-tasks/resolve/main/data/val/{task}.zip",
}


def http_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as resp:
        return resp.read()


def parse_central_directory(url: str):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
        size = int(resp.headers["Content-Length"])

    tail = min(size, 2_000_000)
    data = http_range(url, size - tail, size - 1)
    eocd = data.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError(f"Could not find EOCD in {url}")
    cd_size, cd_offset = struct.unpack("<II", data[eocd + 12 : eocd + 20])
    cd = http_range(url, cd_offset, cd_offset + cd_size - 1)

    entries = []
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", cd[pos + 20 : pos + 34])
        local_off = struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
        fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries.append((fn, comp_method, comp_sz, uncomp_sz, local_off))
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def fetch_pkls(url: str, out_root: str):
    entries = parse_central_directory(url)
    pkls = [e for e in entries if e[0].endswith(".pkl")]
    total_mb = sum(e[2] for e in pkls) / 1e6
    print(f"Found {len(pkls)} .pkl entries ({total_mb:.2f} MB compressed) in {url}", flush=True)

    # Sort by local header offset and batch contiguous/nearby fetches into chunks <= 2 MB
    pkls.sort(key=lambda e: e[4])
    done = 0
    for fn, comp_method, comp_sz, uncomp_sz, local_off in pkls:
        out_path = os.path.join(out_root, *fn.split("/"))
        if os.path.exists(out_path) and os.path.getsize(out_path) == uncomp_sz:
            done += 1
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        # Fetch local header + extra buffer + compressed payload in a single Range request
        hdr_pad = 512
        raw = http_range(url, local_off, local_off + hdr_pad + comp_sz - 1)
        assert raw[:4] == b"PK\x03\x04", f"Bad local header for {fn}"
        l_fn_len, l_ex_len = struct.unpack("<HH", raw[26:30])
        data_start = 30 + l_fn_len + l_ex_len
        comp_data = raw[data_start : data_start + comp_sz]
        if len(comp_data) < comp_sz:
            comp_data = http_range(url, local_off + data_start, local_off + data_start + comp_sz - 1)
        if comp_method == 0:
            payload = comp_data
        elif comp_method == 8:
            payload = zlib.decompress(comp_data, -zlib.MAX_WBITS)
        else:
            raise RuntimeError(f"Unsupported zip method {comp_method} for {fn}")
        assert len(payload) == uncomp_sz, f"Size mismatch for {fn}: {len(payload)} vs {uncomp_sz}"
        with open(out_path, "wb") as f:
            f.write(payload)
        done += 1
        if done % 30 == 0 or done == len(pkls):
            print(f"  [{done}/{len(pkls)}] extracted -> {out_root}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--out-dir", default=os.path.join("data", "e16_raw_seeds"))
    args = ap.parse_args()

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        url = URLS[split].format(task=args.task)
        fetch_pkls(url, os.path.join(args.out_dir, split))


if __name__ == "__main__":
    main()
