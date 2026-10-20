"""Shared helpers for viz/build_data.py: paths, csv, json, and the binary 'pack' container.

Pack format (read by site/js/lib.js loadPack):
  uint32 LE header_len | header JSON (utf-8, padded with spaces to a multiple of 4) | payload
  header = {..., "arrays": [{"name","dtype","shape","offset","length"}]}, offsets are relative to payload start
  The whole file is zlib-compressed (browser: DecompressionStream('deflate')).
"""
import csv
import json
import os
import struct
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIZ = os.path.dirname(HERE)
PROJ = os.path.dirname(VIZ)
OUT = os.path.join(VIZ, "site", "data")
EXP = os.path.join(PROJ, "experiments")
RUNS = os.path.join(PROJ, "runs")
DATA = os.path.join(PROJ, "data")

_written = {}


def out_path(*parts):
    p = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def read_csv(path):
    """Rows as dicts; numeric-looking strings are converted to float/int (empty -> None)."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: _conv(v) for k, v in r.items()})
    return rows


def _conv(v):
    if v is None or v == "":
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        x = float(v)
        return x
    except ValueError:
        return v


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        x = float(o)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return round(x, 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def write_json(rel, obj):
    p = out_path(*rel.split("/"))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, separators=(",", ":"))
    _written[rel] = os.path.getsize(p)
    return p


def write_pack(rel, header, arrays):
    """arrays: list of (name, ndarray). Returns bytes written."""
    meta, chunks, off = [], [], 0
    for name, a in arrays:
        a = np.ascontiguousarray(a)
        pad = (-off) % 4
        if pad:
            chunks.append(b"\0" * pad)
            off += pad
        meta.append(dict(name=name, dtype=a.dtype.str.lstrip("<|"), shape=list(a.shape), offset=off, length=int(a.size)))
        b = a.tobytes()
        chunks.append(b)
        off += len(b)
    h = dict(_clean(header), arrays=meta)
    hb = json.dumps(h, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 4)
    raw = struct.pack("<I", len(hb)) + hb + b"".join(chunks)
    z = zlib.compress(raw, 6)
    p = out_path(*rel.split("/"))
    with open(p, "wb") as f:
        f.write(z)
    _written[rel] = len(z)
    return len(z)


def quantize_xyz(pts):
    """float xyz -> uint16 with per-cloud bbox; returns (q, lo, hi)."""
    lo, hi = pts.min(0).astype(np.float64), pts.max(0).astype(np.float64)
    span = np.maximum(hi - lo, 1e-9)
    q = np.rint((pts - lo) / span * 65535).astype(np.uint16)
    return q, lo.tolist(), hi.tolist()


def report():
    tot = sum(_written.values())
    by = {}
    for k, v in _written.items():
        by.setdefault(k.split("/")[0], 0)
        by[k.split("/")[0]] += v
    return tot, by
