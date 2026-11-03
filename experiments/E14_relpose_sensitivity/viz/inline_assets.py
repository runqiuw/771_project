"""Makes self-contained copies of index.html / index_zh.html (all figures, frame strips and videos embedded as data URIs),
for viewers that do not resolve relative paths. Output (gitignored, large): runs/E14_relpose_sensitivity/viz/index.html and index_zh.html.
Frame strips are re-encoded as JPEG (q=82) to keep the size down; figures stay PNG.
"""
import base64
import io
import os
import re
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, VIZ_RUNS  # noqa: E402


def b64(data, mime):
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def asset(path):
    p = os.path.normpath(os.path.join(HERE, path))
    if p.endswith("_strip.png"):
        ok, buf = cv2.imencode(".jpg", cv2.imread(p), [cv2.IMWRITE_JPEG_QUALITY, 82])
        return b64(buf.tobytes(), "image/jpeg")
    mime = "video/mp4" if p.endswith(".mp4") else "image/png"
    return b64(open(p, "rb").read(), mime)


def convert(name):
    s = open(os.path.join(HERE, name), encoding="utf-8").read()
    # text links to files -> in-page anchors
    s = re.sub(r"href='figs/((?:ov|tr)_\w+)\.png'", r"href='#\1'", s)
    s = re.sub(r"href='figs/ex_(\d+)\.png'", r"href='#s\1'", s)
    s = re.sub(r"href='[./]*runs/E14_relpose_sensitivity/viz/(\d+)/\d+(?:_strip)?\.(?:mp4|png)'", r"href='#s\1'", s)
    s = re.sub(r"<h3>((?:ov|tr)_\w+)</h3>", r"<h3 id='\1'>\1</h3>", s)
    # embedded media
    s = re.sub(r"(<video[^>]*?) src='([^']+)'", lambda m: f"{m.group(1)} src='{asset(m.group(2))}'", s)
    s = re.sub(r"(<img src=)'([^']+)'", lambda m: f"{m.group(1)}'{asset(m.group(2))}'", s)
    s = s.replace("loading='lazy'", "")
    s = s.replace("<a href='index_zh.html'>中文版</a>", "<a href='index_zh.html'>中文版</a>")
    out = os.path.join(VIZ_RUNS, name)
    open(out, "w", encoding="utf-8").write(s)
    print(out, f"{len(s) / 1e6:.1f} MB")


if __name__ == "__main__":
    for n in ("index.html", "index_zh.html"):
        convert(n)
