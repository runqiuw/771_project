#!/usr/bin/env bash
# Zero-retrain Gate G2-b Diagnostic Runner (D0 peg-radius stratification + 2x2 ckpt/exec_steps pilot).
# Reuses run_g2b_colab.sh (STAGE=preflight) + run_step4_sharded.sh with zero duplicated env setup.
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_gpu"
DP3_REPO="/content/3D-Diffusion-Policy"
G2B_DRIVE="${G2B_DRIVE:-${DRIVE_ROOT}/g2b}"
DIAG_DRIVE="${DIAG_DRIVE:-${G2B_DRIVE}/diag}"
INIT_MANIFEST_DRIVE="${INIT_MANIFEST_DRIVE:-${DRIVE_ROOT}/g2a/g4_smoke_report/heldout_PegInsertionSide2mm_100.h5}"
NUM_EPISODES="${NUM_EPISODES:-20}"
NUM_SHARDS="${NUM_SHARDS:-4}"

STAGE=preflight REQUIRE_SM120=0 bash "${CODE_SRC}/run_g2b_colab.sh"

mkdir -p /content/diag_ckpts "${DIAG_DRIVE}"
cp -v "${INIT_MANIFEST_DRIVE}" /content/heldout_manifest.h5

echo "=== [D0] Zero-GPU Peg-Radius Stratification of Archived 100-ep G2-b Evals ==="
"${VENV}/bin/python" - <<'PY'
import h5py, json, numpy as np
from pathlib import Path

manifest = Path("/content/heldout_manifest.h5")
eval_dir = Path("/content/drive/MyDrive/771_plan23/g2b/eval")
out_path = Path("/content/drive/MyDrive/771_plan23/g2b/diag/d0_peg_radius_stratification.json")

with h5py.File(manifest, "r") as m:
    rad_mm = {int(m[k].attrs["seed"]): float(m[k]["fingerprint/peg_half_sizes"][1]) * 1000.0 for k in m if k.startswith("ep_")}

summary = {"n_manifest": len(rad_mm), "bins": {}}
for tag in ("fps", "lod"):
    eps = json.load(open(eval_dir / f"eval_2mm_{tag}_s42.json"))["episodes"]
    rows = []
    print(f"--- D0 {tag.upper()} (archived 60k, exec=8, n={len(eps)}) ---")
    for label, cond in [
        ("[15.0,17.5)", lambda x: 15.0 <= x < 17.5),
        ("[17.5,20.0)", lambda x: 17.5 <= x < 20.0),
        ("[20.0,22.5)", lambda x: 20.0 <= x < 22.5),
        ("[22.5,26.0)", lambda x: 22.5 <= x < 26.0),
        ("<=21.0mm",    lambda x: x <= 21.0),
        (">21.0mm",     lambda x: x > 21.0),
    ]:
        S = [e for e in eps if cond(rad_mm[e["seed"]])]
        if not S:
            continue
        rec = {
            "bin": label, "n": len(S),
            "grasp": round(float(np.mean([e["ever_grasped"] for e in S])), 4),
            "near": round(float(np.mean([e["ever_near_hole"] for e in S])), 4),
            "strict": round(float(np.mean([e["ever_aligned_strict"] for e in S])), 4),
            "le2mm": int(sum((e["min_align_strict_lateral_err_mm"] or 999.0) <= 2.0 for e in S)),
            "succ_final": int(sum(e["success_final"] for e in S)),
        }
        rows.append(rec)
        print(f"  {label:11s} n={rec['n']:2d} | grasp={rec['grasp']:5.1%} | near={rec['near']:5.1%} | strict={rec['strict']:5.1%} | <=2mm={rec['le2mm']:2d} | succ={rec['succ_final']:2d}")
    summary["bins"][tag] = rows
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
PY

echo "=== Staging Existing Checkpoints to Local SSD ==="
cp -v "${G2B_DRIVE}/runs/dp3_2mm_lod_s42/ckpt_step020000.pt" /content/diag_ckpts/lod_20k.pt
cp -v "${G2B_DRIVE}/runs/dp3_2mm_lod_s42/ckpt_final.pt"      /content/diag_ckpts/lod_60k.pt
cp -v "${G2B_DRIVE}/runs/dp3_2mm_fps_s42/ckpt_step020000.pt" /content/diag_ckpts/fps_20k.pt

run_cell() {
  local name="$1" ckpt="$2" exec_steps="$3"
  local out_json="${DIAG_DRIVE}/diag_${name}_n${NUM_EPISODES}.json"
  if [ -f "${out_json}" ]; then
    echo "[Diag] ${name}: already exists (${out_json}) -> skipping."
    return 0
  fi
  echo "=== [Diag] Running ${name} (exec_steps=${exec_steps}, n=${NUM_EPISODES}, shards=${NUM_SHARDS}) ==="
  PYTHON_BIN="${VENV}/bin/python" \
  CODE_DIR="${CODE_LOCAL}" \
  DP3_REPO="${DP3_REPO}" \
  CKPT="${ckpt}" \
  OUT_JSON="${out_json}" \
  INIT_MANIFEST="/content/heldout_manifest.h5" \
  NUM_EPISODES="${NUM_EPISODES}" \
  NUM_SHARDS="${NUM_SHARDS}" \
  EXTRA_ARGS="--exec-steps ${exec_steps}" \
  bash "${CODE_LOCAL}/run_step4_sharded.sh"
}

run_cell "lod_20k_exec8" /content/diag_ckpts/lod_20k.pt 8
run_cell "lod_60k_exec2" /content/diag_ckpts/lod_60k.pt 2
run_cell "lod_20k_exec2" /content/diag_ckpts/lod_20k.pt 2
run_cell "fps_20k_exec2" /content/diag_ckpts/fps_20k.pt 2

echo "=== [Diag] Paired Summary on First ${NUM_EPISODES} Frozen Manifest Seeds ==="
"${VENV}/bin/python" - "${NUM_EPISODES}" <<'PY'
import json, sys, numpy as np
from pathlib import Path

n = int(sys.argv[1])
eval_dir = Path("/content/drive/MyDrive/771_plan23/g2b/eval")
diag_dir = Path("/content/drive/MyDrive/771_plan23/g2b/diag")

sources = [
    ("fps_60k_exec8 (arch)", eval_dir / "eval_2mm_fps_s42.json"),
    ("lod_60k_exec8 (arch)", eval_dir / "eval_2mm_lod_s42.json"),
    ("lod_20k_exec8",        diag_dir / f"diag_lod_20k_exec8_n{n}.json"),
    ("lod_60k_exec2",        diag_dir / f"diag_lod_60k_exec2_n{n}.json"),
    ("lod_20k_exec2",        diag_dir / f"diag_lod_20k_exec2_n{n}.json"),
    ("fps_20k_exec2",        diag_dir / f"diag_fps_20k_exec2_n{n}.json"),
]
for label, p in sources:
    d = json.load(open(p))
    eps = d["episodes"][:n]
    gr = sum(e["ever_grasped"] for e in eps)
    nr = sum(e["ever_near_hole"] for e in eps)
    st = sum(e["ever_aligned_strict"] for e in eps)
    le2 = sum((e["min_align_strict_lateral_err_mm"] or 999.0) <= 2.0 for e in eps)
    ev = sum(e["success_ever"] for e in eps)
    fn = sum(e["success_final"] for e in eps)
    print(f"  {label:22s} | grasp={gr:2d}/{n} | near={nr:2d}/{n} | strict={st:2d}/{n} | <=2mm={le2:2d}/{n} | ever={ev:2d}/{n} | FINAL={fn:2d}/{n} ({fn/n:5.1%})")
PY
