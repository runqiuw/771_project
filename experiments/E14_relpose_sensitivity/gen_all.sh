#!/bin/bash
# E14 Step 0 data: post-grasp states, expert demos (hdf5) and expert solvability on the test inits.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
cd "$PROJ/experiments/E14_relpose_sensitivity"
PY="$PROJ/third_party/Adapt3R/.venv/bin/python"
L="$PROJ/runs/E14_relpose_sensitivity/logs"; mkdir -p "$L"
[ -f "$PROJ/runs/E14_relpose_sensitivity/states/demo.npz" ] || "$PY" make_states.py --split demo --n 150 2>&1 | tail -1 | tee -a "$L/gen.log"
[ -f "$PROJ/runs/E14_relpose_sensitivity/states/test.npz" ] || "$PY" make_states.py --split test --n 110 2>&1 | tail -1 | tee -a "$L/gen.log"
"$PY" gen_demos.py --split demo --tag demo_c3 --shrink 0 --hdf5 2>&1 | tail -1 | tee -a "$L/gen.log"
"$PY" gen_demos.py --split demo --tag demo_c1 --shrink 0.002 --hdf5 2>&1 | tail -1 | tee -a "$L/gen.log"
"$PY" gen_demos.py --split test --tag test_c3 --shrink 0 --n 100 2>&1 | tail -1 | tee -a "$L/gen.log"
"$PY" gen_demos.py --split test --tag test_c1 --shrink 0.002 --n 100 2>&1 | tail -1 | tee -a "$L/gen.log"
echo GEN_DONE | tee -a "$L/gen.log"
