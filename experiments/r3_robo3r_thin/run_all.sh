#!/bin/bash
# r3 GPU queue (second half; robo3r_wq_paper and robo3r_wq__notgrip finished in the first pass).
# Each job takes the GPU lock separately (r4 can interleave). Low-RAM settings: RAM is shared.
cd "/d/scripts/771 project/experiments/r3_robo3r_thin"
L="/d/scripts/771 project/logs"
LOWMEM="--workers 1 --analysis_procs 2"
# 0. verify that the mmap/GPU-resident loader reproduces the first-pass numbers exactly
./gpu_run.sh "$L/r3_verify_load.log" run_eval.py --model robo3r_wq --splits notgrip --n_scenes 1 --frames 0 --bs 4 $LOWMEM --tag verify_load --save_pred ""
# 1. paper protocol (eval.py dataset string: colour jitter, aug_crop=16, random camera), metric only
[ -e "../../results/r3_robo3r_thin/raw/robo3r_wq_paper_images.csv" ] || ./gpu_run.sh "$L/r3_wq_paper.log" run_eval.py --model robo3r_wq --paper_mode --n_scenes 200 --scene_stride 5 --frames 0,3,6,9 --bs 4 $LOWMEM --tag robo3r_wq_paper --save_pred ""
# 2-3. clean stratified run, 150 scenes/split x frames {0,5} x 4 cams
for sp in notgrip grip; do
  [ -e "../../results/r3_robo3r_thin/raw/robo3r_wq__${sp}_thinpix.npz" ] || ./gpu_run.sh "$L/r3_wq_$sp.log" run_eval.py --model robo3r_wq --splits $sp --n_scenes 150 --scene_stride 6 --frames 0,5 --cams 0,1,2,3 --bs 4 $LOWMEM --tag robo3r_wq__$sp
done
# 4. pi3 zero-shot reference (generic local_points head), 75 scenes/split
for sp in notgrip grip; do
  ./gpu_run.sh "$L/r3_pi3_$sp.log" run_eval.py --model pi3 --splits $sp --n_scenes 75 --scene_stride 12 --frames 0,5 --cams 0,1,2,3 --bs 4 $LOWMEM --tag pi3__$sp --save_pred ""
done
# 5. pi3 under the paper protocol (metric only)
./gpu_run.sh "$L/r3_pi3_paper.log" run_eval.py --model pi3 --paper_mode --n_scenes 100 --scene_stride 10 --frames 0,3,6,9 --bs 4 $LOWMEM --tag pi3_paper --save_pred ""
# 6. class-wise decomposition of the global metric (sanity check of the pipeline)
./gpu_run.sh "$L/r3_classwise_wq.log" classwise_check.py --model robo3r_wq
./gpu_run.sh "$L/r3_classwise_pi3.log" classwise_check.py --model pi3
# 7. Robo3R without qpos, 75 scenes/split
for sp in notgrip grip; do
  ./gpu_run.sh "$L/r3_woq_$sp.log" run_eval.py --model robo3r_woq --splits $sp --n_scenes 75 --scene_stride 12 --frames 0,5 --cams 0,1,2,3 --bs 4 $LOWMEM --tag robo3r_woq__$sp --save_pred ""
done
echo GPUDONE
# 8. CPU-only GT census (after GPU work, to stay within shared RAM)
TEMP="D:\\scripts\\771 project\\tmp" TMP="D:\\scripts\\771 project\\tmp" "/d/scripts/771 project/envs/robo3r/Scripts/python.exe" -W ignore gt_census.py --procs 3 > "$L/r3_census.log" 2>&1
echo ALLDONE
