#!/bin/bash
# E11: train one baseline (DP head) on the 100 processed Threading D1 demos (E03 data).
# Usage: train.sh <variant: dp3_ln | adapt3r_xyz> <n_epochs_arg> [extra hydra overrides...]
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
VAR=$1; NE=$2; shift 2
OUT="$PROJ/runs/E11_baseline_training/ckpt_runs"
MON="$PROJ/runs/E11_baseline_training/logs/train_${VAR}"
mkdir -p "$OUT" "$MON"
case $VAR in
  *dp3_ln*)
    ENC=(algo/encoder=dp3 algo.encoder.num_points=1024
         algo.encoder.pointcloud_extractor_factory.use_layernorm=true) ;;
  *adapt3r_xyz*)
    # do_image=false -> rgb_features are zeros, so the default downsample_mode=feat would run FPS on
    # identical (all-zero) features; use xyz FPS instead (see REPORT, point_cloud_base.py:92-97).
    ENC=(algo/encoder=adapt3r algo.encoder.num_points=1024 algo.encoder.do_image=false
         algo.encoder.do_hand_crop=false algo.encoder.downsample_mode=pos) ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
cd "$PROJ/third_party/Adapt3R"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$MON/gpu.csv" &
GPID=$!
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" scripts/train.py --config-name=train.yaml \
  task=mimicgen task.task_name=threading_d1 algo=diffusion_policy "${ENC[@]}" \
  data_prefix="$PROJ/data" output_prefix="$OUT" exp_name=e11 variant_name="$VAR" \
  task.demos_per_env=100 task.data_subfolder=core_depth_n100 \
  training.n_epochs=$NE training.use_tqdm=false training.save_all_checkpoints=false \
  logging.mode=disabled rollout.enabled=false hydra.run.dir="$MON/hydra" "$@" > "$MON/train.log" 2>&1
RC=$?
T1=$(date +%s)
kill $GPID
echo "TRAIN_WALL_SEC $((T1-T0)) RC $RC" >> "$MON/train.log"
