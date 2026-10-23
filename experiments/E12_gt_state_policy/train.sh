#!/bin/bash
# E12: train the E11 DP head on the same 100 Threading D1 demos with ground-truth low-dim observations
# (robot proprio + MimicGen `object` 28-d) instead of point clouds. Schedule as E11 (101 epochs, batch 64,
# seed 10000). Usage: train.sh <variant> <n_epochs_arg> [extra hydra overrides...]
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
VAR=$1; NE=$2; shift 2
E="$PROJ/experiments/E12_gt_state_policy"
OUT="$PROJ/runs/E12_gt_state_policy/ckpt_runs"
MON="$PROJ/runs/E12_gt_state_policy/logs/train_${VAR}"
mkdir -p "$OUT" "$MON"
# lowdim = E11's robot proprio (eef pos, eef quat, gripper qpos) + obs/object from the processed hdf5.
# The encoder group dp3 is loaded only for its shared keys; _target_ swaps in lowdim_encoder.LowdimEncoder.
ENC=(algo/encoder=dp3 algo.encoder._target_=lowdim_encoder.LowdimEncoder algo.encoder.load_depth=false
     algo.encoder.lowdim_encoder_factory.num_layers=2 +algo.encoder.lowdim_encoder_factory.hidden_size=256
     +task.shape_meta.observation.lowdim.object=28 algo/aug=identity)
cd "$PROJ/third_party/Adapt3R"
export PYTHONPATH="$E:$PYTHONPATH"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$MON/gpu.csv" &
GPID=$!
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" scripts/train.py --config-name=train.yaml \
  task=mimicgen task.task_name=threading_d1 algo=diffusion_policy "${ENC[@]}" \
  data_prefix="$PROJ/data" output_prefix="$OUT" exp_name=e12 variant_name="$VAR" \
  task.demos_per_env=100 task.data_subfolder=core_depth_n100 \
  training.n_epochs=$NE training.use_tqdm=false training.save_all_checkpoints=false \
  logging.mode=disabled rollout.enabled=false hydra.run.dir="$MON/hydra" "$@" > "$MON/train.log" 2>&1
RC=$?
T1=$(date +%s)
kill $GPID
echo "TRAIN_WALL_SEC $((T1-T0)) RC $RC" >> "$MON/train.log"
