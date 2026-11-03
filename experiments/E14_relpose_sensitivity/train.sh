#!/bin/bash
# E14 Step 0: E12's GT-state DP (same head, low-dim encoder, batch 64, seed 10000) on E14's post-grasp
# expert demos (gen_demos.py --hdf5). Only the data and the epoch count change; see REPORT.md §1.
# Usage: train.sh <data_tag> <n_epochs_arg> [extra hydra overrides...]
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
TAG=$1; NE=$2; shift 2
R="$PROJ/runs/E14_relpose_sensitivity"
OUT="$R/ckpt_runs"
MON="$R/logs/train_${TAG}"
mkdir -p "$OUT" "$MON"
# identical to E12 train.sh
ENC=(algo/encoder=dp3 algo.encoder._target_=lowdim_encoder.LowdimEncoder algo.encoder.load_depth=false
     algo.encoder.lowdim_encoder_factory.num_layers=2 +algo.encoder.lowdim_encoder_factory.hidden_size=256
     +task.shape_meta.observation.lowdim.object=28 algo/aug=identity)
# the E14 hdf5 has no cameras: load only hand_mat / hand_mat_inv as extra low-dim keys
DATA=(data_prefix="$R/data" task.data_subfolder="$TAG" task.demos_per_env=100
      "task.dataset.extra_obs_modality.low_dim=[hand_mat,hand_mat_inv]")
cd "$PROJ/third_party/Adapt3R"
export PYTHONPATH="$PROJ/experiments/E12_gt_state_policy:$PYTHONPATH"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$MON/gpu.csv" &
GPID=$!
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" scripts/train.py --config-name=train.yaml \
  task=mimicgen task.task_name=threading_d1 algo=diffusion_policy "${ENC[@]}" "${DATA[@]}" \
  output_prefix="$OUT" exp_name=e14 variant_name="$TAG" \
  training.n_epochs=$NE training.use_tqdm=false training.save_all_checkpoints=false \
  logging.mode=disabled rollout.enabled=false hydra.run.dir="$MON/hydra" "$@" > "$MON/train.log" 2>&1
RC=$?
T1=$(date +%s)
kill $GPID
echo "TRAIN_WALL_SEC $((T1-T0)) RC $RC" >> "$MON/train.log"
