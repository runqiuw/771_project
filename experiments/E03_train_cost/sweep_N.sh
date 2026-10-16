#!/bin/bash
# Short per-step timing for P4 configs: uniform xyz-FPS (downsample_mode=pos), N = 128 / 512 / 2048.
for N in 128 512 2048; do
  bash "/mnt/d/scripts/771 project/experiments/E03_train_cost/train_p3.sh" "speed_pos_N${N}" 1 \
    task.demos_per_env=100 task.data_subfolder=core_depth_n100 \
    algo.encoder.num_points=$N algo.encoder.downsample_mode=pos training.cut=150
done
echo SWEEP_DONE
