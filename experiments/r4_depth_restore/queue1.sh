#!/usr/bin/env bash
# r4 GPU queue: each job takes/releases tmp/GPU_LOCK_r4 separately (gpu_job.sh)
cd "$(dirname "$0")"; L=../../results/r4_depth_restore/logs
until [ ! -e ../../tmp/GPU_LOCK_r4 ]; do sleep 10; done   # wait for the running FS job
bash gpu_job.sh $L/fs_vits_s1.log   -W ignore run_fs.py --ckpt 11-33-40 --scale 1.0 --name fs_vits_full
bash gpu_job.sh $L/swindr_full.log  -W ignore run_swindr.py --mode full
bash gpu_job.sh $L/swindr_tile.log  -W ignore run_swindr.py --mode tile
bash gpu_job.sh $L/cdm_518.log      -W ignore run_cdm.py --input_size 518
bash gpu_job.sh $L/cdm_728.log      -W ignore run_cdm.py --input_size 728
bash gpu_job.sh $L/fs_vitl_half.log -W ignore run_fs.py --ckpt 23-51-11 --scale 0.5 --name fs_vitl_half
bash gpu_job.sh $L/fs_vits_half.log -W ignore run_fs.py --ckpt 11-33-40 --scale 0.5 --name fs_vits_half
echo queue1 done
