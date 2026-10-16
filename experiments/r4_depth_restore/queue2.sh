#!/usr/bin/env bash
cd "$(dirname "$0")"; L=../../results/r4_depth_restore/logs
until grep -q 'queue1 done' "/tmp/claude/D--scripts-771-project/719d6b3e-8f7a-4fc5-b6f4-6ec184609379/tasks/bkvuz86z6.output" 2>/dev/null; do sleep 15; done
bash gpu_job.sh $L/fs_vits_s1.log  -W ignore run_fs.py --ckpt 11-33-40 --scale 1.0 --name fs_vits_full
bash gpu_job.sh $L/swindr_full.log -W ignore run_swindr.py --mode full
bash gpu_job.sh $L/swindr_tile.log -W ignore run_swindr.py --mode tile
bash gpu_job.sh $L/cdm_518.log     -W ignore run_cdm.py --input_size 518
bash gpu_job.sh $L/cdm_728.log     -W ignore run_cdm.py --input_size 728
echo queue2 done
