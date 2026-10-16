cd "$(dirname "$0")"
until [ ! -e ../../tmp/GPU_LOCK_r4 ]; do sleep 10; done
bash gpu_job.sh ../../results/r4_depth_restore/logs/cdm_diag.log -W ignore run_cdm.py --input_size 518 --prompt ideal --filter D415_0,D415_passive
bash gpu_job.sh ../../results/r4_depth_restore/logs/cdm_diag.log -W ignore run_cdm.py --input_size 518 --true_rgb 1 --filter D415_0,D415_passive
echo queue3 done
