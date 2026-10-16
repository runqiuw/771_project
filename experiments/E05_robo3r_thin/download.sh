#!/bin/bash
# Download Robo3R weights + test splits only (never training data). Run in WSL.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
HF="$PROJ/envs/hfcli/bin/hf"
cd "$PROJ/data/robo3r"
# weights already downloaded (franka_wQpos.pth pi3.pth franka_woQpos.pth)
"$HF" download yangsizhe/Robo3R --repo-type dataset 1kScenes_not-in-gripper_test/1kScenes_not-in-gripper_test.tar.gz 1kScenes_in-gripper_test/1kScenes_in-gripper_test.tar.gz --local-dir test
echo DONE
