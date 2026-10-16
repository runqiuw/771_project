#!/bin/bash
# Usage: run.sh <cmd...> ; runs inside the Adapt3R uv env with project-local env vars.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
cd "$PROJ/third_party/Adapt3R"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
exec "$PROJ/third_party/Adapt3R/.venv/bin/python" "$@"
