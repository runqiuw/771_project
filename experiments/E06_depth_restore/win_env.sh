# Source from Git Bash on Windows (R3): keep every cache/temp inside the project.
export PROJ="/d/scripts/771 project"
export PROJW='D:\scripts\771 project'
export PIP_CACHE_DIR="$PROJW\.cache\pip" HF_HOME="$PROJW\.cache\huggingface" TORCH_HOME="$PROJW\.cache\torch"
export MPLCONFIGDIR="$PROJW\.cache\matplotlib" CUDA_CACHE_PATH="$PROJW\.cache\nv"
export TEMP="$PROJW\tmp" TMP="$PROJW\tmp" TMPDIR="$PROJW\tmp"
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUTF8=1 XDG_CACHE_HOME="$PROJW\.cache"
