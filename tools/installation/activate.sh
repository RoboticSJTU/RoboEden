# Source this file after installing Conda or activating a compatible virtualenv.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    export PYTHONNOUSERSITE=1
elif command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ROBOEDEN_ENV:-${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/roboeden-main}" || return 1
    export PYTHONNOUSERSITE=1
else
    echo 'Activate the Python 3.11 environment first, or initialize Conda.' >&2
    return 1
fi
unset PYTHONPATH MUJOCO_GL PYOPENGL_PLATFORM LIBERO_CONFIG_PATH
