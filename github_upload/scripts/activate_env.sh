#!/usr/bin/env bash
# Activates the Python environment that setup.sh created, whichever kind it is.
#
# Source this, do not execute it:   source scripts/activate_env.sh
#
# setup.sh creates a conda environment when conda is available and a plain
# virtualenv under $HOME otherwise. Only the conda case used to be handled
# here, so on a machine without conda the person would have had to type
# "source ~/esmfold2_env/bin/activate" themselves before anything worked.
# Both cases are covered now, and nothing happens if neither exists - the
# calling script then reports the missing package itself.
_env_name="${ESMFOLD2_CONDA_ENV:-esmfold2_env}"

if command -v conda >/dev/null 2>&1 \
   && conda env list 2>/dev/null | grep -qE "(^|/)${_env_name}\s"; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${_env_name}"
elif [[ -f "$HOME/${_env_name}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/${_env_name}/bin/activate"
fi
unset _env_name
