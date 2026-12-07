#!/usr/bin/env bash
# One-off setup on a fresh Linux machine with an NVIDIA GPU.
#
#   bash setup.sh
#
# Creates the Python environment, installs the esm package, fetches
# LigandMPNN together with its weights, and downloads the ESMFold2 weights.
# It checks everything at the end. Running it more than once is safe:
# whatever is already there is skipped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PROJ="$(pwd)"

ENV_NAME="${ESMFOLD2_CONDA_ENV:-esmfold2_env}"
LMPNN_DIR="${LIGANDMPNN_DIR:-$HOME/LigandMPNN}"
ESM_MODEL="${ESMFOLD2_MODEL:-biohub/ESMFold2-Fast}"
MIN_VRAM_GB=16
MIN_DISK_GB=50

red()  { printf '\033[31m%s\033[0m\n' "$*"; }
green(){ printf '\033[32m%s\033[0m\n' "$*"; }
step(){ printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
PROBLEMS=0

step "1. Checking the machine"
echo "system : $(uname -s) $(uname -m)"
if [[ "$(uname -s)" != "Linux" ]]; then
    red "[!] This package needs Linux. ESMFold2 does not run on macOS"
    red "    (no CUDA, and 'triton' exists only for linux-x86_64)."
    red "    Generating the sequences (steps 02-05) still works."
    PROBLEMS=$((PROBLEMS+1))
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/GPU    : /'
    VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ') / 1024 ))
    if [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
        red "[!] Only ${VRAM_GB} GB of VRAM. ESMFold2 needs about 7 GB for the"
        red "    weights (fp8) plus activations; ${MIN_VRAM_GB} GB is the minimum."
        PROBLEMS=$((PROBLEMS+1))
    else
        green "VRAM   : ${VRAM_GB} GB - enough"
    fi
else
    red "[!] nvidia-smi not found - no NVIDIA GPU."
    red "    Without a GPU sequences can be generated but not folded."
    PROBLEMS=$((PROBLEMS+1))
fi
FREE_GB=$(df -BG "$HOME" | awk 'NR==2 {gsub("G","",$4); print $4+0}')
if [[ "${FREE_GB:-0}" -lt "$MIN_DISK_GB" ]]; then
    red "[!] Only ${FREE_GB} GB free in $HOME, ${MIN_DISK_GB} GB are needed"
    red "    (26.1 GB ESMFold2 + 0.4 GB CCD + 0.12 GB LigandMPNN + two torch installs + results)."
    PROBLEMS=$((PROBLEMS+1))
else
    green "disk   : ${FREE_GB} GB free - enough"
fi

step "2. Python environment"
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if conda env list | grep -qE "^${ENV_NAME}\s"; then
        green "environment ${ENV_NAME} already exists"
    else
        conda create -n "${ENV_NAME}" python=3.12 -y || PROBLEMS=$((PROBLEMS+1))
    fi
    conda activate "${ENV_NAME}"
else
    echo "no conda - using python3 -m venv"
    [[ -d "$HOME/${ENV_NAME}" ]] || python3 -m venv "$HOME/${ENV_NAME}"
    source "$HOME/${ENV_NAME}/bin/activate"
fi
PYV=$(python -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python : $PYV"
if [[ "$(printf '%s\n' "$PYV" 3.12 | sort -V | head -1)" != "3.12" ]]; then
    red "[!] Python ${PYV} is too old, the esm package needs 3.12 or newer."
    PROBLEMS=$((PROBLEMS+1))
fi

step "3. The esm package (pulls in torch, several GB)"
if python -c "import esm" 2>/dev/null; then
    green "esm $(python -c 'import esm;print(esm.__version__)') is installed"
else
    pip install --quiet --upgrade pip
    pip install esm || PROBLEMS=$((PROBLEMS+1))
fi
python - <<'PY' || PROBLEMS=$((PROBLEMS+1))
import torch
print(f"torch  : {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"         {torch.cuda.get_device_name(0)}, "
          f"compute capability {'.'.join(map(str, torch.cuda.get_device_capability(0)))}")
PY

step "4. LigandMPNN"
if [[ -f "$LMPNN_DIR/run.py" ]]; then
    green "LigandMPNN is in $LMPNN_DIR"
else
    echo "cloning into $LMPNN_DIR ..."
    git clone --depth 1 https://github.com/dauparas/LigandMPNN.git "$LMPNN_DIR" \
        || { red "[!] git clone failed - is git installed and the network up?"; PROBLEMS=$((PROBLEMS+1)); }
fi
CKPT="$LMPNN_DIR/model_params/ligandmpnn_v_32_010_25.pt"
if [[ -f "$CKPT" ]]; then
    green "model weights are ready ($(du -h "$CKPT" | cut -f1))"
else
    echo "downloading the LigandMPNN weights (about 120 MB) ..."
    ( cd "$LMPNN_DIR" && bash get_model_params.sh "./model_params" ) \
        || { red "[!] download of the LigandMPNN weights failed"; PROBLEMS=$((PROBLEMS+1)); }
fi
[[ -f "$CKPT" ]] || { red "[!] $CKPT is still missing"; PROBLEMS=$((PROBLEMS+1)); }

step "4b. A second environment for LigandMPNN"
# LigandMPNN and ESMFold2 cannot share one environment: LigandMPNN pins
# torch==2.2.1 and triton==2.2.0, while the esm package needs torch>=2.11 and
# triton>=3.6. So LigandMPNN gets an environment of its own, with Python 3.11
# because its requirements pin numpy==1.23.5.
LMPNN_ENV="${CONDA_ENV:-ligandmpnn_env}"
if command -v conda >/dev/null 2>&1; then
    if conda env list | grep -qE "(^|/)${LMPNN_ENV}\s"; then
        green "environment ${LMPNN_ENV} already exists"
    else
        conda create -n "${LMPNN_ENV}" python=3.11 -y || PROBLEMS=$((PROBLEMS+1))
    fi
    if [[ -f "$LMPNN_DIR/requirements.txt" ]]; then
        conda run -n "${LMPNN_ENV}" python -m pip install --quiet \
            -r "$LMPNN_DIR/requirements.txt" || PROBLEMS=$((PROBLEMS+1))
    else
        conda run -n "${LMPNN_ENV}" python -m pip install --quiet \
            "torch==2.2.1" numpy scipy ProDy ml-collections || PROBLEMS=$((PROBLEMS+1))
    fi
    if conda run -n "${LMPNN_ENV}" python -c "import torch" 2>/dev/null; then
        green "LigandMPNN environment ready ($(conda run -n "${LMPNN_ENV}" python -c 'import torch;print("torch", torch.__version__)' 2>/dev/null))"
    else
        red "[!] torch is missing in ${LMPNN_ENV}"
        PROBLEMS=$((PROBLEMS+1))
    fi
else
    red "[!] Without conda the two environments cannot be kept apart."
    red "    LigandMPNN needs torch 2.2.1, ESMFold2 needs torch >= 2.11."
    red "    Please install conda (miniforge) and run this script again."
    PROBLEMS=$((PROBLEMS+1))
fi
# back to the ESMFold2 environment for the steps that follow
conda activate "${ENV_NAME}" 2>/dev/null || true

step "5. ESMFold2 weights (26.1 GB, this takes a while)"
if python - <<PY 2>/dev/null
from huggingface_hub import try_to_load_from_cache
import sys
p = try_to_load_from_cache("${ESM_MODEL}", "config.json")
sys.exit(0 if isinstance(p, str) else 1)
PY
then
    green "the weights are already in the cache"
else
    python - <<PY || PROBLEMS=$((PROBLEMS+1))
from huggingface_hub import snapshot_download
print("downloading ${ESM_MODEL} ...")
print("stored in:", snapshot_download("${ESM_MODEL}"))
PY
fi

step "5b. The CCD dictionary (398 MB)"
# This file is NOT part of the model snapshot above: esm fetches ccd.pkl from
# the repository biohub/ESMFold2, while the model used here is
# biohub/ESMFold2-Fast. It is needed to build the cofactor from its CCD code
# (NDP). Without it the first real fold fails with "Failed to download CCD
# pickle file" - which on an offline compute node cannot be fixed. So it is
# fetched here, while the machine still has network access.
python - <<'PY' || PROBLEMS=$((PROBLEMS+1))
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id="biohub/ESMFold2", filename="ccd.pkl")
print("CCD dictionary:", p)
PY

step "6. Input files of the workflow"
source ./config.sh
for v in PDB_CLEAN DISTANCE_STRUCTURE CONSERVATION_MSA; do
    if [[ -e "${!v}" ]]; then green "  $v"; else red "  [!] $v missing: ${!v}"; PROBLEMS=$((PROBLEMS+1)); fi
done
for f in work/mapping.csv work/conservation.csv scripts/esmfold2_gpu.py scripts/consensus.py; do
    if [[ -e "$f" ]]; then green "  $f"; else red "  [!] $f missing"; PROBLEMS=$((PROBLEMS+1)); fi
done

step "7. Test fold with a short peptide"
if command -v nvidia-smi >/dev/null 2>&1; then
    python - <<'PY' || PROBLEMS=$((PROBLEMS+1))
import os
from esm.models.esmfold2 import (ESMFold2InputBuilder, EsmFold2Model,
                                 ProteinInput, StructurePredictionInput)
m = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
model = EsmFold2Model.from_pretrained(
    m, device="cuda", esmc_precision=os.environ.get("ESMFOLD2_PRECISION", "fp8")).eval()
spi = StructurePredictionInput(sequences=[ProteinInput(id=["A"], sequence="AEAAAKEAAAKA")])
r = ESMFold2InputBuilder().fold(model, spi, num_loops=1, num_sampling_steps=10)
print(f"test fold succeeded, pLDDT {float(r.plddt.mean()):.3f}")
PY
else
    echo "skipped (no GPU)"
fi

step "Result"
if [[ "$PROBLEMS" -eq 0 ]]; then
    green "Everything is in order. Now run:   bash run.sh --sequences 1000"
else
    red "${PROBLEMS} point(s) open - see the messages above."
    echo "After fixing them, just run this script again."
    exit 1
fi
