#!/usr/bin/env bash
# One-off setup on the GPU machine (Linux with an NVIDIA card).
#
# Creates an environment, installs the esm package and downloads the
# ESMFold2 weights. Checks the card first.
#
# Usage:  bash scripts/gpu_setup.sh
set -euo pipefail

ENV_NAME="${ESMFOLD2_CONDA_ENV:-esmfold2_env}"
MODELL="${ESMFOLD2_MODEL:-biohub/ESMFold2-Fast}"
MIN_VRAM_GB=16   # with esmc_precision=fp8; for bf16 prefer 24

echo "=== 1. GPU pruefen ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[!] nvidia-smi not found - there is no NVIDIA GPU on this"
    echo "    machine. ESMFold2 needs CUDA to run locally."
    echo "    Auf einem Mac bitte den Biohub-Weg benutzen (Ordner"
    echo "    The sequences are kept; fold them on a machine with a card."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
VRAM_GB=$(( VRAM_MB / 1024 ))
echo "VRAM: ${VRAM_GB} GB"
if [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo
    echo "[!] Nur ${VRAM_GB} GB VRAM, empfohlen sind mindestens ${MIN_VRAM_GB} GB."
    echo "    ESMFold2 has 6.53 billion parameters. The weights need:"
    echo "      fp8  (default)  about  7 GB  - runs on ANY CUDA card,"
    echo "                                    faster only from compute capability 8.9"
    echo "      bf16            etwa 13 GB  - ueberall gleich schnell"
    echo "    Plus the activations. With fp8 a 16 GB card can be enough."
    read -r -p "    Trotzdem weitermachen? [j/N] " ANTWORT
    [[ "$ANTWORT" == "j" ]] || exit 1
fi

echo
echo "=== 2. Plattenplatz pruefen ==="
FREE_GB=$(df -BG "${HOME}" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "free in ${HOME}: ${FREE_GB} GB (the weights need 26.7 GB)"
if [[ "${FREE_GB:-0}" -lt 35 ]]; then
    echo "[!] Less than 35 GB free - that will be tight."
fi

echo
echo "=== 3. Environment anlegen ==="
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda env list | grep -q "^${ENV_NAME} " \
        && echo "${ENV_NAME} already exists" \
        || conda create -n "${ENV_NAME}" python=3.12 -y
    conda activate "${ENV_NAME}"
else
    echo "[i] no conda found - using python3 -m venv"
    python3 -m venv "${HOME}/${ENV_NAME}"
    # shellcheck disable=SC1091
    source "${HOME}/${ENV_NAME}/bin/activate"
fi
python --version

echo
echo "=== 4. esm installieren ==="
pip install --upgrade pip >/dev/null
pip install esm
python -c "import esm, torch; print('esm', esm.__version__, '| torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"

echo
echo "=== 5. downloading the weights (26.7 GB, takes a while) ==="
python - <<PYEOF
from huggingface_hub import snapshot_download
p = snapshot_download("${MODELL}")
print("weights are in:", p)
PYEOF

echo
echo "=== 6. test fold with a short peptide ==="
python - <<'PYEOF'
from esm.models.esmfold2 import (ESMFold2InputBuilder, EsmFold2Model,
                                 ProteinInput, StructurePredictionInput)
import os
m = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
model = EsmFold2Model.from_pretrained(m, device="cuda", esmc_precision=os.environ.get("ESMFOLD2_PRECISION","fp8")).eval()
spi = StructurePredictionInput(
    sequences=[ProteinInput(id=["A"], sequence="AEAAAKEAAAKA")])
r = ESMFold2InputBuilder().fold(model, spi, num_loops=1, num_sampling_steps=10)
print(f"[ok] Probelauf gelungen, pLDDT {float(r.plddt.mean()):.3f}")
PYEOF

echo
echo "Fertig. In config.sh setzen:  ESMFOLD2_CONDA_ENV=\"${ENV_NAME}\""
echo "Dann:  bash 06g_esmfold2_gpu.sh"
