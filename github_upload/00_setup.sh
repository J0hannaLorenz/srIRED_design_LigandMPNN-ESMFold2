#!/usr/bin/env bash
# Step 0: check the environment and download 5OCM.
# Usage:  bash 00_setup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

echo "=== environment ==="
echo "system      : $(uname -s) $(uname -r)"
echo "architecture: $(uname -m)"
echo "Python      : $(python3 --version 2>&1)"
python3 - <<'PY' || true
try:
    import numpy; print("numpy       :", numpy.__version__)
except ImportError:
    print("numpy       : MISSING  ->  pip3 install numpy")
try:
    import torch
    print("torch       :", torch.__version__,
          "| CUDA:", torch.cuda.is_available())
except ImportError:
    print("torch       : not in this interpreter (fine if it lives in the "
          "conda environment)")
PY

echo
echo "=== creating folders ==="
mkdir -p "$PROJ/input" "$WORK_DIR" "$OUT_DIR" "$PROJ/blast"
echo "input/ work/ outputs/ blast/ under $PROJ"

echo
echo "=== design structure ==="
# This package deliberately does NOT use the crystal structure $PDB_ID.
# It designs on the supplied prediction (chains A/B with cofactor and
# substrate), so nothing is downloaded from the RCSB here. The download that
# used to sit at this spot was a trap: it wrote to $PDB_RAW, which now names
# the design structure, so a missing design file would have been silently
# replaced by the crystal structure and the whole run would have used that.
if [[ -f "$PDB_CLEAN" ]]; then
    echo "ok: $PDB_CLEAN ($(grep -c '^ATOM' "$PDB_CLEAN") ATOM lines)"
else
    echo "[!] the design structure is missing: $PDB_CLEAN"
    echo "    Put it into input/ - it is NOT downloaded, and the crystal"
    echo "    structure is not a substitute for it."
fi

echo
echo "=== LigandMPNN ==="
if [[ -f "$LIGANDMPNN_DIR/run.py" ]]; then
    echo "run.py found: $LIGANDMPNN_DIR/run.py"
    if [[ -f "$CHECKPOINT" ]]; then
        echo "checkpoint found: $CHECKPOINT"
    else
        echo "[!] checkpoint missing: $CHECKPOINT"
        echo "    get it in the LigandMPNN folder:  bash get_model_params.sh \"./model_params\""
        ls "$LIGANDMPNN_DIR/model_params" 2>/dev/null | head -20 || true
    fi
else
    echo "[!] $LIGANDMPNN_DIR/run.py not found - set LIGANDMPNN_DIR in config.sh."
fi

echo
echo "=== BLAST (only needed to recompute the conservation) ==="
if command -v blastp >/dev/null 2>&1; then
    echo "blastp: $(blastp -version | head -1)"
    if compgen -G "${BLAST_DB}*.p*" >/dev/null; then
        echo "database found: $BLAST_DB"
    else
        echo "[i] no database under $BLAST_DB - not needed, the finished"
        echo "    conservation data ships with this package."
    fi
else
    echo "[i] blastp is not in PATH. Not a problem: the conservation data"
    echo "    ships with this package and is not recomputed."
fi

echo
echo "Done. Next:  bash 01_prepare_and_map.sh  (or simply: bash run.sh)"
