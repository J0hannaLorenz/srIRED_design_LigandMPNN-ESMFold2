#!/usr/bin/env bash
# Step 3: combine the constraints and build the LigandMPNN argument strings.
# Usage:  bash 03_constraints.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

ARGS=(
    --mapping "$WORK_DIR/mapping.csv"
    --distances "$WORK_DIR/distances.csv"
    --chains "$CHAINS"
    --numbering "$NUMBERING"
    --catalytic "$CATALYTIC"
    --first-shell "$FIRST_SHELL"
    --out-dir "$WORK_DIR"
)

if [[ -n "${FIX_WITHIN_DIST:-}" ]]; then
    ARGS+=(--fix-within-dist "$FIX_WITHIN_DIST")
fi

if [[ "${FIX_CONSERVED:-no}" == "yes" ]]; then
    if [[ ! -f "$WORK_DIR/conservation.csv" ]]; then
        echo "[!] FIX_CONSERVED=yes, but $WORK_DIR/conservation.csv is missing."
        echo "    Run this first:  bash 02b_conservation.sh"
        exit 1
    fi
    ARGS+=(--conservation "$WORK_DIR/conservation.csv" --fix-conserved)
elif [[ -f "$WORK_DIR/conservation.csv" ]]; then
    # only write it into the table, do not fix those positions
    ARGS+=(--conservation "$WORK_DIR/conservation.csv")
fi

python3 "$PROJ/scripts/build_constraints.py" "${ARGS[@]}" \
    | tee "$WORK_DIR/constraints_report.txt"

echo
echo "Results:"
echo "  $WORK_DIR/constraints.csv          overview with the reason per position"
echo "  $WORK_DIR/fixed_residues.txt       -> --fixed_residues"
echo "  $WORK_DIR/symmetry_residues.txt    -> --symmetry_residues"
echo "  $WORK_DIR/symmetry_weights.txt     -> --symmetry_weights"
echo
echo "Please check the section 'check of the fixed core positions' in the"
echo "report: D170/W178/S94 and the first-shell residues must appear there"
echo "with the right numbers in BOTH chains."
echo
echo "Next:  bash 04_run_ligandmpnn.sh"
