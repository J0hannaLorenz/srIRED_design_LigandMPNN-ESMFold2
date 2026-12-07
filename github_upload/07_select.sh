#!/usr/bin/env bash
# Step 7: pick the promising designs out of many folded ones.
#
# Checks every structure in esmfold/structures/ against six criteria and sorts
# the ones that pass by closeness to the wild-type hydride distance. All the
# thresholds live in config.sh under FILTER_*.
#
# Usage:  bash 07_select.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

IN="${ESMFOLD2_OUT:-$PROJ/esmfold/structures}"
compgen -G "$IN/*.cif" >/dev/null || compgen -G "$IN/*.pdb" >/dev/null || {
    echo "[!] no structures in $IN - run 06g_esmfold2_gpu.sh first"; exit 1; }

# shellcheck disable=SC1091
source "$PROJ/scripts/activate_env.sh"

python3 "$PROJ/scripts/select_designs.py" \
    --pdb-dir "$IN" \
    --confidence "$IN/confidence.json" \
    --rmsd-tsv "$WORK_DIR/esmfold_rmsd.tsv" \
    --designs-tsv "$WORK_DIR/designs.tsv" \
    --consensus-tsv "$WORK_DIR/consensus.tsv" \
    --pocket-radius "${FILTER_POCKET_RADIUS:-5.0}" \
    --hydride-min "${FILTER_HYDRIDE_MIN:-3.0}" \
    --hydride-max "${FILTER_HYDRIDE_MAX:-3.6}" \
    --n10-delta "${FILTER_N10_DELTA:-0.3}" \
    --plddt "${FILTER_PLDDT:-0.90}" \
    --rmsd "${FILTER_RMSD:-0.56}" \
    --ipsae "${FILTER_IPSAE:-0}" \
    --half-hydride "${SCORE_HALF_HYDRIDE:-0.15}" \
    --half-n10 "${SCORE_HALF_N10:-0.30}" \
    --half-rmsd "${SCORE_HALF_RMSD:-0.56}" \
    --plddt-floor "${SCORE_PLDDT_FLOOR:-0.70}" \
    --ipsae-floor "${SCORE_IPSAE_FLOOR:-0.80}" \
    --w-hydride "${SCORE_W_HYDRIDE:-0.35}" \
    --w-n10 "${SCORE_W_N10:-0.25}" \
    --w-rmsd "${SCORE_W_RMSD:-0.15}" \
    --w-plddt "${SCORE_W_PLDDT:-0.10}" \
    --w-ipsae "${SCORE_W_IPSAE:-0}" \
    --core-radius "${CORE_RADIUS:-10.0}" \
    --core-min-neighbours "${CORE_MIN_NEIGHBOURS:-20}" \
    --half-core "${SCORE_HALF_CORE:-0.05}" \
    --w-core "${SCORE_W_CORE:-0}" \
    --symmetry "${FILTER_SYMMETRY:-0.15}" \
    --top "${FILTER_TOP:-10}" \
    --out-tsv "$WORK_DIR/selection.tsv" \
    --out-md "$PROJ/esmfold/SELECTION.md"

echo
echo "Results:"
echo "  $WORK_DIR/selection.tsv      every value per design"
echo "  $PROJ/esmfold/SELECTION.md   readable report with the ranked table"
