#!/usr/bin/env bash
# Step 8: condense N replicates per design into one representative.
#
# Only needed when the folding step ran with more than one fold per sequence
# (run.sh --folds N). It clusters the replicates, weights the clusters by
# their size and keeps the replicate closest to the weighted mean.
#
# Usage:  bash 06c_consensus.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

REPS="${ESMFOLD2_REPLICATE_DIR:-$PROJ/esmfold/replicates}"
OUT="${ESMFOLD2_OUT:-$PROJ/esmfold/structures}"

compgen -G "$REPS/*__rep*.cif" >/dev/null || {
    echo "[!] no replicates in $REPS"
    echo "    Replicates are produced by:  bash run.sh --folds <N>  (N > 1)"
    exit 1; }

# shellcheck disable=SC1091
source "$PROJ/scripts/activate_env.sh"

python3 "$PROJ/scripts/consensus.py" \
    --rep-dir "$REPS" \
    --out-dir "$OUT" \
    --cutoff "${CONSENSUS_CUTOFF:-0.75}" \
    --representative "${CONSENSUS_REPRESENTATIVE:-typical}" \
    --wt-reference "${ESM_WT_REFERENCE:-}" \
    --pick-on "${CONSENSUS_PICK_ON:-plddt_rmsd}" \
    --weight-by "${CONSENSUS_WEIGHT_BY:-population}" \
    --strain-warn "${CONSENSUS_STRAIN_WARN:-0.15}" \
    --out-tsv "$WORK_DIR/consensus.tsv"

echo
echo "Results:"
echo "  $OUT                     one representative structure per design"
echo "  $WORK_DIR/consensus.tsv  clusters, weights and spread per design"
