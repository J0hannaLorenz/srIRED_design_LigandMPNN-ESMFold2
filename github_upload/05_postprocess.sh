#!/usr/bin/env bash
# Step 5: remove duplicate designs, translate the mutations back into PDB
#         numbering, check symmetry and constraints, and write the FASTA for
#         the folding step.
# Usage:  bash 05_postprocess.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

# collect every run into one folder
ALL="$WORK_DIR/all_seqs"
rm -rf "$ALL"; mkdir -p "$ALL"
n=0
for d in "$OUT_DIR"/5ocm_T*/seqs; do
    [[ -d "$d" ]] || continue
    for f in "$d"/*.fa "$d"/*.fasta; do
        [[ -f "$f" ]] || continue
        cp "$f" "$ALL/$(basename "$(dirname "$(dirname "$f")")")_$(basename "$f")"
        n=$((n+1))
    done
done
[[ $n -gt 0 ]] || { echo "[!] no FASTA files under $OUT_DIR/5ocm_T*/seqs - run 04_run_ligandmpnn.sh first"; exit 1; }
echo "$n FASTA file(s) collected in $ALL"

python3 "$PROJ/scripts/postprocess_designs.py" \
    --pdb "$PDB_CLEAN" \
    --mapping "$WORK_DIR/mapping.csv" \
    --constraints "$WORK_DIR/constraints.csv" \
    --seqs-dir "$ALL" \
    --chains "$CHAINS" \
    --separator ":" \
    --out-dir "$WORK_DIR" \
    | tee "$WORK_DIR/designs_report.txt"

echo
echo "Results:"
echo "  $WORK_DIR/designs.tsv             every unique design with its mutations"
echo "  $WORK_DIR/designs_for_af2.fasta   input for the folding step (WT first)"
echo "  $WORK_DIR/mutation_counts.tsv     how often each position was mutated"
echo "  $WORK_DIR/design_names.tsv        which name belongs to which sequence"
echo
echo "Next:  bash 06g_esmfold2_gpu.sh"
