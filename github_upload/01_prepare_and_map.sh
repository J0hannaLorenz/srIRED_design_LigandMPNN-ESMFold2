#!/usr/bin/env bash
# Step 1: clean up the structure and build the mapping
#         PDB numbering <-> FASTA index <-> chain A/B.
# Usage:  bash 01_prepare_and_map.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$WORK_DIR" "$PROJ/input"

# Reports the structure that is actually designed on (PDB_CLEAN), not the
# raw file. With SKIP_PREPARE="yes" the raw file is never read, so showing
# it here only invited confusion about which structure is in use.
echo "=== 1a: which heteroatoms are in $PDB_CLEAN? ==="
grep '^HETATM' "$PDB_CLEAN" | cut -c18-20 | sort | uniq -c | sort -rn | head -20
echo "(NAP = NADP+, NDP = NADPH, LIG = a ligand from SMILES. If a different"
echo " name shows up here, adjust LIGAND_RESNAMES and KEEP_HET in config.sh.)"

echo
echo "=== 1b: extracting the two chains plus the cofactor ==="
# If PDB_CLEAN is already a finished structure (for instance a prediction
# with substrate and cofactor), it must not be rebuilt from PDB_RAW.
# SKIP_PREPARE="yes" in config.sh skips the cleaning step.
if [[ "${SKIP_PREPARE:-no}" == "yes" ]]; then
    echo "=== 1b: skipped, PDB_CLEAN is used unchanged ==="
    echo "    $PDB_CLEAN"
    echo
else
python3 "$PROJ/scripts/prepare_structure.py" \
    --pdb "$PDB_RAW" \
    --chains "$CHAINS" \
    --keep-het "$KEEP_HET" \
    --out "$PDB_CLEAN"
fi

echo
echo "=== 1c: building the mapping ==="
python3 "$PROJ/scripts/chain_mapping.py" \
    --pdb "$PDB_CLEAN" \
    --chains "$CHAINS" \
    --out-dir "$WORK_DIR" \
    | tee "$WORK_DIR/mapping_report.txt"

echo
echo "Results:"
echo "  $WORK_DIR/mapping.csv        (one line per FASTA position)"
echo "  $WORK_DIR/sequences.fasta    (reference and observed sequence per chain)"
echo "  $WORK_DIR/query.fasta        (query for BLAST)"
echo "  $WORK_DIR/mapping_report.txt (offsets, gaps, differences)"
echo
echo "Have a look at the 'offsets' section of the report: it says by how much"
echo "the PDB numbers of each chain are shifted against the FASTA index."
echo
echo "Next:  bash 02_distance_analysis.sh"
